"""CPU-only contract tests. Model doubles make no requests for weights or data."""
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_tuned_celeba import selected_actions
from score_transport_candidates import candidate_groups, score
from select_tuned_transport import select
from transport_common import (
    CONDITIONS, SEED, TARGET_ATTRS, VALIDATION, edit_config, grid_pairs, identifier, manifest_rows,
    quality, read_rows, write_json,
)
from transport_inference import run
from transport_evaluator import CLIP_ID, evaluator_assets, load_attribute_head


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.manifest = manifest_rows(VALIDATION)
        self.manifest_id = identifier(self.manifest)

    def records(self, items, pairs):
        for item in items:
            for lam, tau in pairs:
                for cond, cleanup in CONDITIONS.items():
                    yield dict(item, **{"lambda": lam}, tau=tau, seed=SEED, refinement_condition=cond,
                               cleanup=cleanup, manifest_id=self.manifest_id, source_image_path="source",
                               output_image_path="edit", status="success")

    def test_missing_assets_are_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError) as failure:
                evaluator_assets(root / "head.pt", root / "clip", root / "buffalo_l")
            for name in ["head.pt", "preprocessor_config.json", "det_10g.onnx", "w600k_r50.onnx"]:
                self.assertIn(name, str(failure.exception))

    @unittest.skipUnless(find_spec("torch"), "PyTorch needed for checkpoint deserialization")
    def test_baseline_checkpoint_format(self):
        import torch

        thresholds = dict(zip(TARGET_ATTRS, [.31, .42, .53, .64]))
        weights = {"weight": torch.zeros(4, 512), "bias": torch.arange(4, dtype=torch.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.pt"
            torch.save(dict(clip_id=CLIP_ID, head_state_dict=weights, thresholds=thresholds,
                            val_agreement={}), path)
            head, recovered, agreement = load_attribute_head(path, 512, "cpu")
        self.assertEqual(recovered, thresholds)
        self.assertEqual(agreement, {})
        self.assertEqual(head(torch.ones(512)).tolist(), [0., 1., 2., 3.])
        self.assertFalse(head.training)
        self.assertFalse(any(p.requires_grad for p in head.parameters()))

    def test_threshold_margin_and_failures(self):
        self.assertEqual(quality(.4, .4, True, -0.5), (True, 0., 1.))
        self.assertEqual(quality(.4, .4, False, 1.), (False, 0., .5))
        self.assertEqual(quality(1., .1, False, 1.), (False, -1., .25))
        self.assertEqual(quality(.5, .4, True, None)[2], -1.)
        rows = list(self.records(self.manifest[:1], [(1., .75)]))
        failed = dict(rows[0], status="failure", error_message="generation error")
        groups = candidate_groups([*rows, failed])
        evaluator = Mock(id="assets", assets={"head_sha256": "head"}, thresholds={"Blond_Hair": .4})
        evaluator.probability.return_value = .9
        for embeddings, detected in [([None, Mock()], (False, True)), ([Mock(), None], (True, False))]:
            evaluator.embedding.side_effect = embeddings
            with patch("score_transport_candidates.rgb"):
                measured, paired = score(groups, evaluator, Path("."))
            self.assertEqual([r["utility"] for r in measured], [-2., -1.])
            self.assertEqual(measured[1]["probability"], .9)
            self.assertEqual((measured[1]["source_face_detected"], measured[1]["output_face_detected"]), detected)
            self.assertEqual(paired[0]["utility"], -1.5)
        with self.assertRaisesRegex(ValueError, "Missing refinement"):
            candidate_groups(rows[:1])

    def test_full_validation_selection_and_application(self):
        rows = list(self.records(self.manifest, grid_pairs()))
        for row in rows:
            # Six directions favor (0.7, .75), both hair directions favor (1, .65).
            winner = (1., .65) if row["attribute"] == "Hair_Color" else (.7, .75)
            if (row["lambda"], row["tau"]) != winner:
                row["status"] = "failure"
        evaluator = Mock(id="assets", assets={"head_sha256": "head"},
                         thresholds=dict.fromkeys(("Blond_Hair", "Smiling", "Mustache", "Eyeglasses"), .5))
        evaluator.probability.return_value = .75
        evaluator.embedding.return_value.dot.return_value = .8
        with patch("score_transport_candidates.rgb"):
            measured, table = score(candidate_groups(rows), evaluator, Path("."))
        self.assertEqual((len(measured), len(table)), (960, 480))
        config = select(self.manifest, table)
        self.assertEqual(selected_actions(config, "global")(self.manifest[0]), [(.7, .75)])
        self.assertEqual(selected_actions(config, "direction_specific")(self.manifest[0]), [(1., .65)])
        with self.assertRaisesRegex(ValueError, "Missing"):
            select(self.manifest, table[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            select(self.manifest, table + table[:1])
        with self.assertRaisesRegex(ValueError, "Mixed"):
            select(self.manifest, [dict(table[0], evaluator_id="other"), *table[1:]])
        for row in table:
            row.update(utility=-2., condition_utilities=dict.fromkeys(CONDITIONS, -2.))
        tied = select(self.manifest, reversed(table))
        self.assertEqual(tied["global"], {"lambda": .5, "tau": .65})
        self.assertTrue(all(v == tied["global"] for v in tied["direction_specific"].values()))

    def test_generation_resume_retry_overwrite_and_selected_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            item = self.manifest[0]
            (root / item["filename"]).touch()
            sd = root / "sd"
            for component in ("unet", "scheduler", "vae", "tokenizer", "text_encoder"):
                (sd / component).mkdir(parents=True)
            paths = root / "paths.json"
            write_json(paths, {"celeba": {"images_dir": str(root), "attributes_file": "a", "partition_file": "p"},
                               "model": {"sd_turbo_dir": str(sd)}, "output_dir": str(root)})
            args = Namespace(paths_config=paths, manifest=VALIDATION, limit=1, device="cuda", overwrite=False)
            image = Mock()
            image.save.side_effect = lambda path, format: path.write_bytes(b"synthetic edit")
            pil = Mock()
            pil.Image.open.return_value = nullcontext(image)
            pipe = Mock(return_value=SimpleNamespace(images=[image]))
            baseline = Mock()
            baseline.collect_environment_metadata.return_value = {"precision": "fp32"}
            baseline.ChordEditPipeline.from_local_weights.return_value = pipe
            torch = Mock()
            torch.device.return_value.type = "cuda"
            modules = {"run_baseline_celeba": baseline, "torch": torch, "PIL": pil,
                       "filelock": SimpleNamespace(FileLock=lambda *a, **k: nullcontext())}
            with patch.dict(sys.modules, modules), patch("builtins.print"):
                def generate():
                    run(args, "grid", lambda _: grid_pairs(), "grid-id")

                generate()
                grid = root / "transport/grid/validation"
                results = list(read_rows(grid / "results.jsonl"))
                self.assertEqual(len({r["output_image_path"] for r in results}), 12)
                self.assertTrue(all(r["status"] == "success" and r["runtime_sec"] >= 0 for r in results))
                self.assertEqual(pipe.call_args.kwargs["edit_config"], edit_config(1., .75, True))
                self.assertEqual(baseline.reset_all_seeds.call_count, 12)
                self.assertEqual(torch.cuda.synchronize.call_count, 24)
                generate()
                self.assertEqual(baseline.ChordEditPipeline.from_local_weights.call_count, 1)
                Path(results[0]["output_image_path"]).unlink()
                pipe.side_effect = RuntimeError("simulated failure")
                generate()
                pipe.side_effect = None
                with (grid / "attempts.jsonl").open("ab") as log:
                    log.write(b'{"interrupted"')
                generate()
                args.overwrite = True
                generate()
                history = list(read_rows(grid / "attempts.jsonl"))
                self.assertEqual(len(history), 26)
                self.assertEqual([r["status"] for r in history[12:14]], ["failure", "success"])
                for mode in ("global", "direction_specific"):
                    run(args, mode, lambda _: [(.5, .65)], "config-id")
                    result_dir = root / "transport" / mode / "validation"
                    self.assertEqual(len(list(read_rows(result_dir / "results.jsonl"))), 2)
                    for condition in CONDITIONS:
                        self.assertTrue((result_dir / condition / (item["sample_id"] + ".png")).is_file())


if __name__ == "__main__":
    unittest.main()
