import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import controller_inference
import train_transport_controller
from controller_data import load_utilities
from path_config import CelebAPaths
from prepare_celeba_manifests import PROMPTS, REQUIRED_ATTRIBUTES
from prepare_controller_train_manifest import select_training_requests
from transport_common import (
    ACTIONS, CONDITIONS, DIRECTIONS, OBJECTIVE, REQUEST_FIELDS, identifier, read_rows, write_json,
)

HAS_RUNTIME = all(importlib.util.find_spec(module) for module in ("torch", "PIL", "filelock"))


def request(path, direction=("Smiling", "add")):
    source, target = PROMPTS[direction]
    return {
        "sample_id": "train_sample", "split": "train", "filename": path.name, "image_path": str(path),
        "attribute": direction[0], "direction": direction[1], "source_prompt": source, "target_prompt": target,
    }


class DataTests(unittest.TestCase):
    def test_selection_is_balanced_deterministic_and_preserves_official_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            attribute_file = root / "list_attr_celeba.txt"
            partition_file = root / "list_eval_partition.txt"
            labels = [" ".join((*REQUIRED_ATTRIBUTES, "Male"))]
            partitions = []
            for i in range(804):
                filename = f"{i:06}.jpg"
                black = i % 2 == 0
                smile, glasses, mustache = (1 if i & bit else -1 for bit in (2, 4, 8))
                labels.append(f"{filename} {1 if black else -1} {-1 if black else 1} -1 {smile} {glasses} {mustache} 1")
                partition = 0 if i < 800 else i % 2 + 1
                partitions.append(f"{filename} {partition}")
                (root / filename).touch()
            attribute_file.write_text(f"{len(partitions)}\n" + "\n".join(labels), encoding="utf-8")
            partition_file.write_text("\n".join(partitions), encoding="utf-8")
            celeba = CelebAPaths(root, attribute_file, partition_file)
            rows = select_training_requests(celeba)
            self.assertEqual(rows, select_training_requests(celeba))
            self.assertEqual(len({row["filename"] for row in rows}), 400)
            self.assertEqual(Counter((row["attribute"], row["direction"]) for row in rows), dict.fromkeys(DIRECTIONS, 50))
            self.assertTrue(all(int(Path(row["filename"]).stem) < 800 and row["source_labels"]["Male"] == 1 for row in rows))

    def test_shared_utilities_are_joined_in_action_order_and_require_complete_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "utilities.jsonl"
            requests = [request(Path("face.jpg"))]
            metadata = {field: requests[0][field] for field in REQUEST_FIELDS}
            rows = [
                {**metadata, "manifest_id": identifier(requests), "seed": 42, "lambda": lam, "tau": tau,
                 "objective": OBJECTIVE, "evaluator_id": "evaluator", "checkpoint_sha256": "hash",
                 "utility": (i / 4 - 2) / 2, "condition_utilities": {"no_refinement": -2, "refinement": i / 4}}
                for i, (lam, tau) in enumerate(ACTIONS)
            ]
            write_json(path, reversed(rows), lines=True)
            utilities, evaluator = load_utilities(path, requests)
            self.assertEqual(utilities, [[row["utility"] for row in rows]])
            self.assertEqual(evaluator["checkpoint_sha256"], "hash")
            write_json(path, rows[:-1], lines=True)
            with self.assertRaisesRegex(ValueError, "Missing 1 paired utilities"):
                load_utilities(path, requests)


@unittest.skipUnless(HAS_RUNTIME, "requires PyTorch, Pillow and filelock")
class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load native extensions before patch.dict temporarily replaces a module.
        import torch
        import filelock

    def test_interrupted_pair_resumes_with_the_saved_action(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = root / "face.jpg"
            image = Image.new("RGB", (16, 16))
            image.save(source)
            args = SimpleNamespace(limit=1, output_dir=root / "run", device="cpu", overwrite=False)
            paths = SimpleNamespace(celeba=SimpleNamespace(images_dir=root), sd_turbo_dir=root)
            checkpoint = {"controller_checkpoint": "controller.pt", "controller_checkpoint_sha256": "hash"}
            predictor = Mock(return_value=3)
            factory = Mock(return_value=predictor)
            result = SimpleNamespace(images=[image])
            pipeline = Mock(side_effect=[result, KeyboardInterrupt(), result, result, result])
            baseline = SimpleNamespace(collect_environment_metadata=Mock(return_value={}), reset_all_seeds=Mock())
            with (
                patch.dict(sys.modules, {"run_baseline_celeba": baseline}),
                patch.object(controller_inference, "validate_sd_turbo_paths", return_value={}),
                patch.object(controller_inference, "load_pipeline", return_value=pipeline),
            ):
                def run():
                    controller_inference.run_edits(
                        args, paths, [request(source)], predictor_factory=factory, checkpoint=checkpoint,
                    )

                with self.assertRaises(KeyboardInterrupt):
                    run()
                with (args.output_dir / "attempts.jsonl").open("ab") as stream:
                    stream.write(b'{"partial":')
                run()
                run()
                args.overwrite = True
                run()

            self.assertEqual(factory.call_count, 1)
            self.assertEqual(predictor.call_count, 1)
            self.assertEqual(pipeline.call_count, 5)
            self.assertEqual([call.args for call in baseline.reset_all_seeds.call_args_list], [(42,)] * 5)
            rows = list(read_rows(args.output_dir / "results.jsonl"))
            self.assertEqual(len(rows), 2)
            self.assertEqual({row["refinement_condition"]: row["cleanup"] for row in rows}, CONDITIONS)
            self.assertEqual({(row["lambda"], row["tau"]) for row in rows}, {ACTIONS[3]})
            self.assertEqual({row["predicted_action"] for row in rows}, {3})
            self.assertGreater(rows[0]["controller_overhead_sec"], 0)
            self.assertEqual(rows[0]["controller_overhead_sec"], rows[1]["controller_overhead_sec"])
            self.assertTrue(all(Path(row["output_image_path"]).is_file() for row in rows))

    def test_grid_retries_failure_and_writes_one_row_per_candidate(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = root / "face.jpg"
            image = Image.new("RGB", (16, 16))
            image.save(source)
            args = SimpleNamespace(limit=None, output_dir=root / "run", device="cpu", overwrite=False)
            paths = SimpleNamespace(celeba=SimpleNamespace(images_dir=root), sd_turbo_dir=root)
            result = SimpleNamespace(images=[image])
            pipeline = Mock(side_effect=[RuntimeError("test failure"), *([result] * 12)])
            baseline = SimpleNamespace(collect_environment_metadata=Mock(return_value={}), reset_all_seeds=Mock())
            with (
                patch.dict(sys.modules, {"run_baseline_celeba": baseline}),
                patch.object(controller_inference, "validate_sd_turbo_paths", return_value={}),
                patch.object(controller_inference, "load_pipeline", return_value=pipeline) as load,
            ):
                controller_inference.run_edits(args, paths, [request(source)])
                first = list(read_rows(args.output_dir / "results.jsonl"))
                self.assertEqual(first[0]["status"], "failure")
                controller_inference.run_edits(args, paths, [request(source)])
                controller_inference.run_edits(args, paths, [request(source)])
            self.assertEqual(load.call_count, 2)
            self.assertEqual(pipeline.call_count, 13)
            rows = list(read_rows(args.output_dir / "results.jsonl"))
            self.assertEqual(len(rows), 12)
            self.assertEqual(
                {(row["lambda"], row["tau"], row["refinement_condition"]) for row in rows},
                {(lam, tau, condition) for lam, tau in ACTIONS for condition in CONDITIONS},
            )
            self.assertTrue(all(row["status"] == "success" for row in rows))

    def test_training_checkpoint_reloads_the_best_mlp(self):
        import torch
        from controller_model import controller_inputs, load_controller, model_spec

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            checkpoint = Path(directory) / "controller.pt"
            request_rows = [request(Path("face.jpg"), direction) for direction in DIRECTIONS]
            embeddings = torch.zeros(len(request_rows), 512)
            inputs = controller_inputs(embeddings, request_rows)
            torch.testing.assert_close(inputs[:, -8:], torch.eye(8))
            utilities = [[0, 0, 0, 1.5, 0, 0] for _ in request_rows]
            with patch.dict(train_transport_controller.HYPERPARAMETERS, max_epochs=4):
                score, epoch = train_transport_controller.fit(
                    inputs, utilities, inputs, utilities, "cpu", checkpoint, model_spec(),
                )
            model, saved = load_controller(checkpoint, "cpu")
            self.assertFalse(model.training)
            self.assertEqual(saved["selected_epoch"], epoch)
            self.assertEqual(saved["best_validation_kl"], score)
            self.assertEqual(model(inputs).shape, (8, 6))


if __name__ == "__main__":
    unittest.main()
