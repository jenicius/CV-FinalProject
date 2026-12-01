"""CPU-only evaluator and cross-experiment contract checks."""
import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import controller_inference
import run_tuned_celeba
import train_transport_controller
from controller_data import load_utilities
from run_tuned_celeba import selected_actions
from score_transport_candidates import candidate_groups, score
from select_tuned_transport import select
from transport_common import (
    ACTIONS, CONDITIONS, DIRECTIONS, SEED, TARGET_ATTRS, VALIDATION, attribute_success,
    candidate_key, edit_config, identifier, manifest_rows, read_rows, write_json,
)
from transport_evaluator import FrozenEvaluator, largest_face_embedding, local_face_analysis
from transport_inference import candidate_records

HAS_RUNTIME = all(importlib.util.find_spec(name) for name in ("torch", "PIL", "numpy", "filelock"))


@unittest.skipUnless(HAS_RUNTIME, "requires PyTorch, Pillow, NumPy and filelock")
class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import filelock
        import numpy
        import torch
        from PIL import Image

    def test_attribute_inference_reuses_baseline_normalization_and_decisions(self):
        import torch
        from evaluate_and_plot_baseline import FrozenEvaluator as BaselineEvaluator

        self.assertIs(BaselineEvaluator, FrozenEvaluator)
        evaluator = FrozenEvaluator.__new__(FrozenEvaluator)
        evaluator.device = torch.device("cpu")
        images = [object() for _ in range(33)]

        class Batch(dict):
            def to(self, device):
                return {"pixel_values": self["pixel_values"].to(device)}

        evaluator.processor = Mock(side_effect=lambda images, **_: Batch(pixel_values=torch.ones(len(images), 1)))
        evaluator.encoder = Mock(side_effect=lambda pixel_values: SimpleNamespace(
            image_embeds=torch.tensor([[3., 4.]]).repeat(len(pixel_values), 1),
        ))
        evaluator.head = torch.nn.Linear(2, 4)
        with torch.no_grad():
            evaluator.head.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [0., 0.], [-1., 0.]]))
            evaluator.head.bias.zero_()
        probs = evaluator.predict_probs(images)
        expected = torch.tensor([.6, .8, 0., -.6]).sigmoid()
        torch.testing.assert_close(torch.from_numpy(probs), expected.repeat(33, 1))
        self.assertEqual([len(call.kwargs["images"]) for call in evaluator.processor.call_args_list], [32, 1])
        p = evaluator.probability(images[0], TARGET_ATTRS[2])
        self.assertTrue(attribute_success(p, .5, True))
        self.assertFalse(attribute_success(p, .5, False))
        self.assertTrue(attribute_success(p, .6, False))

    def test_faceanalysis_layout_is_ready_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            detector = root / "det_10g.onnx"
            recognizer = root / "w600k_r50.onnx"
            detector.write_bytes(b"detector fixture")
            recognizer.write_bytes(b"recognizer fixture")
            app = Mock(models={"detection": object(), "recognition": object()})

            def construct(name, root, **kwargs):
                staged = Path(root) / "models" / name
                self.assertEqual({p.name for p in staged.iterdir()}, {detector.name, recognizer.name})
                self.assertEqual((staged / detector.name).read_bytes(), detector.read_bytes())
                self.assertEqual((staged / recognizer.name).read_bytes(), recognizer.read_bytes())
                self.assertEqual(kwargs["providers"], ["CPUExecutionProvider"])
                self.assertEqual(kwargs["allowed_modules"], ["detection", "recognition"])
                return app

            face_analysis = Mock(side_effect=construct)
            with patch.dict(sys.modules, {"insightface.app": SimpleNamespace(FaceAnalysis=face_analysis)}):
                self.assertIs(local_face_analysis(detector, recognizer, SimpleNamespace(type="cpu")), app)
                app.prepare.assert_called_once_with(ctx_id=-1, det_size=(256, 256))
                recognizer.unlink()
                with self.assertRaisesRegex(FileNotFoundError, "w600k_r50.onnx"):
                    local_face_analysis(detector, recognizer, SimpleNamespace(type="cpu"))
                self.assertEqual(face_analysis.call_count, 1)

    def test_face_selection_bgr_and_normalization(self):
        import numpy as np
        from PIL import Image

        image = Image.new("RGBA", (3, 2), (11, 22, 33, 44))
        small = SimpleNamespace(bbox=[0, 0, 2, 2], normed_embedding=[1., 0.], embedding=None)
        large = SimpleNamespace(bbox=[2, 2, 7, 7], normed_embedding=None, embedding=np.array([3., 4.]))
        app = Mock()
        app.get.return_value = [small, large]
        actual = largest_face_embedding(app, image)
        np.testing.assert_allclose(actual, [.6, .8])
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(actual), 1)
        bgr = app.get.call_args.args[0]
        np.testing.assert_array_equal(bgr[0, 0], [33, 22, 11])
        self.assertTrue(bgr.flags.c_contiguous)
        large.normed_embedding = [0., 1.]
        np.testing.assert_array_equal(largest_face_embedding(app, image), [0., 1.])
        large.normed_embedding = large.embedding = None
        self.assertIsNone(largest_face_embedding(app, image))
        app.get.return_value = []
        self.assertIsNone(largest_face_embedding(app, image))

    def test_controller_and_fixed_modes_share_records_scores_and_actions(self):
        import numpy as np
        import torch
        from PIL import Image
        import controller_model
        from controller_model import TransportController, controller_inputs, load_controller, make_predictor, model_spec

        self.assertEqual(ACTIONS, ((.5, .65), (.5, .75), (.7, .65), (.7, .75), (1., .65), (1., .75)))
        self.assertIs(controller_model.ACTIONS, run_tuned_celeba.ACTIONS)
        self.assertIs(controller_model.DIRECTIONS, run_tuned_celeba.DIRECTIONS)
        validation = manifest_rows(VALIDATION)
        by_direction = {(row["attribute"], row["direction"]): row for row in reversed(validation)}
        training = [dict(by_direction[key], sample_id=f"synthetic_{i}", split="train")
                    for i, key in enumerate(DIRECTIONS)]

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            source = root / "source.png"
            image = Image.new("RGB", (8, 8))
            image.save(source)
            evaluator = Mock(id="evaluator-fixture", assets={"head_sha256": "head-fixture"},
                             thresholds=dict.fromkeys(TARGET_ATTRS, .5))
            evaluator.probability.side_effect = lambda img, _attr: img.getpixel((0, 0))[0] / 255
            evaluator.embedding.return_value = np.array([1., 0.], dtype=np.float32)

            def make_table(manifest):
                manifest_id = identifier(manifest)
                experiment = dict(mode="grid", manifest_id=manifest_id, configuration_id="grid", environment={})
                rows = []
                for item in manifest:
                    winner = ACTIONS[4] if item["attribute"] == "Hair_Color" else ACTIONS[3]
                    for row in candidate_records(item, ACTIONS, root, source, experiment):
                        pair = row["lambda"], row["tau"]
                        self.assertEqual(row["edit_config"], edit_config(*pair, row["cleanup"]))
                        self.assertEqual((row["t_start"], row["t_delta"], row["t_end"]),
                                         ({.65: .8, .75: .9}[row["tau"]], .15, .30))
                        self.assertEqual(row["seed"], SEED)
                        self.assertEqual(row["manifest_id"], manifest_id)
                        high_probability = (pair == winner) == (item["direction"] != "remove")
                        row["output_relative_path"] = "positive.png" if high_probability else "negative.png"
                        rows.append(dict(row, status="success"))
                self.assertEqual(len(set(map(candidate_key, rows))), len(rows))
                _, paired = score(candidate_groups(rows), evaluator, root)
                path = root / f'{manifest[0]["split"]}.jsonl'
                write_json(path, paired, lines=True)
                matrix, provenance = load_utilities(path, manifest)
                return path, matrix, provenance

            Image.new("RGB", (8, 8), (255, 0, 0)).save(root / "positive.png")
            image.save(root / "negative.png")
            val_path, val_utilities, evaluator_id = make_table(validation)
            train_path, train_utilities, training_evaluator_id = make_table(training)
            self.assertEqual(evaluator_id, training_evaluator_id)
            tuned = select(validation, read_rows(val_path))
            self.assertEqual(tuned["manifest_id"], identifier(validation))
            self.assertEqual(selected_actions(tuned, "global")(validation[0]), [ACTIONS[3]])
            self.assertEqual(selected_actions(tuned, "direction_specific")(validation[0]), [ACTIONS[4]])

            def features(manifest):
                embeddings = torch.zeros(len(manifest), 512)
                for i, row in enumerate(manifest):
                    embeddings[i, int(row["attribute"] != "Hair_Color")] = 1
                return embeddings

            checkpoint = root / "controller.pt"
            spec = {"revision": "test-only"}
            with patch.dict(train_transport_controller.HYPERPARAMETERS, max_epochs=35):
                train_transport_controller.fit(
                    controller_inputs(features(training), training), train_utilities,
                    controller_inputs(features(validation), validation), val_utilities, "cpu", checkpoint,
                    {**model_spec(), "clip": spec},
                )
            model, loaded = load_controller(checkpoint, "cpu")
            self.assertEqual(loaded["actions"], [list(pair) for pair in ACTIONS])
            validation_features = controller_inputs(features(validation), validation)
            labels = torch.tensor(val_utilities).div(train_transport_controller.HYPERPARAMETERS["temperature"]).softmax(dim=1)
            with torch.no_grad():
                torch.manual_seed(SEED)
                initial = TransportController().eval()(validation_features).log_softmax(dim=1)
                initial_kl = torch.nn.functional.kl_div(initial, labels, reduction="batchmean").item()
                expected_action = model(validation_features[:1]).argmax(dim=1).item()
            self.assertLess(loaded["best_validation_kl"], initial_kl)
            val_path.unlink()
            train_path.unlink()
            encoder = Mock()
            encoder.encode.return_value = features(validation[:1])
            with patch("controller_model.clip_spec", return_value=spec), patch("controller_model.FrozenClip", return_value=encoder):
                predictor = make_predictor(checkpoint, root, "cpu")

            request = dict(validation[0], image_path=str(source))
            args = SimpleNamespace(output_dir=root / "adaptive", limit=1, device="cpu", overwrite=False)
            paths = SimpleNamespace(celeba=SimpleNamespace(images_dir=root), sd_turbo_dir=root)
            baseline = SimpleNamespace(collect_environment_metadata=Mock(return_value={}), reset_all_seeds=Mock())
            pipeline = Mock(return_value=SimpleNamespace(images=[image]))
            with (patch.dict(sys.modules, {"run_baseline_celeba": baseline}),
                  patch.object(controller_inference, "validate_sd_turbo_paths", return_value={}),
                  patch.object(controller_inference, "load_pipeline", return_value=pipeline)):
                controller_inference.run_edits(
                    args, paths, [request], predictor_factory=lambda _device: predictor,
                    checkpoint={"controller_checkpoint": str(checkpoint), "controller_checkpoint_sha256": "fixture"},
                )
            results = list(read_rows(args.output_dir / "results.jsonl"))
            self.assertEqual(len(candidate_groups(results)), 1)
            self.assertEqual({row["predicted_action"] for row in results}, {expected_action})
            self.assertEqual({(row["lambda"], row["tau"]) for row in results}, {ACTIONS[expected_action]})
            self.assertEqual({row["cleanup"] for row in results}, set(CONDITIONS.values()))
            self.assertEqual({row["manifest_id"] for row in results}, {identifier([request])})
            self.assertEqual(encoder.encode.call_count, 1)
            self.assertTrue(all(Path(row["output_image_path"]).is_file() for row in results))


if __name__ == "__main__":
    unittest.main()
