"""Local-only inference adapter for the original CelebA CLIP head and buffalo_l."""
from __future__ import annotations

from pathlib import Path

from transport_common import TARGET_ATTRS, file_digest, identifier

CLIP_ID = "openai/clip-vit-base-patch32"


def evaluator_assets(head, clip, buffalo):
    detector = buffalo / "det_10g.onnx"
    recognition = buffalo / "w600k_r50.onnx"
    files = [head, clip / "config.json", clip / "preprocessor_config.json", detector, recognition]
    weights = sorted(p for p in clip.glob("*") if p.name.startswith(("pytorch_model", "model"))
                     and p.name.endswith((".bin", ".safetensors", ".index.json")))
    missing = [str(p) for p in files if not p.is_file()]
    if not any(p.suffix in (".bin", ".safetensors") for p in weights):
        missing.append(f"PyTorch or safetensors CLIP encoder weights in {clip}")
    if missing:
        raise FileNotFoundError("Offline scoring requires the original evaluator assets. Missing:\n  "
                                + "\n  ".join(missing) + "\nMount the recovered checkpoint and local models.")
    return detector, recognition, weights


def load_attribute_head(path, projection_dim, device):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["clip_id"] != CLIP_ID:
        raise ValueError(f"Expected checkpoint encoder {CLIP_ID}, found {state['clip_id']}")
    thresholds = {a: float(state["thresholds"][a]) for a in TARGET_ATTRS}
    if not all(0 < t < 1 for t in thresholds.values()):
        raise ValueError("Frozen thresholds must lie strictly between zero and one")
    head = torch.nn.Linear(projection_dim, len(TARGET_ATTRS))
    head.load_state_dict(state["head_state_dict"], strict=True)
    return head.to(device).eval().requires_grad_(False), thresholds


class FrozenEvaluator:
    def __init__(self, head: Path, clip: Path, buffalo: Path, device=None):
        detector, recognition, weights = evaluator_assets(head, clip, buffalo)
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        from insightface.model_zoo import get_model

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.processor = CLIPImageProcessor.from_pretrained(str(clip), local_files_only=True)
        self.encoder, info = CLIPVisionModelWithProjection.from_pretrained(
            str(clip), local_files_only=True, output_loading_info=True)
        if info["missing_keys"] or info.get("mismatched_keys"):
            raise ValueError(f"Incomplete pretrained CLIP vision encoder in {clip}: {info['missing_keys']}")
        cfg = self.encoder.config
        if (cfg.patch_size, cfg.hidden_size, cfg.num_hidden_layers, cfg.projection_dim) != (32, 768, 12, 512):
            raise ValueError(f"Expected CLIP ViT-B/32 vision architecture in {clip}")
        self.encoder.to(self.device).eval().requires_grad_(False)
        self.head, self.thresholds = load_attribute_head(head, cfg.projection_dim, self.device)

        providers = ["CPUExecutionProvider"]
        ctx = -1
        if self.device.type == "cuda":
            ctx = self.device.index or 0
            providers.insert(0, ("CUDAExecutionProvider", {"device_id": ctx}))
        self.detector = get_model(str(detector.resolve()), providers=providers, download=False)
        self.recognizer = get_model(str(recognition.resolve()), providers=providers, download=False)
        self.detector.prepare(ctx, input_size=(256, 256), det_thresh=0.5)
        self.recognizer.prepare(ctx)
        self.assets = {
            "head_sha256": file_digest(head), "clip_id": CLIP_ID,
            "clip_files": {p.name: file_digest(p) for p in [clip / "config.json", clip / "preprocessor_config.json", *weights]},
            "buffalo_l": {p.name: file_digest(p) for p in (detector, recognition)},
        }
        self.id = identifier(self.assets)

    def probability(self, image, attribute):
        import torch

        with torch.inference_mode():
            inputs = self.processor(images=[image], return_tensors="pt").to(self.device)
            embeds = self.encoder(**inputs).image_embeds
            features = embeds / embeds.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            return self.head(features).sigmoid()[0, TARGET_ATTRS.index(attribute)].item()

    def embedding(self, image):
        import numpy as np
        from insightface.app.common import Face

        bgr = np.asarray(image)[:, :, ::-1].copy()
        boxes, landmarks = self.detector.detect(bgr)
        if not len(boxes) or landmarks is None:
            return None
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        i = int(areas.argmax())
        points = landmarks[i]
        if (areas[i] <= 0 or points.shape != (5, 2) or not np.isfinite(points).all()
                or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2):
            return None
        embedding = self.recognizer.get(bgr, Face(kps=points))
        if embedding is None:
            return None
        norm = np.linalg.norm(embedding)
        return embedding / norm if np.isfinite(norm) and norm > 0 else None
