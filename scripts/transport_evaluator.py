"""The original baseline's attribute and identity evaluation, with offline assets."""
from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from transport_common import CLIP_ID, IMAGE_SIZE, TARGET_ATTRS, file_digest, identifier

EVALUATOR_PROTOCOL = "baseline-faceanalysis-v1"


def center_crop_512(path):
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        rgb = image.convert("RGB")
    side = min(rgb.size)
    resample = getattr(Image, "Resampling", Image).LANCZOS
    crop = ImageOps.fit(rgb, (side, side), method=resample, centering=(0.5, 0.5))
    return crop.resize((IMAGE_SIZE, IMAGE_SIZE), resample=resample)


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
    if not isinstance(state, dict) or state.get("clip_id") != CLIP_ID:
        raise ValueError(f"Expected the original classifier checkpoint for {CLIP_ID}: {path}")
    try:
        thresholds = {a: float(state["thresholds"][a]) for a in TARGET_ATTRS}
        agreement = state["val_agreement"]
        weights = state["head_state_dict"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid original CelebA classifier checkpoint format: {path}") from exc
    if not all(0 < t < 1 for t in thresholds.values()):
        raise ValueError("Frozen thresholds must lie strictly between zero and one")
    head = torch.nn.Linear(projection_dim, len(TARGET_ATTRS))
    head.load_state_dict(weights, strict=True)
    return head.to(device).eval().requires_grad_(False), thresholds, agreement


def local_face_analysis(detector, recognizer, device):
    from insightface.app import FaceAnalysis

    providers = ["CPUExecutionProvider"]
    ctx = -1
    if device.type == "cuda":
        ctx = device.index or 0
        providers.insert(0, ("CUDAExecutionProvider", {"device_id": ctx}))
    # InsightFace 0.7.3 returns this pack directory immediately when it exists.
    # Stage just the two explicit assets so no other ONNX model can be selected.
    # Keep the staging directory alive with `app` so ONNX Runtime provider fallbacks
    # (which reload the ONNX file from disk) still find the model files.
    tmpdir = TemporaryDirectory(prefix="chordedit-faceanalysis-")
    try:
        models = Path(tmpdir.name) / "models" / "buffalo_l"
        models.mkdir(parents=True)
        for asset in (detector, recognizer):
            if not asset.is_file():
                raise FileNotFoundError(f"Missing buffalo_l asset: {asset}")
            destination = models / asset.name
            try:
                destination.symlink_to(asset.resolve())
            except OSError:
                shutil.copyfile(asset, destination)
        app = FaceAnalysis(name="buffalo_l", root=tmpdir.name, providers=providers,
                           allowed_modules=["detection", "recognition"])
        if not {"detection", "recognition"} <= app.models.keys():
            raise ValueError("Expected the buffalo_l detector and ArcFace recognition models")
        app.prepare(ctx_id=ctx, det_size=(256, 256))
    except Exception:
        tmpdir.cleanup()
        raise
    app._chordedit_staging_dir = tmpdir
    return app


def largest_face_embedding(app, image):
    import numpy as np

    rgb = np.asarray(image.convert("RGB"))
    faces = app.get(rgb[:, :, ::-1].copy())
    if not faces:
        return None
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    embedding = face.normed_embedding
    if embedding is None:
        raw = face.embedding
        if raw is None:
            return None
        norm = np.linalg.norm(raw)
        if not np.isfinite(norm) or norm <= 0:
            return None
        embedding = raw / max(norm, 1e-8)
    embedding = np.asarray(embedding, dtype=np.float32)
    return embedding if np.isfinite(embedding).all() and np.any(embedding) else None


class FrozenEvaluator:
    def __init__(self, head: Path, clip: Path, buffalo: Path, device=None):
        detector, recognition, weights = evaluator_assets(head, clip, buffalo)
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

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
        self.head, self.thresholds, self.val_agreement = load_attribute_head(head, cfg.projection_dim, self.device)
        self.face_analysis = local_face_analysis(detector, recognition, self.device)
        self.assets = {
            "head_sha256": file_digest(head), "clip_id": CLIP_ID, "protocol": EVALUATOR_PROTOCOL,
            "clip_files": {p.name: file_digest(p) for p in [clip / "config.json", clip / "preprocessor_config.json", *weights]},
            "buffalo_l": {p.name: file_digest(p) for p in (detector, recognition)},
        }
        self.id = identifier(self.assets)

    def predict_probs(self, images):
        """Preserve the baseline's feature normalization, batch size, and sigmoid."""
        import torch

        features = []
        with torch.no_grad():
            for i in range(0, len(images), 32):
                inputs = self.processor(images=images[i:i + 32], return_tensors="pt").to(self.device)
                embeds = self.encoder(**inputs).image_embeds
                features.append(embeds / embeds.norm(dim=-1, keepdim=True).clamp(min=1e-8))
            return torch.sigmoid(self.head(torch.cat(features))).cpu().numpy()

    def probability(self, image, attribute):
        return float(self.predict_probs([image])[0, TARGET_ATTRS.index(attribute)])

    def embedding(self, image):
        return largest_face_embedding(self.face_analysis, image)
