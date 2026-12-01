"""Frozen CLIP source features and the trainable six-action MLP."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from controller_data import ACTIONS, DIRECTIONS, atomic_write, direction, file_digest, identifier, resolve_source

CLIP_ID = "openai/clip-vit-base-patch32"
ARCHITECTURE = {"embedding_dim": 512, "hidden_sizes": [128, 128], "activation": "relu", "dropout": 0.1}
CHECKPOINT_VERSION = 1


class TransportController(nn.Module):
    def __init__(self):
        super().__init__()
        first, second = ARCHITECTURE["hidden_sizes"]
        dropout = ARCHITECTURE["dropout"]
        self.net = nn.Sequential(
            nn.Linear(ARCHITECTURE["embedding_dim"] + len(DIRECTIONS), first),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(first, second),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(second, len(ACTIONS)),
        )

    def forward(self, inputs):
        return self.net(inputs)


def controller_inputs(embeddings, requests):
    indices = torch.tensor([DIRECTIONS.index(direction(row)) for row in requests], device=embeddings.device)
    encoded = F.one_hot(indices, num_classes=len(DIRECTIONS)).to(dtype=embeddings.dtype)
    return torch.cat((embeddings, encoded), dim=1)


def clip_spec(directory):
    """Identify the exact local model and image processor independently of their mount path."""
    safe_weights = directory / "model.safetensors"
    weights = safe_weights if safe_weights.is_file() else directory / "pytorch_model.bin"
    config = directory / "config.json"
    preprocessing = directory / "preprocessor_config.json"
    missing = [str(path) for path in (config, preprocessing, weights) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required local {CLIP_ID} snapshot files are missing: {', '.join(missing)}")
    hashes = {path.name: file_digest(path) for path in (config, preprocessing, weights)}
    return {
        "id": CLIP_ID,
        "revision": identifier(hashes),
        "files_sha256": hashes,
        "preprocessing": {
            "processor": "Hugging Face AutoImageProcessor (PIL backend)",
            "config": json.loads(preprocessing.read_text(encoding="utf-8")),
            "source_mode": "RGB",
            "embedding": "L2-normalized projected vision output",
            "dtype": "float32",
        },
    }


class FrozenClip:
    def __init__(self, directory, spec, device):
        from transformers import AutoImageProcessor, CLIPVisionModelWithProjection

        if torch.device(device).type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True, use_fast=False)
        model, loading = CLIPVisionModelWithProjection.from_pretrained(
            directory, local_files_only=True, output_loading_info=True,
            use_safetensors="model.safetensors" in spec["files_sha256"],
        )
        if loading.get("missing_keys") or loading.get("mismatched_keys"):
            raise ValueError(f"Incomplete CLIP vision weights in {directory}: {loading}")
        config = model.config
        if (config.patch_size, config.hidden_size, config.num_hidden_layers, config.projection_dim) != (32, 768, 12, 512):
            raise ValueError(f"Expected the {CLIP_ID} vision encoder in {directory}")
        self.model = model.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
        self.device = device

    @torch.inference_mode()
    def encode(self, image):
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"]
        pixels = pixels.to(device=self.device, dtype=torch.float32)
        return F.normalize(self.model(pixel_values=pixels).image_embeds, dim=-1)


def cached_embeddings(requests, paths, cache_dir, spec, encoder_for, environment):
    from PIL import Image

    sources = [resolve_source(paths, row, official=True) for row in requests]
    cache_key = identifier({
        "encoder": spec, "source_sha256": [file_digest(source) for source in sources],
        "environment": environment,
    })
    cache = cache_dir / f"{cache_key}.pt"
    if cache.is_file():
        embeddings = torch.load(cache, map_location="cpu", weights_only=True)
    else:
        encoder = encoder_for()
        features = []
        for source in sources:
            with Image.open(source) as raw:
                features.append(encoder.encode(raw.convert("RGB")).cpu())
        embeddings = torch.cat(features)
        atomic_write(cache, lambda stream: torch.save(embeddings, stream), binary=True)
        print(f"Cached {len(embeddings)} source embeddings at {cache}", flush=True)
    if (
        embeddings.shape != (len(requests), ARCHITECTURE["embedding_dim"])
        or embeddings.dtype != torch.float32
        or not torch.isfinite(embeddings).all()
    ):
        raise ValueError(f"Invalid frozen feature matrix at {cache}")
    return embeddings


def model_spec():
    return {
        "format_version": CHECKPOINT_VERSION,
        "actions": [list(action) for action in ACTIONS],
        "directions": [list(key) for key in DIRECTIONS],
        "architecture": ARCHITECTURE,
    }


def load_controller(path: Path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if any(checkpoint.get(key) != value for key, value in model_spec().items()):
        raise ValueError(f"Incompatible controller architecture, action grid or direction order in {path}")
    model = TransportController()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint


def make_predictor(path, clip_dir, device):
    model, checkpoint = load_controller(path, device)
    spec = clip_spec(clip_dir)
    if spec != checkpoint["clip"]:
        raise ValueError(f"CLIP snapshot in {clip_dir} differs from the controller's training snapshot")
    encoder = FrozenClip(clip_dir, spec, device)

    @torch.inference_mode()
    def predict(image, request):
        inputs = controller_inputs(encoder.encode(image), [request])
        return int(model(inputs).argmax(dim=1).item())

    return predict
