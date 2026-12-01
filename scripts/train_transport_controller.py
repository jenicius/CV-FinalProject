"""Fit the controller from frozen CLIP source features and shared scored utilities."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from controller_data import (
    SEED, VALIDATION_MANIFEST, atomic_write, file_digest, identifier, load_requests, load_utilities,
    validate_balanced_split,
)
from path_config import DEFAULT_PATHS_CONFIG, load_project_paths
from prepare_celeba_manifests import parse_partition_file

HYPERPARAMETERS = {
    "temperature": 0.25, "optimizer": "AdamW", "learning_rate": 1e-3, "weight_decay": 1e-4,
    "batch_size": 64, "max_epochs": 100, "patience": 10,
}


def fit(train_inputs, train_utilities, val_inputs, val_utilities, device, destination, metadata):
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, TensorDataset

    from controller_model import TransportController

    torch.manual_seed(SEED)
    model = TransportController().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=HYPERPARAMETERS["learning_rate"], weight_decay=HYPERPARAMETERS["weight_decay"],
    )

    def loader(inputs, utilities, shuffle=False):
        targets = F.softmax(torch.tensor(utilities, dtype=torch.float32) / HYPERPARAMETERS["temperature"], dim=1)
        return DataLoader(
            TensorDataset(inputs, targets), batch_size=HYPERPARAMETERS["batch_size"], shuffle=shuffle,
            generator=torch.Generator().manual_seed(SEED),
        )

    training = loader(train_inputs, train_utilities, shuffle=True)
    validation = loader(val_inputs, val_utilities)

    def loss_for(inputs, targets):
        return F.kl_div(model(inputs.to(device)).log_softmax(dim=1), targets.to(device), reduction="batchmean")

    best, best_epoch = math.inf, 0
    for epoch in range(1, HYPERPARAMETERS["max_epochs"] + 1):
        model.train()
        for inputs, targets in training:
            optimizer.zero_grad(set_to_none=True)
            loss_for(inputs, targets).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            validation_kl = sum(loss_for(inputs, targets).item() * len(inputs) for inputs, targets in validation)
            validation_kl /= len(val_inputs)
        if not math.isfinite(validation_kl):
            raise ValueError(f"Non-finite validation KL at epoch {epoch}")
        print(f"Epoch {epoch:3d} validation KL {validation_kl:.8f}", flush=True)
        if validation_kl < best:
            best, best_epoch = validation_kl, epoch
            checkpoint = {
                **metadata,
                "model_state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                "best_validation_kl": best,
                "selected_epoch": best_epoch,
            }
            atomic_write(destination, lambda stream: torch.save(checkpoint, stream), binary=True)
        if epoch - best_epoch >= HYPERPARAMETERS["patience"]:
            break
    return best, best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths-config", type=Path, default=DEFAULT_PATHS_CONFIG)
    parser.add_argument("--train-manifest", type=Path, help="Defaults to <output_dir>/manifests/controller_train.jsonl")
    parser.add_argument("--train-utilities", type=Path, required=True, help="Training utilities.jsonl from the shared scorer")
    parser.add_argument("--validation-utilities", type=Path, required=True, help="Utilities for the committed validation manifest")
    parser.add_argument("--clip-dir", type=Path, required=True, help="Local openai/clip-vit-base-patch32 snapshot")
    parser.add_argument("--cache-dir", type=Path, help="Frozen feature cache under <output_dir>/controller by default")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint path under <output_dir>/controller by default")
    parser.add_argument("--device", help="Torch device, defaults to CUDA when available")
    args = parser.parse_args()

    paths = load_project_paths(args.paths_config)
    train_manifest = args.train_manifest or paths.output_dir / "manifests" / "controller_train.jsonl"
    train_requests = load_requests(train_manifest)
    validation_requests = load_requests(VALIDATION_MANIFEST)
    partitions = parse_partition_file(paths.celeba.partition_file)
    validate_balanced_split(train_requests, partitions, "train", 0, 50)
    validate_balanced_split(validation_requests, partitions, "validation", 1, 10)
    train_utilities, evaluator = load_utilities(args.train_utilities, train_requests)
    validation_utilities, validation_evaluator = load_utilities(args.validation_utilities, validation_requests)
    if evaluator != validation_evaluator:
        raise ValueError("Train and validation utilities must use the same frozen evaluator")

    # Configure deterministic CUDA matrix operations before initializing PyTorch.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import transformers
    from PIL import __version__ as pillow_version
    from controller_model import FrozenClip, cached_embeddings, clip_spec, controller_inputs, model_spec

    torch.use_deterministic_algorithms(True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    environment = {
        "torch": str(torch.__version__), "transformers": transformers.__version__, "pillow": pillow_version,
        "device": device, "gpu": torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
    }
    spec = clip_spec(args.clip_dir)
    root = paths.output_dir / "controller"
    cache_dir = args.cache_dir or root / "clip_cache"
    destination = args.checkpoint or root / "controller.pt"
    encoder = None

    def encoder_for():
        nonlocal encoder
        if encoder is None:
            encoder = FrozenClip(args.clip_dir, spec, device)
        return encoder

    train = cached_embeddings(train_requests, paths, cache_dir, spec, encoder_for, environment)
    validation = cached_embeddings(validation_requests, paths, cache_dir, spec, encoder_for, environment)
    del encoder
    metadata = {
        **model_spec(), "clip": spec, "seed": SEED, "hyperparameters": HYPERPARAMETERS, "environment": environment,
        "evaluator": evaluator,
        "training_manifest": {"path": str(train_manifest), "id": identifier(train_requests)},
        "validation_manifest": {"path": str(VALIDATION_MANIFEST), "id": identifier(validation_requests)},
        "training_utilities_sha256": file_digest(args.train_utilities),
        "validation_utilities_sha256": file_digest(args.validation_utilities),
    }
    best, epoch = fit(
        controller_inputs(train, train_requests), train_utilities,
        controller_inputs(validation, validation_requests), validation_utilities,
        device, destination, metadata,
    )
    print(f"Selected epoch {epoch} with validation KL {best:.8f}. Checkpoint at {destination}")


if __name__ == "__main__":
    main()
