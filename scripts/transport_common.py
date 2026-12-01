"""Data contracts shared by transport generation, offline scoring and selection."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from path_config import REPO_ROOT
from prepare_celeba_manifests import PROMPTS

VALIDATION = REPO_ROOT / "manifests" / "validation.jsonl"
GRID_FILE = REPO_ROOT / "configs" / "transport_grid.json"
CONDITIONS = {"no_refinement": False, "refinement": True}
REQUEST_FIELDS = ("sample_id", "split", "filename", "attribute", "direction", "source_prompt", "target_prompt")
TARGET_ATTRS = ("Blond_Hair", "Smiling", "Eyeglasses", "Mustache")  # checkpoint logit order
SEED = 42
OBJECTIVE = "transport-utility-v1"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{number}") from exc


def write_json(path, value, *, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            if lines:
                for row in value:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            else:
                json.dump(value, stream, indent=2, allow_nan=False)
                stream.write("\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def identifier(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def grid_pairs():
    grid = read_json(GRID_FILE)
    return list(itertools.product(grid["lambda"], grid["tau"]))


def edit_config(lam, tau, cleanup):
    return dict(noise_samples=1, n_steps=1, t_start=round(tau + 0.15, 10),
                t_end=0.30, t_delta=0.15, step_scale=lam, cleanup=cleanup)


def direction_name(row):
    key = row["attribute"], row["direction"]
    if key not in PROMPTS:
        raise ValueError(f"Unknown editing direction {key}")
    return "/".join(key)


def manifest_rows(path):
    rows = list(read_rows(path))
    seen = set()
    for row in rows:
        for field in REQUEST_FIELDS:
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"Missing or empty manifest field {field}")
        # These values become path components on Kaggle.
        for field in ("sample_id", "split", "filename"):
            name = row[field]
            if name in (".", "..") or any(c in name for c in '/\\:\x00'):
                raise ValueError(f"Invalid {field}: {name!r}")
        if row["sample_id"] in seen:
            raise ValueError(f"Duplicate sample ID: {row['sample_id']}")
        seen.add(row["sample_id"])
    if len({r["split"] for r in rows}) != 1:
        raise ValueError("Expected a nonempty single-split manifest")
    return rows


def candidate_key(row):
    return row["sample_id"], row["lambda"], row["tau"], row["refinement_condition"], row["seed"]


def quality(probability, threshold, present, similarity):
    if not 0 <= probability <= 1 or not 0 < threshold < 1:
        raise ValueError("Invalid classifier probability or frozen threshold")
    if present:
        success = probability >= threshold
        margin = (probability - threshold) / (1 - threshold)
    else:
        success = probability < threshold
        margin = (threshold - probability) / threshold
    margin = max(-1., min(1., margin))
    if similarity is not None and not math.isfinite(similarity):
        raise ValueError("Invalid identity similarity")
    utility = -1. if similarity is None else success + 0.25 * margin + 0.5 * max(0., min(1., similarity))
    return success, margin, utility
