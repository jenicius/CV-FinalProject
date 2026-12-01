"""Stable action, manifest, and paired-utility contracts for the controller."""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

from path_config import REPO_ROOT
from prepare_celeba_manifests import PROMPTS

LAMBDAS = (0.5, 0.7, 1.0)
TIMESTEPS = (0.65, 0.75)
ACTIONS = tuple(product(LAMBDAS, TIMESTEPS))
DIRECTIONS = tuple(PROMPTS)
CONDITIONS = {"no_refinement": False, "refinement": True}
REQUEST_FIELDS = ("sample_id", "split", "filename", "attribute", "direction", "source_prompt", "target_prompt")
VALIDATION_MANIFEST = REPO_ROOT / "manifests" / "validation.jsonl"
OBJECTIVE = "transport-utility-v1"
SEED = 42
IMAGE_SIZE = 512


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{number}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Expected a JSON object at {path}:{number}")
                yield row


def atomic_write(path, writer, *, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8"}
    stream = NamedTemporaryFile(dir=path.parent, delete=False, **options)
    temporary = Path(stream.name)
    try:
        with stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_jsonl(path, rows):
    def write(stream):
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    atomic_write(path, write)


def identifier(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def direction(row):
    return row["attribute"], row["direction"]


def load_requests(path):
    rows = list(read_jsonl(path))
    seen = set()
    for row in rows:
        for field in REQUEST_FIELDS:
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"Missing or invalid {field} in {path}")
        for field in ("sample_id", "split", "filename"):
            name = row[field]
            if name in (".", "..") or any(char in name for char in '/\\:\x00'):
                raise ValueError(f"Invalid {field} in {path}: {name!r}")
        if row["sample_id"] in seen:
            raise ValueError(f"Duplicate sample ID in {path}: {row['sample_id']}")
        seen.add(row["sample_id"])
        if direction(row) not in PROMPTS:
            raise ValueError(f"Unknown editing direction for {row['sample_id']}: {direction(row)}")
        if row.get("image_path") is not None and not isinstance(row["image_path"], str):
            raise ValueError(f"Invalid image_path for {row['sample_id']}")
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def validate_balanced_split(rows, partitions, split, partition_id, per_direction):
    if Counter(map(direction, rows)) != Counter(dict.fromkeys(DIRECTIONS, per_direction)):
        raise ValueError(f"Expected {per_direction} requests per direction in the {split} manifest")
    filenames = {row["filename"] for row in rows}
    if len(filenames) != len(rows):
        raise ValueError(f"The {split} manifest contains duplicate source filenames")
    for row in rows:
        if row["split"] != split or partitions.get(row["filename"]) != partition_id:
            raise ValueError(f"{row['filename']} must be in official CelebA {split} partition {partition_id}")
        if (row["source_prompt"], row["target_prompt"]) != PROMPTS[direction(row)]:
            raise ValueError(f"Unexpected prompt template for {row['sample_id']}")


def edit_config(lam, tau, cleanup):
    return {
        "noise_samples": 1, "n_steps": 1, "t_start": round(tau + 0.15, 2),
        "t_end": 0.30, "t_delta": 0.15, "step_scale": lam, "cleanup": cleanup,
    }


def resolve_source(paths, row, *, official=False):
    recorded = row.get("image_path")
    if not official and recorded and Path(recorded).is_file():
        return Path(recorded).resolve()
    return (paths.celeba.images_dir / row["filename"]).resolve()


def load_utilities(path, requests):
    """Join the shared scorer's paired utilities in manifest and action order."""
    expected = {row["sample_id"]: row for row in requests}
    manifest_id = identifier(requests)
    utilities, evaluators = {}, set()
    if not path.is_file():
        raise FileNotFoundError(f"Missing shared scorer utilities at {path}. Score candidates with the recovered evaluator first.")
    for row in read_jsonl(path):
        sid = row.get("sample_id")
        if sid not in expected or any(row.get(field) != expected[sid][field] for field in REQUEST_FIELDS):
            raise ValueError(f"Utility request metadata does not match the manifest in {path}: {sid}")
        if row.get("manifest_id") not in (None, manifest_id):
            raise ValueError(f"Utility manifest identifier differs in {path}: {sid}")
        if row.get("objective") != OBJECTIVE:
            raise ValueError(f"Expected the shared {OBJECTIVE} objective in {path}")
        evaluator = row.get("evaluator_id"), row.get("checkpoint_sha256")
        if any(not isinstance(value, str) or not value for value in evaluator):
            raise ValueError(f"Missing shared evaluator or checkpoint identifier in {path}")
        evaluators.add(evaluator)
        action = row.get("lambda"), row.get("tau")
        if (
            any(type(parameter) not in (int, float) for parameter in action)
            or action not in ACTIONS or type(row.get("seed")) is not int or row["seed"] != SEED
        ):
            raise ValueError(f"Unexpected action or seed for {sid} in {path}: {action}")
        key = sid, action
        if key in utilities:
            raise ValueError(f"Duplicate paired utility in {path}: {key}")
        value = row.get("utility")
        conditions = row.get("condition_utilities")
        if (
            type(value) not in (int, float) or not math.isfinite(value)
            or not isinstance(conditions, dict) or conditions.keys() != CONDITIONS.keys()
            or any(type(v) not in (int, float) or not math.isfinite(v) or not -2 <= v <= 1.75
                   for v in conditions.values())
            or not math.isclose(value, sum(conditions.values()) / 2, abs_tol=1e-8)
        ):
            raise ValueError(f"Invalid paired utility in {path}: {key}")
        utilities[key] = value
    missing = [(sid, action) for sid in expected for action in ACTIONS if (sid, action) not in utilities]
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} paired utilities (first: {missing[0]})")
    if len(evaluators) != 1:
        raise ValueError(f"Expected one shared evaluator in {path}")
    evaluator_id, checkpoint_sha256 = evaluators.pop()
    return (
        [[utilities[sid, action] for action in ACTIONS] for sid in expected],
        {"evaluator_id": evaluator_id, "checkpoint_sha256": checkpoint_sha256, "objective": OBJECTIVE},
    )
