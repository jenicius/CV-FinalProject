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
CLIP_ID = "openai/clip-vit-base-patch32"
DIRECTIONS = tuple(PROMPTS)
SEED = 42
IMAGE_SIZE = 512
T_DELTA = 0.15
T_END = 0.30
OBJECTIVE = "transport-utility-v1"
GENERATION_FAILURE = -2.0
FACE_FAILURE = -1.0
MAX_UTILITY = 1.75


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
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
    tmp = Path(stream.name)
    try:
        with stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value, *, lines=False):
    def write(stream):
        if lines:
            for row in value:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        else:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
    atomic_write(path, write)


def identifier(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _action_order():
    grid = read_json(GRID_FILE)
    return tuple(itertools.product(grid["lambda"], grid["tau"]))


ACTIONS = _action_order()


def grid_pairs():
    return list(ACTIONS)


def edit_config(lam, tau, cleanup):
    return dict(noise_samples=1, n_steps=1, t_start=round(tau + T_DELTA, 10),
                t_end=T_END, t_delta=T_DELTA, step_scale=lam, cleanup=cleanup)


def direction(row):
    key = row["attribute"], row["direction"]
    if key not in PROMPTS:
        raise ValueError(f"Unknown editing direction {key}")
    return key


def direction_name(row):
    return "/".join(direction(row))


def target_for(row):
    attribute, edit_direction = direction(row)
    return ("Blond_Hair" if attribute == "Hair_Color" else attribute), edit_direction != "remove"


def manifest_rows(path, *, single_split=True):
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
        direction(row)
        if row.get("image_path") is not None and not isinstance(row["image_path"], str):
            raise ValueError(f"Invalid image_path for {row['sample_id']}")
        seen.add(row["sample_id"])
    if not rows or (single_split and len({r["split"] for r in rows}) != 1):
        raise ValueError(f"Expected a nonempty {'single-split ' if single_split else ''}manifest: {path}")
    return rows


def resolve_source(paths, row, *, official=False):
    recorded = row.get("image_path")
    if not official and recorded and Path(recorded).is_file():
        return Path(recorded).resolve()
    return (paths.celeba.images_dir / row["filename"]).resolve()


def candidate_key(row):
    return row["sample_id"], row["lambda"], row["tau"], row["refinement_condition"], row["seed"]


def attribute_success(probability, threshold, present):
    if not 0 <= probability <= 1 or not 0 < threshold < 1:
        raise ValueError("Invalid classifier probability or frozen threshold")
    return probability >= threshold if present else probability < threshold


def quality(probability, threshold, present, similarity):
    success = attribute_success(probability, threshold, present)
    if present:
        margin = (probability - threshold) / (1 - threshold)
    else:
        margin = (threshold - probability) / threshold
    margin = max(-1., min(1., margin))
    if similarity is not None and not math.isfinite(similarity):
        raise ValueError("Invalid identity similarity")
    utility = FACE_FAILURE if similarity is None else success + 0.25 * margin + 0.5 * max(0., min(1., similarity))
    return success, margin, utility


def paired_utility(conditions):
    if (not isinstance(conditions, dict) or conditions.keys() != CONDITIONS.keys()
            or any(type(value) not in (int, float) or not GENERATION_FAILURE <= value <= MAX_UTILITY
                   for value in conditions.values())):
        raise ValueError("Invalid paired utility conditions")
    return sum(conditions.values()) / len(CONDITIONS)


def utility_record(row, conditions, evaluator):
    fields = (*REQUEST_FIELDS, "lambda", "tau", "seed")
    return {
        **{field: row[field] for field in fields}, "manifest_id": row.get("manifest_id"),
        "evaluator_id": evaluator.id, "checkpoint_sha256": evaluator.assets["head_sha256"],
        "objective": OBJECTIVE, "condition_utilities": conditions, "utility": paired_utility(conditions),
    }


def utility_matrix(manifest, rows):
    """Validate a complete shared scorer table and join it in manifest/action order."""
    requests = {row["sample_id"]: row for row in manifest}
    manifest_id = identifier(manifest)
    pending = {(sid, action) for sid in requests for action in ACTIONS}
    values, evaluators = {}, set()
    for row in rows:
        sid, action = row.get("sample_id"), (row.get("lambda"), row.get("tau"))
        key = sid, action
        if any(type(value) not in (int, float) for value in action) or key not in pending:
            raise ValueError(f"Unexpected or duplicate sample/action: {key}")
        pending.remove(key)
        if (row.get("manifest_id") != manifest_id or type(row.get("seed")) is not int
                or row["seed"] != SEED or row.get("objective") != OBJECTIVE
                or any(row.get(field) != requests[sid][field] for field in REQUEST_FIELDS)):
            raise ValueError(f"Utility provenance or protocol mismatch for {key}")
        value = row.get("utility")
        if type(value) not in (int, float) or value != paired_utility(row.get("condition_utilities")):
            raise ValueError(f"Invalid paired utility for {key}")
        evaluator = row.get("evaluator_id"), row.get("checkpoint_sha256")
        if any(not isinstance(field, str) or not field for field in evaluator):
            raise ValueError(f"Missing evaluator identifiers for {key}")
        evaluators.add(evaluator)
        values[key] = value
    if pending:
        raise ValueError(f"Missing {len(pending)} paired utilities. Complete the grid before selection or training.")
    if len(evaluators) != 1:
        raise ValueError("Mixed evaluator checkpoints or assets")
    evaluator_id, checkpoint_sha256 = evaluators.pop()
    return (
        [[values[sid, action] for action in ACTIONS] for sid in requests],
        {"evaluator_id": evaluator_id, "checkpoint_sha256": checkpoint_sha256, "objective": OBJECTIVE},
    )
