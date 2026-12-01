"""Score paired candidate records offline, independently of SD-Turbo and split."""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from transport_common import (
    CONDITIONS, OBJECTIVE, REQUEST_FIELDS, candidate_key, direction_name,
    quality, read_rows, write_json,
)
from transport_evaluator import FrozenEvaluator


def candidate_groups(records):
    """Last attempt wins for an identical key. Incomplete pairs cannot be averaged."""
    requests, groups = {}, defaultdict(dict)
    for row in records:
        sid, lam, tau, condition, seed = candidate_key(row)
        direction_name(row)
        if condition not in CONDITIONS or row["cleanup"] is not CONDITIONS[condition]:
            raise ValueError(f"Inconsistent refinement condition for {sid}")
        if row["status"] not in ("success", "failure"):
            raise ValueError(f"Unknown generation status for {sid}: {row['status']}")
        if not (math.isfinite(lam) and math.isfinite(tau) and type(seed) is int):
            raise ValueError(f"Invalid transport pair or seed for {sid}")
        request = tuple(row[k] for k in REQUEST_FIELDS) + (row["source_image_path"], row.get("manifest_id"))
        if requests.setdefault(sid, request) != request:
            raise ValueError(f"Conflicting request metadata for {sid}")
        groups[sid, lam, tau, seed][condition] = row
    if not groups:
        raise ValueError("Candidate log is empty")
    for key, pair in groups.items():
        if pair.keys() != CONDITIONS.keys():
            raise ValueError(f"Missing refinement partner for {key}. Finish generation and rescore.")
    return groups


def rgb(path, crop_source=False):
    from PIL import Image, ImageOps

    with Image.open(path) as raw:
        image = raw.convert("RGB")
    if crop_source:
        side = min(image.size)
        resample = Image.Resampling.LANCZOS
        image = ImageOps.fit(image, (side, side), method=resample).resize((512, 512), resample)
    return image


def score(groups, evaluator, records_dir, images_dir=None):
    @lru_cache(maxsize=1024)
    def source_embedding(path):
        return evaluator.embedding(rgb(path, crop_source=True))

    measurements, utilities = [], []
    for pair in groups.values():
        by_condition = {}
        for condition in CONDITIONS:
            row = pair[condition]
            target = "Blond_Hair" if row["attribute"] == "Hair_Color" else row["attribute"]
            present = row["direction"] != "remove"
            threshold = evaluator.thresholds[target]
            measured = dict(row, objective=OBJECTIVE, evaluator_id=evaluator.id,
                            checkpoint_sha256=evaluator.assets["head_sha256"], target_attribute=target,
                            target_state=1 if present else -1, probability=None, threshold=threshold,
                            attribute_success=None, signed_margin=None, arcface_cosine_sim=None,
                            source_face_detected=None, output_face_detected=None, face_detection_failure=None,
                            generation_failure=row["status"] == "failure", utility=-2.)
            if row["status"] == "success":
                # A relative path travels with its log when outputs are re-mounted.
                output = records_dir / row.get("output_relative_path", row["output_image_path"])
                source = (images_dir / row["filename"] if images_dir else records_dir / row["source_image_path"])
                image = rgb(output)
                p = evaluator.probability(image, target)
                src = source_embedding(source)
                edit = evaluator.embedding(image)
                similarity = None if src is None or edit is None else float(src.dot(edit))
                success, margin, utility = quality(p, threshold, present, similarity)
                measured.update(probability=p, attribute_success=success, signed_margin=margin,
                                arcface_cosine_sim=similarity, source_face_detected=src is not None,
                                output_face_detected=edit is not None, face_detection_failure=similarity is None,
                                utility=utility)
            measurements.append(measured)
            by_condition[condition] = measured["utility"]
        summary = {k: row[k] for k in (*REQUEST_FIELDS, "lambda", "tau", "seed")}
        summary.update(manifest_id=row.get("manifest_id"), evaluator_id=evaluator.id,
                       checkpoint_sha256=evaluator.assets["head_sha256"], objective=OBJECTIVE,
                       condition_utilities=by_condition, utility=sum(by_condition.values()) / 2)
        utilities.append(summary)
    return measurements, utilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, help="Candidate JSONL (latest or attempt history)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Original celeba_attr_classifier.pt")
    parser.add_argument("--clip-dir", type=Path, required=True, help="Local HF CLIP ViT-B/32 snapshot")
    parser.add_argument("--buffalo-dir", type=Path, required=True, help="Local buffalo_l ONNX directory")
    parser.add_argument("--images-dir", type=Path, help="Override the source image mount by filename")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    try:
        evaluator = FrozenEvaluator(args.checkpoint, args.clip_dir, args.buffalo_dir, args.device)
        groups = candidate_groups(read_rows(args.records))
        measurements, utilities = score(groups, evaluator, args.records.resolve().parent, args.images_dir)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        parser.exit(2, f"Offline scoring stopped: {exc}\n")
    write_json(args.output_dir / "measurements.jsonl", measurements, lines=True)
    write_json(args.output_dir / "evaluator.json", dict(evaluator_id=evaluator.id, assets=evaluator.assets,
                                                       thresholds=evaluator.thresholds, objective=OBJECTIVE))
    write_json(args.output_dir / "utilities.jsonl", utilities, lines=True)
    print(f"Scored {len(measurements)} outputs and {len(utilities)} paired actions in {args.output_dir}")


if __name__ == "__main__":
    main()
