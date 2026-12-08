"""Recompute the ChordEdit paper's aggregate results from the recorded runs."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

from transport_common import ACTIONS, CONDITIONS, REPO_ROOT, file_digest, manifest_rows, read_json, read_rows, write_json

PAPER = REPO_ROOT / "reports/paper"
METHODS = ("original", "global", "direction_specific", "adaptive")
AUDIT_METHODS = ("original", "direction_specific", "adaptive")
SCORES = {
    "original": "evaluation/baseline_rescored/measurements.jsonl",
    "direction_specific": "tuning/test_scores/direction_specific/measurements.jsonl",
    "adaptive": "controller/adaptive_test_scores/measurements.jsonl",
}
OFF, ON = CONDITIONS
MANIFEST = REPO_ROOT / "manifests/test.jsonl"


def load_scores():
    requests = {row["sample_id"]: row for row in manifest_rows(MANIFEST)}
    expected = {(sid, condition) for sid in requests for condition in CONDITIONS}
    scores = {}
    for method, path in SCORES.items():
        records = list(read_rows(REPO_ROOT / "reports" / path))
        indexed = {(row["sample_id"], row["refinement_condition"]): row for row in records}
        if len(records) != len(expected) or indexed.keys() != expected:
            raise ValueError(f"Incomplete test matrix in {path}")
        for (sid, condition), row in indexed.items():
            request = requests[sid]
            fields = ("filename", "source_prompt", "target_prompt", "attribute", "direction")
            if (any(row[key] != request[key] for key in fields)
                    or row["seed"] != 42 or row["cleanup"] != CONDITIONS[condition]):
                raise ValueError(f"Mismatched request or condition in {path}: {sid}")
        scores[method] = indexed
    return requests, scores


def score_totals(rows):
    faces = [r["arcface_cosine_sim"] for r in rows if r["arcface_cosine_sim"] is not None]
    return {
        "n": len(rows), "success": sum(r["attribute_success"] for r in rows),
        "arcface": mean(faces) if faces else None, "valid": len(faces),
    }


def automatic_results(requests, scores):
    # The recovery verifier independently checked all original/global output bytes.
    recovery = read_json(REPO_ROOT / "docs/chordedit_recovery_checksums.json")
    global_scores = REPO_ROOT / "kaggle_output/test_scores/global/measurements.jsonl"
    if global_scores.exists():
        measured = {(r["sample_id"], r["refinement_condition"]): r for r in read_rows(global_scores)}
        fields = ("attribute_success", "arcface_cosine_sim")
        for key, row in scores["original"].items():
            if any(measured[key][field] != row[field] for field in fields):
                raise ValueError(f"Global/original scores differ at {key}")
    result = {}
    for name in METHODS:
        method = "original" if name == "global" else name
        result[name] = {}
        for condition in CONDITIONS:
            rows = [scores[method][sid, condition] for sid in requests]
            result[name][condition] = score_totals(rows)
    counts = Counter()
    for sid in requests:
        action = tuple(scores["adaptive"][sid, OFF][key] for key in ("lambda", "tau"))
        if (action not in ACTIONS
                or action != tuple(scores["adaptive"][sid, ON][key] for key in ("lambda", "tau"))):
            raise ValueError(f"Invalid or inconsistent ATC action for {sid}")
        counts[action] += 1
    paired = {}
    for condition in CONDITIONS:
        pairs = [(scores["direction_specific"][sid, condition], scores["adaptive"][sid, condition])
                 for sid in requests]
        changes = [int(a["attribute_success"]) - int(d["attribute_success"]) for d, a in pairs]
        deltas = [a["arcface_cosine_sim"] - d["arcface_cosine_sim"] for d, a in pairs
                  if a["arcface_cosine_sim"] is not None and d["arcface_cosine_sim"] is not None]
        paired[condition] = {"gained": changes.count(1), "lost": changes.count(-1),
                             "arcface_change": mean(deltas), "n": len(deltas)}
    return {
        "methods": result,
        "actions": [{"lambda": a[0], "tau": a[1], "count": counts[a]} for a in ACTIONS],
        "paired_atc_vs_direction": paired,
        "recovery_statistics": recovery["verification_counts"],
    }


def kappa(pairs):
    first = Counter(a for a, _ in pairs)
    second = Counter(b for _, b in pairs)
    n = len(pairs)
    agreement = sum(a == b for a, b in pairs) / n
    expected = sum(first[value] * second[value] for value in first) / n**2
    return {"agreement": round(agreement, 6), "kappa": round((agreement - expected) / (1 - expected), 6)}


def human_results(path, scores):
    rows = list(read_json(path).values())
    fields = ("attribute_correctness", "apparent_identity", "artifacts")
    keys = {(r["sample_id"], r["method"], r["refinement_condition"]) for r in rows}
    subjects = {r["sample_id"] for r in rows}
    expected = {(sid, method, condition) for sid in subjects
                for method in AUDIT_METHODS for condition in CONDITIONS}
    if len(rows) != 144 or keys != expected or len(subjects) != 24:
        raise ValueError("Expected 24 requests with six adjudicated outputs each")
    groups = {}
    for method in AUDIT_METHODS:
        groups[method] = {}
        for condition in CONDITIONS:
            final = [r["final"] for r in rows if r["method"] == method
                     and r["refinement_condition"] == condition]
            groups[method][condition] = {
                "n": len(final),
                "correct": sum(r["attribute_correctness"] == "yes" for r in final),
                "retained": sum(r["apparent_identity"] == "retained" for r in final),
                "uncertain": sum(r["apparent_identity"] == "uncertain" for r in final),
                "severe": sum(r["artifacts"] == "severe" for r in final),
                "joint": sum(r["attribute_correctness"] == "yes" and r["apparent_identity"] == "retained"
                             and r["artifacts"] != "severe" for r in final),
            }
    disagreements = [sum(r["rater_1"][f] != r["rater_2"][f] for f in fields) for r in rows]
    human_automatic = [(r["final"]["attribute_correctness"] == "yes",
                        scores[r["method"]][r["sample_id"], r["refinement_condition"]]["attribute_success"])
                       for r in rows]
    return {
        "methods": groups, "items": len(rows), "initial_ratings": 2 * len(rows),
        "disputed_items": sum(n > 0 for n in disagreements), "disputed_fields": sum(disagreements),
        "inter_rater": {f: kappa([(r["rater_1"][f], r["rater_2"][f]) for r in rows]) for f in fields},
        "human_automatic": {**kappa(human_automatic),
                            "agree": sum(h == a for h, a in human_automatic),
                            "both_correct": human_automatic.count((True, True)),
                            "both_incorrect": human_automatic.count((False, False)),
                            "human_only": human_automatic.count((True, False)),
                            "automatic_only": human_automatic.count((False, True))},
    }


def efficiency_results(requests):
    result = {}
    protocol = {}
    manifest_hashes = {file_digest(MANIFEST), sha256(MANIFEST.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    for method in AUDIT_METHODS:
        data = read_json(REPO_ROOT / "reports/efficiency" / f"efficiency_{method}.json")
        meta = data["metadata"]
        fields = ("hardware", "dtype", "device", "python", "torch", "warmups", "repeats",
                  "seed", "manifest_sha256", "tuned_sha256", "git_ref")
        this_protocol = {field: meta[field] for field in fields}
        if protocol and this_protocol != protocol:
            raise ValueError(f"Benchmark protocol differs for {method}")
        protocol = this_protocol
        if meta["manifest_sha256"] not in manifest_hashes or meta["request_count"] != len(requests):
            raise ValueError(f"Benchmark manifest differs for {method}")
        records = {(r["sample_id"], r["repeat"], r["refinement_condition"]): r
                   for r in data["records"]}
        keys = [(sid, rep) for sid in requests for rep in range(meta["repeats"])]
        if len(data["records"]) != len(records) or set(records) != {
                (*key, condition) for key in keys for condition in CONDITIONS}:
            raise ValueError(f"Incomplete benchmark matrix for {method}")
        pipeline = {condition: mean(records[*key, condition]["inference_sec"] for key in keys)
                    for condition in CONDITIONS}
        stats = {"n_per_condition": len(keys), "pipeline_s": pipeline,
                 "peak_gib": max(r["request_peak_allocated_bytes"] for r in records.values()) / 1024**3}
        if method == "adaptive":
            for field in ("feature_sec", "mlp_sec"):
                if any(records[*key, OFF][field] != records[*key, ON][field] for key in keys):
                    raise ValueError(f"Shared controller timing differs across conditions: {field}")
            stats.update({field: mean(records[*key, OFF][field] for key in keys)
                          for field in ("feature_sec", "mlp_sec")})
        stats["both_outputs_s"] = sum(pipeline.values()) + stats.get("feature_sec", 0) + stats.get("mlp_sec", 0)
        result[method] = stats
    return {"protocol": protocol, "methods": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, help="Private reconciled audit JSON")
    parser.add_argument("--output", type=Path, required=True, help="Destination for aggregate JSON only")
    args = parser.parse_args()
    requests, scores = load_scores()
    results = {"automatic": automatic_results(requests, scores),
               "efficiency": efficiency_results(requests)}
    if args.ratings:
        results["human"] = human_results(args.ratings, scores)
    write_json(args.output, results)


if __name__ == "__main__":
    main()
