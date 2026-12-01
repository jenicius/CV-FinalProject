"""Select paired transport actions on the full, balanced validation manifest."""
import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

from transport_common import (
    CONDITIONS, OBJECTIVE, PROMPTS, REQUEST_FIELDS, SEED, VALIDATION, direction_name, file_digest,
    grid_pairs, identifier, manifest_rows, read_rows, write_json,
)


def rank(group):
    scores = [{"lambda": lam, "tau": tau, "n": len(values), "mean_utility": math.fsum(values) / len(values)}
              for (lam, tau), values in sorted(group.items())]
    winner = min(scores, key=lambda r: (-r["mean_utility"], r["lambda"], r["tau"]))
    return scores, {k: winner[k] for k in ("lambda", "tau")}


def select(manifest, utilities):
    manifest_id = identifier(manifest)
    requests = {r["sample_id"]: r for r in manifest}
    counts = Counter(direction_name(r) for r in manifest)
    if (len(requests) != 80 or len({r["filename"] for r in manifest}) != 80
            or counts != {"/".join(key): 10 for key in PROMPTS}
            or any(r["split"] != "validation" for r in manifest)):
        raise ValueError("Selection requires the 80 distinct validation requests, ten per direction")
    pairs = grid_pairs()
    expected = {(sid, pair) for sid in requests for pair in pairs}
    overall, groups = defaultdict(list), defaultdict(lambda: defaultdict(list))
    evaluators = set()
    for row in utilities:
        sid, pair = row["sample_id"], (row["lambda"], row["tau"])
        key = sid, pair
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate sample/action: {key}")
        expected.remove(key)
        if (row["manifest_id"] != manifest_id or row["seed"] != SEED or row["objective"] != OBJECTIVE
                or any(row[k] != requests[sid][k] for k in REQUEST_FIELDS)):
            raise ValueError(f"Validation provenance or protocol mismatch for {key}")
        cond = row["condition_utilities"]
        value = row["utility"]
        if (cond.keys() != CONDITIONS.keys() or not all(-2 <= u <= 1.75 for u in cond.values())
                or value != sum(cond.values()) / 2):
            raise ValueError(f"Invalid paired utility for {key}")
        if not row["evaluator_id"] or not row["checkpoint_sha256"]:
            raise ValueError("Missing evaluator identifiers")
        evaluators.add((row["evaluator_id"], row["checkpoint_sha256"]))
        overall[pair].append(value)
        groups[direction_name(row)][pair].append(value)
    if expected:
        raise ValueError(f"Missing {len(expected)} validation sample/action rows. Complete the grid before selection.")
    if len(evaluators) != 1:
        raise ValueError("Mixed evaluator checkpoints or assets")
    evaluator_id, checkpoint_id = evaluators.pop()
    global_scores, global_pair = rank(overall)
    direction_scores, chosen = {}, {}
    for name, group in sorted(groups.items()):
        direction_scores[name], chosen[name] = rank(group)
    return {"schema_version": 1, "objective": OBJECTIVE, "manifest_id": manifest_id,
            "evaluator_id": evaluator_id, "checkpoint_sha256": checkpoint_id, "seed": SEED,
            "global": global_pair, "direction_specific": chosen,
            "scores": {"global": global_scores, "direction_specific": direction_scores},
            "limitation": "Each direction has only 10 validation requests. Its selected pair is a noisy estimate."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=VALIDATION)
    parser.add_argument("--utilities", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = manifest_rows(args.manifest)
    if identifier(manifest) != identifier(manifest_rows(VALIDATION)):
        parser.error("Use the checked-in validation manifest or an identical copy")
    selected = select(manifest, read_rows(args.utilities))
    selected["utility_table"] = {"path": str(args.utilities.resolve()), "sha256": file_digest(args.utilities)}
    write_json(args.output, selected)
    print(f"Saved {args.output}. {selected['limitation']}")


if __name__ == "__main__":
    main()
