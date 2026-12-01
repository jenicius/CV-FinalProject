"""Select paired transport actions on the full, balanced validation manifest."""
import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

from transport_common import (
    ACTIONS, DIRECTIONS, SEED, VALIDATION, direction_name, file_digest,
    identifier, manifest_rows, read_rows, utility_matrix, write_json,
)


def rank(group):
    scores = [{"lambda": lam, "tau": tau, "n": len(values), "mean_utility": math.fsum(values) / len(values)}
              for (lam, tau), values in sorted(group.items())]
    winner = min(scores, key=lambda r: (-r["mean_utility"], r["lambda"], r["tau"]))
    return scores, {k: winner[k] for k in ("lambda", "tau")}


def select(manifest, utilities):
    manifest_id = identifier(manifest)
    counts = Counter(direction_name(r) for r in manifest)
    if (len({r["sample_id"] for r in manifest}) != 80 or len({r["filename"] for r in manifest}) != 80
            or counts != {"/".join(key): 10 for key in DIRECTIONS}
            or any(r["split"] != "validation" for r in manifest)):
        raise ValueError("Selection requires the 80 distinct validation requests, ten per direction")
    matrix, evaluator = utility_matrix(manifest, utilities)
    overall, groups = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for request, values in zip(manifest, matrix):
        for pair, value in zip(ACTIONS, values):
            overall[pair].append(value)
            groups[direction_name(request)][pair].append(value)
    global_scores, global_pair = rank(overall)
    direction_scores, chosen = {}, {}
    for name, group in sorted(groups.items()):
        direction_scores[name], chosen[name] = rank(group)
    return {"schema_version": 1, **evaluator, "manifest_id": manifest_id, "seed": SEED,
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
