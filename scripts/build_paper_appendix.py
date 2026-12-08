"""Regenerate ChordEdit appendix tables and descriptive paired bootstrap summaries."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import fmean, quantiles
from zipfile import ZipFile

from paper_results import AUDIT_METHODS, OFF, ON, PAPER, load_scores, score_totals
from transport_common import ACTIONS, CONDITIONS, REPO_ROOT, SEED, candidate_key, direction_name, file_digest, read_json, read_rows, write_json

REPLICATES = 20_000
BOOTSTRAP_SEED = 20261208
DIRECTION_LABELS = {
    "Hair_Color/black_to_blond": r"Black $\to$ blond",
    "Hair_Color/brown_to_blond": r"Brown $\to$ blond",
    "Smiling/add": "Add smile",
    "Smiling/remove": "Remove smile",
    "Eyeglasses/add": "Add eyeglasses",
    "Eyeglasses/remove": "Remove eyeglasses",
    "Mustache/add": "Add mustache",
    "Mustache/remove": "Remove mustache",
}
METHOD_LABELS = ("Original", "Direction-specific", "ATC")
GRID_RUNS = {
    "training": ("controller_train_candidates.zip", "outputs/transport/controller_candidates/train/results.jsonl",
                 "controller_scores_and_ckpt.zip", "train_scores/measurements.jsonl", 400),
    "validation": ("tuning_validation.zip", "validation/results.jsonl",
                   None, "validation_scores/measurements.jsonl", 80),
}


def bootstrap(strata):
    """Mean paired difference, percentile endpoints and valid request count."""
    rng = Random(BOOTSTRAP_SEED)
    values = [value for group in strata for value in group]
    n = len(values)
    draws = [sum(sum(rng.choices(group, k=len(group))) for group in strata if group) / n
             for _ in range(REPLICATES)]
    cuts = quantiles(draws, n=40, method="inclusive")
    return {"mean": fmean(values), "low": cuts[0], "high": cuts[-1], "n": n}


def paired(groups, scores, before, after):
    success_strata, face_strata = [], []
    changes = Counter()
    for sids in groups.values():
        success, cosine = [], []
        for sid in sids:
            a = scores[before[0]][sid, before[1]]
            b = scores[after[0]][sid, after[1]]
            success.append(int(b["attribute_success"]) - int(a["attribute_success"]))
            if a["arcface_cosine_sim"] is not None and b["arcface_cosine_sim"] is not None:
                cosine.append(b["arcface_cosine_sim"] - a["arcface_cosine_sim"])
        success_strata.append(success)
        face_strata.append(cosine)
        changes.update(success)
    return {
        "success_pp": bootstrap([[100 * v for v in group] for group in success_strata]),
        "arcface": bootstrap(face_strata),
        "gains": changes[1], "losses": changes[-1], "ties": changes[0],
    }


def direction_rows(groups, scores, condition):
    for direction, sids in groups.items():
        by_method = [[scores[m][sid, condition] for sid in sids] for m in AUDIT_METHODS]
        changes = Counter(int(b["attribute_success"]) - int(a["attribute_success"])
                          for a, b in zip(by_method[1], by_method[2]))
        cells = []
        for rows in by_method:
            totals = score_totals(rows)
            mean_cosine = f'{totals["arcface"]:.3f}' if totals["arcface"] is not None else "--"
            cells.append(f'{totals["success"]}/{mean_cosine} ({totals["valid"]})')
        yield [DIRECTION_LABELS[direction], *cells, f"{changes[1]} / {changes[-1]}"]


def action_rows(groups, scores):
    tuned = read_json(REPO_ROOT / "reports/tuning/tuned.json")["direction_specific"]
    for direction, sids in groups.items():
        choice = tuned[direction]
        fixed = ACTIONS.index((choice["lambda"], choice["tau"])) + 1
        counts = Counter()
        for sid in sids:
            a, b = (tuple(scores["adaptive"][sid, c][key] for key in ("lambda", "tau"))
                    for c in CONDITIONS)
            if a != b or a not in ACTIONS:
                raise ValueError(f"Invalid shared ATC action for {sid}")
            counts[a] += 1
        yield [DIRECTION_LABELS[direction], str(fixed), *[str(counts[a]) for a in ACTIONS]]


def workload(kaggle):
    """Verify both recovered grid sizes and sum only measured generation calls."""
    recovery = read_json(REPO_ROOT / "docs/chordedit_recovery_checksums.json")["archives"]
    result = {}
    for name, (archive, member, scored_archive, scored_path, count) in GRID_RUNS.items():
        path = kaggle / archive
        if file_digest(path) != recovery[archive]["sha256"]:
            raise ValueError(f"Unexpected archive digest: {archive}")
        with ZipFile(path) as entries:
            rows = [json.loads(line) for line in entries.read(member).splitlines()]
        if scored_archive:
            path = kaggle / scored_archive
            if file_digest(path) != recovery[scored_archive]["sha256"]:
                raise ValueError(f"Unexpected archive digest: {scored_archive}")
            with ZipFile(path) as entries:
                measured = [json.loads(line) for line in entries.read(scored_path).splitlines()]
        else:
            measured = list(read_rows(kaggle / scored_path))
        keys = {candidate_key(row) for row in rows}
        requests = {row["sample_id"] for row in rows}
        required = {(sid, *action, c, SEED) for sid in requests for action in ACTIONS for c in CONDITIONS}
        if (len(requests) != count or len(rows) != len(keys) or keys != required
                or len(measured) != len(keys) or {candidate_key(row) for row in measured} != keys
                or any(row["status"] != "success" or not isfinite(row["runtime_sec"])
                       or row["runtime_sec"] <= 0 for row in rows)):
            raise ValueError(f"Incomplete {name} candidate or measurement matrix")
        result[name] = {
            "requests": count, "generated": len(rows), "scored": len(measured),
            "paired_actions": count * len(ACTIONS), "pipeline_seconds": sum(r["runtime_sec"] for r in rows),
            "face_detection_failures": sum(r["face_detection_failure"] for r in measured),
        }
    return result


def tex_macro(name, rows):
    content = "\n".join(" & ".join(row) + r" \\" for row in rows)
    return f"\\newcommand{{\\{name}}}{{%\n{content}\n}}\n"


def interval(metric, digits):
    return (f'${metric["mean"]:+.{digits}f}$ '
            f'[${metric["low"]:+.{digits}f},\\,{metric["high"]:+.{digits}f}$]')


def paired_table(entries):
    for name, comparison in entries.items():
        delta = comparison["success_pp"]
        identity = comparison["arcface"]
        yield [name, str(delta["n"]), f'{comparison["gains"]} / {comparison["losses"]}',
               interval(delta, 2), str(identity["n"]), interval(identity, 4)]


def audit_tables(audit):
    labels = {
        "attribute_correctness": "Attribute correctness",
        "apparent_identity": "Apparent identity",
        "artifacts": "Artifact severity",
    }
    agreements = ([labels[key], f'{value["agreement"]:.1%}'.replace("%", r"\%"), f'{value["kappa"]:.3f}']
                  for key, value in audit["inter_rater"].items())
    matrix = audit["human_automatic"]
    confusion = [["Correct", str(matrix["both_correct"]), str(matrix["human_only"])],
                 ["Incorrect", str(matrix["automatic_only"]), str(matrix["both_incorrect"])]]
    uncertain = [[label, *[str(audit["methods"][method][c]["uncertain"]) for c in CONDITIONS]]
                 for label, method in zip(METHOD_LABELS, AUDIT_METHODS)]
    return (tex_macro("AuditAgreementRows", agreements) + tex_macro("AuditConfusionRows", confusion)
            + tex_macro("AuditUncertainRows", uncertain))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle", type=Path, help="Verify offline workload against recovered archives")
    parser.add_argument("--json", type=Path, help="Optional output for paired bootstrap aggregates")
    parser.add_argument("--tables", type=Path, default=PAPER / "appendices/generated_tables.tex")
    args = parser.parse_args()
    requests, scores = load_scores()
    grouped = {direction: [sid for sid, r in requests.items() if direction_name(r) == direction]
               for direction in DIRECTION_LABELS}
    if any(len(ids) != 15 for ids in grouped.values()) or sum(map(len, grouped.values())) != len(requests):
        raise ValueError("Expected the balanced eight-direction test design")
    between = {label: paired(grouped, scores, ("direction_specific", c), ("adaptive", c))
               for label, c in (("ATC vs. Dir., off", OFF), ("ATC vs. Dir., on", ON))}
    refinement = {label: paired(grouped, scores, (m, OFF), (m, ON))
                  for label, m in zip(METHOD_LABELS, AUDIT_METHODS)}
    offline = read_json(PAPER / "offline_workload.json")
    if args.kaggle and workload(args.kaggle) != offline:
        raise ValueError("Offline workload does not match the verified aggregate")
    work_rows = ([label, str(offline[key]["requests"]), str(offline[key]["generated"]),
                  str(offline[key]["scored"]), str(offline[key]["paired_actions"]),
                  f'{offline[key]["pipeline_seconds"] / 3600:.2f}']
                 for label, key in (("Training", "training"), ("Shared validation", "validation")))
    tex = "% Generated by scripts/build_paper_appendix.py.\n"
    tex += tex_macro("DirectionOffRows", direction_rows(grouped, scores, OFF))
    tex += tex_macro("DirectionOnRows", direction_rows(grouped, scores, ON))
    tex += tex_macro("PolicyPairedRows", paired_table(between))
    tex += tex_macro("RefinementPairedRows", paired_table(refinement))
    tex += tex_macro("ActionRows", action_rows(grouped, scores))
    tex += audit_tables(read_json(PAPER / "human_audit_aggregates.json"))
    tex += tex_macro("OfflineWorkRows", work_rows)
    args.tables.parent.mkdir(parents=True, exist_ok=True)
    args.tables.write_text(tex, encoding="ascii", newline="\n")
    if args.json:
        write_json(args.json, {"seed": BOOTSTRAP_SEED, "replicates": REPLICATES,
                               "atc_minus_direction": between, "refinement_on_minus_off": refinement})


if __name__ == "__main__":
    main()
