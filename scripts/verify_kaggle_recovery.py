"""Cross-check recovered ChordEdit archives, records and automatic scores."""
from __future__ import annotations

import argparse
import io
import json
import math
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from PIL import Image

from prepare_blinded_audit import DEFAULT_OUTPUT, TEST, TEST_ARCHIVES, source_reader
from prepare_celeba_manifests import parse_partition_file
from select_tuned_transport import select
from transport_common import (
    ACTIONS, CONDITIONS, IMAGE_SIZE, REQUEST_FIELDS, SEED, VALIDATION, edit_config,
    direction_name, file_digest, identifier, manifest_rows, paired_utility, quality,
    read_json, read_rows, target_for, write_json,
)
from transport_evaluator import evaluator_assets, EVALUATOR_PROTOCOL


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(archive, member):
    return [json.loads(line) for line in archive.read(member).splitlines() if line.strip()]


def index(rows, key, label):
    result = {key(row): row for row in rows}
    require(len(result) == len(rows), f"Duplicate {label} records")
    return result


def action(row):
    return row["lambda"], row["tau"]


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def summaries(rows, group_by_direction=False):
    groups = {}
    for row in rows:
        key = row["refinement_condition"]
        if group_by_direction:
            key = f"{key}/{direction_name(row)}"
        groups.setdefault(key, []).append(row)
    summary = {}
    for key, group in groups.items():
        values = [r["arcface_cosine_sim"] for r in group if r["arcface_cosine_sim"] is not None]
        summary[key] = {
            "outputs": len(group),
            "attribute_successes": sum(r["attribute_success"] is True for r in group),
            "arcface_valid": len(values),
            "arcface_mean": mean(values) if values else None,
            "face_detection_failures": sum(r["face_detection_failure"] for r in group),
            "runtime_mean_sec": mean(r["runtime_sec"] for r in group),
            "utility_mean": mean(r["utility"] for r in group),
        }
    return summary


def paired_comparison(candidate, reference):
    baseline = {(r["sample_id"], r["refinement_condition"]): r for r in reference}
    comparison = {}
    for condition in CONDITIONS:
        pairs = [(r, baseline[(r["sample_id"], condition)]) for r in candidate
                 if r["refinement_condition"] == condition]
        cosines = [a["arcface_cosine_sim"] - b["arcface_cosine_sim"] for a, b in pairs
                   if a["arcface_cosine_sim"] is not None and b["arcface_cosine_sim"] is not None]
        comparison[condition] = {
            "requests": len(pairs),
            "attribute_gained": sum(a["attribute_success"] and not b["attribute_success"] for a, b in pairs),
            "attribute_lost": sum(b["attribute_success"] and not a["attribute_success"] for a, b in pairs),
            "common_arcface_pairs": len(cosines),
            "mean_arcface_delta": mean(cosines) if cosines else None,
        }
    return comparison


def verify_run(label, archive, prefix, manifest, actions_for, measurements=None, utilities=None,
               evaluator=None, controller_hash=None, decode_images=False, journal=True):
    requests = index(manifest, lambda row: row["sample_id"], label)
    manifest_id = identifier(manifest)
    expected = {
        (sid, lam, tau, condition)
        for sid, request in requests.items()
        for lam, tau in actions_for(request)
        for condition in CONDITIONS
    }
    results = records(archive, f"{prefix}/results.jsonl")
    if journal:
        attempts = records(archive, f"{prefix}/attempts.jsonl")
        require({r["sample_id"] for r in attempts} == requests.keys(), f"{label}: journal coverage")
        run = json.loads(archive.read(f"{prefix}/run.json"))
        require(run["manifest_id"] == manifest_id and run["seed"] == SEED
                and run["image_size"] == IMAGE_SIZE, f"{label}: run metadata")
    else:
        attempts = []
    for row in results:
        row.setdefault("lambda", row["edit_config"]["step_scale"])
        row.setdefault("tau", round(row["edit_config"]["t_start"] - 0.15, 10))

    def key(row):
        return row["sample_id"], *action(row), row["refinement_condition"]

    result_index = index(results, key, label)
    require(result_index.keys() == expected, f"{label}: incorrect keys in final results")
    if journal:
        require({key(r): r for r in attempts} == result_index, f"{label}: journal final states")
        config_id = run.get("configuration_id") or controller_hash or identifier(run["actions"])
        require(all(r["mode"] == run["mode"] and
                    r["configuration_id"] == config_id
                    for r in results), f"{label}: per-result run configuration")
    image_hashes = {}
    names = set()
    for k, row in result_index.items():
        sid, lam, tau, condition = k
        require(all(row[field] == requests[sid][field] for field in REQUEST_FIELDS),
                f"{label}: request metadata mismatch for {sid}")
        cleanup = CONDITIONS[condition]
        relative = row.get("output_relative_path", f"{condition}/{sid}.png")
        expected_relative = f"{condition}/{sid}.png"
        if row.get("mode") == "grid":
            expected_relative = f"lambda-{lam}_tau-{tau}/{expected_relative}"
        require(relative == expected_relative and row["output_image_path"].endswith("/" + relative)
                and row["source_image_path"].rsplit("/", 1)[-1] == row["filename"],
                f"{label}: image path mismatch for {k}")
        require(row["seed"] == SEED and row["image_size"] == IMAGE_SIZE and row["cleanup"] is cleanup
                and row["edit_config"] == edit_config(lam, tau, cleanup)
                and row.get("manifest_id", manifest_id) == manifest_id and row["status"] == "success"
                and math.isfinite(row["runtime_sec"]) and row["runtime_sec"] > 0,
                f"{label}: generation metadata mismatch for {k}")
        if controller_hash:
            predicted = row["predicted_action"]
            require(row["controller_checkpoint_sha256"] == controller_hash
                    and type(predicted) is int and 0 <= predicted < len(ACTIONS)
                    and ACTIONS[predicted] == (lam, tau), f"{label}: controller action for {k}")
        member = f"{prefix}/{relative}"
        names.add(member)
        if decode_images:
            data = archive.read(member)
            with Image.open(io.BytesIO(data)) as image:
                require(image.format == "PNG" and image.size == (IMAGE_SIZE, IMAGE_SIZE),
                        f"{label}: invalid format or dimensions for {k}")
                image.load()
            image_hashes[(sid, condition)] = sha256(data).hexdigest()
    require(names == {n for n in archive.namelist() if n.startswith(prefix + "/") and n.endswith(".png")},
            f"{label}: missing or unexpected PNG members")
    summary = {
        "requests": len(manifest), "results": len(results), "images": len(names),
        "attempts": len(attempts) if journal else None, "manifest_id": manifest_id,
        "generation_environment": results[0]["environment"],
    }
    if measurements is None:
        return summary, image_hashes

    scores = index(measurements, key, f"{label} measurements")
    require(scores.keys() == expected, f"{label}: measurement coverage")
    for k, row in scores.items():
        require(all(row.get(f) == v for f, v in result_index[k].items()), f"{label}: score/run mismatch at {k}")
        require(row["evaluator_id"] == evaluator["evaluator_id"]
                and row["checkpoint_sha256"] == evaluator["assets"]["head_sha256"]
                and row["objective"] == evaluator["objective"], f"{label}: scorer provenance at {k}")
        attr, present = target_for(row)
        sim = row["arcface_cosine_sim"]
        require(row["target_attribute"] == attr and row["target_state"] == (1 if present else -1)
                and row["threshold"] == evaluator["thresholds"][attr] and not row["generation_failure"]
                and row["face_detection_failure"] == (sim is None)
                and (sim is None or -1 <= sim <= 1), f"{label}: score definition at {k}")
        success, margin, utility = quality(row["probability"], row["threshold"], present, sim)
        require(row["attribute_success"] is success and close(row["signed_margin"], margin)
                and close(row["utility"], utility), f"{label}: score calculation at {k}")
    if utilities is not None:
        pairs = index(utilities, lambda r: (r["sample_id"], *action(r)), f"{label} utilities")
        require(pairs.keys() == {k[:3] for k in expected}, f"{label}: paired utility coverage")
        for k, row in pairs.items():
            conditions = {condition: scores[(*k, condition)]["utility"] for condition in CONDITIONS}
            require(all(row[f] == scores[(*k, "no_refinement")][f] for f in (
                *REQUEST_FIELDS, "seed", "manifest_id", "evaluator_id", "checkpoint_sha256", "objective",
            )) and set(row["condition_utilities"]) == conditions.keys()
                and all(close(conditions[c], row["condition_utilities"][c]) for c in CONDITIONS)
                and close(row["utility"], paired_utility(conditions)), f"{label}: paired utility at {k}")
    summary.update(measurements=len(scores), paired_utilities=len(utilities) if utilities is not None else None,
                   by_condition=summaries(measurements), by_direction_and_condition=summaries(measurements, True))
    if controller_hash:
        off = {r["sample_id"]: r for r in results if r["refinement_condition"] == "no_refinement"}
        on = {r["sample_id"]: r for r in results if r["refinement_condition"] == "refinement"}
        require(all(action(off[sid]) == action(on[sid])
                    and off[sid]["controller_overhead_sec"] == on[sid]["controller_overhead_sec"]
                    for sid in off), "Controller actions or overhead differ within a request")
        summary["controller_overhead_mean_sec"] = mean(r["controller_overhead_sec"] for r in off.values())
        summary["controller_overhead_first_sec"] = results[0]["controller_overhead_sec"]
        summary["selected_actions"] = dict(Counter(f"{r['lambda']}/{r['tau']}" for r in off.values()))
    return summary, image_hashes


def run(args):
    root = args.kaggle
    repo = TEST.parent.parent
    test = manifest_rows(TEST)
    val = manifest_rows(VALIDATION)
    train = list(read_rows(root / "controller_train.jsonl"))
    partitions = parse_partition_file(args.partition)
    for manifest, count, partition in ((test, 120, 2), (val, 80, 1), (train, 400, 0)):
        require(len(manifest) == count and len({r["filename"] for r in manifest}) == count
                and all(partitions[r["filename"]] == partition for r in manifest), "CelebA split coverage")
        require(Counter(map(direction_name, manifest)) == {
            direction_name(r): count // 8 for r in test
        }, "CelebA split direction balance")
    frozen = read_json(args.output / "private/selection.json")
    require(frozen["manifest_id"] == identifier(test), "Freeze the audit selection before decoding the images")
    assets_root = root / "evaluator_assets"
    evaluator = read_json(assets_root / "evaluator.json")
    head = assets_root / "celeba_attr_classifier.pt"
    detector, recognition, weights = evaluator_assets(
        head, assets_root / "clip-vit-base-patch32", assets_root / "buffalo_l")
    clip_files = [*weights, *(assets_root / "clip-vit-base-patch32" / name
                              for name in ("config.json", "preprocessor_config.json"))]
    require(evaluator["assets"] == {
        "head_sha256": file_digest(head), "clip_id": "openai/clip-vit-base-patch32",
        "protocol": EVALUATOR_PROTOCOL,
        "clip_files": {p.name: file_digest(p) for p in clip_files},
        "buffalo_l": {p.name: file_digest(p) for p in (detector, recognition)},
    }, "Recovered evaluator asset hashes differ from the frozen specification")
    require(identifier(evaluator["assets"]) == evaluator["evaluator_id"], "Evaluator identifier mismatch")
    provenance = read_json(assets_root / "training_provenance.json")
    require(provenance["checkpoint_sha256"] == evaluator["assets"]["head_sha256"]
            and provenance["thresholds"] == evaluator["thresholds"]
            and len(set(provenance["training_filenames"])) == provenance["train_count"]
            and all(partitions[name] == 0 for name in provenance["training_filenames"]),
            "Attribute head training provenance")

    inventory = {"test_manifest_id": identifier(test), "archives": {}, "runs": {}, "files": {}}
    with ExitStack() as stack:
        zips = {}
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            relative = path.relative_to(root).as_posix()
            if path.suffix != ".zip":
                inventory["files"][relative] = path.stat().st_size
                continue
            print(f"Checking CRC for {relative}", flush=True)
            archive = zips[relative] = stack.enter_context(ZipFile(path))
            names = [i.filename for i in archive.infolist() if not i.is_dir()]
            require(len(names) == len(set(names)), f"Duplicate ZIP members in {relative}")
            require(archive.testzip() is None, f"CRC failure in {relative}")
            inventory["archives"][relative] = {
                "bytes": path.stat().st_size, "sha256": file_digest(path),
                "members": len(names), "pngs": sum(n.endswith(".png") for n in names),
                "other_members": [n for n in names if not n.endswith(".png")],
            }
        baseline, tuning, adaptive = (zips[TEST_ARCHIVES[k][0]] for k in ("original", "global", "adaptive"))
        validation = zips["tuning_validation.zip"]
        training = zips["controller_train_candidates.zip"]
        controller = zips["controller_scores_and_ckpt.zip"]
        for archive, member, manifest in (
            (baseline, "outputs/manifests/test.jsonl", test), (tuning, "manifests/test.jsonl", test),
            (baseline, "outputs/manifests/validation.jsonl", val), (validation, "manifests/validation.jsonl", val),
            (training, "outputs/manifests/controller_train.jsonl", train),
        ):
            require(records(archive, member) == manifest, f"Manifest differs in {archive.filename}: {member}")
        tuned = json.loads(tuning.read("tuned.json"))
        require(tuned == read_json(repo / "reports/tuning/tuned.json")
                == read_json(root / "validation_scores/tuned.json"), "Selected tuning differs from committed JSON")
        require(tuned["manifest_id"] == identifier(val) and tuned["evaluator_id"] == evaluator["evaluator_id"],
                "Tuning selection provenance")
        validation_utilities = root / "validation_scores/utilities.jsonl"
        validation_pairs = list(read_rows(validation_utilities))
        require(tuned["utility_table"]["sha256"] == file_digest(validation_utilities),
                "Validation utility file digest differs from the tuning record")
        require(select(val, validation_pairs) == {k: v for k, v in tuned.items() if k != "utility_table"},
                "Validation utilities do not reproduce the committed tuning selection")
        checkpoint = controller.read("controller.pt")
        require(checkpoint == (root / "controller.pt").read_bytes()
                == (repo / "reports/controller/controller.pt").read_bytes(), "Controller checkpoint differs")
        controller_hash = file_digest(root / "controller.pt")
        require(controller.read("adaptive_test_results.jsonl") == adaptive.read(
            f"{TEST_ARCHIVES['adaptive'][1]}/results.jsonl"), "Adaptive generation snapshots differ")
        require(records(controller, "adaptive_test_scores/utilities.jsonl") == list(read_rows(
            repo / "reports/controller/adaptive_test_scores/utilities.jsonl")), "Committed adaptive utilities differ")
        require(records(training, "outputs/transport/controller_candidates/train/results.jsonl") ==
                list(read_rows(root / "controller_train_results.jsonl")), "Controller training snapshots differ")
        for path in ("test_scores/global", "test_scores/direction_specific", "validation_scores"):
            require(read_json(root / path / "evaluator.json") == evaluator, f"Evaluator differs for {path}")
        for path in ("adaptive_test_scores", "train_scores"):
            require(json.loads(controller.read(path + "/evaluator.json")) == evaluator, f"Evaluator differs for {path}")
        require(read_json(repo / "reports/controller/adaptive_test_scores/evaluator.json") == evaluator,
                "Committed evaluator differs")
        baseline_summary = read_json(root / "baseline_rescored/summary.json")
        require(baseline_summary["input_zip_sha256"] == inventory["archives"]["baseline_outputs.zip"]["sha256"]
                and baseline_summary["evaluator_id"] == evaluator["evaluator_id"], "Baseline rescoring provenance")
        adaptive_actions = {r["sample_id"]: action(r) for r in records(controller, "adaptive_test_scores/utilities.jsonl")}
        test_hashes = {}
        test_measurements = {}
        for label, action_for in (
            ("original", lambda r: [(1.0, 0.75)]),
            ("global", lambda r: [action(tuned["global"])]),
            ("direction_specific", lambda r: [action(tuned["direction_specific"][direction_name(r)])]),
            ("adaptive", lambda r: [adaptive_actions[r["sample_id"]]]),
        ):
            zip_name, prefix = TEST_ARCHIVES[label]
            if label == "adaptive":
                measurements = records(controller, "adaptive_test_scores/measurements.jsonl")
                utilities = records(controller, "adaptive_test_scores/utilities.jsonl")
            elif label == "original":
                measurements = list(read_rows(root / "baseline_rescored/measurements.jsonl"))
                utilities = None
            else:
                measurements = list(read_rows(root / "test_scores" / label / "measurements.jsonl"))
                utilities = list(read_rows(root / "test_scores" / label / "utilities.jsonl"))
            inventory["runs"][label], test_hashes[label] = verify_run(
                label, zips[zip_name], prefix, test, action_for, measurements, utilities, evaluator,
                controller_hash if label == "adaptive" else None, decode_images=True, journal=label != "original")
            test_measurements[label] = measurements
        inventory["paired_automatic_comparisons"] = {
            f"{a}_vs_{b}": paired_comparison(test_measurements[a], test_measurements[b])
            for a, b in (("direction_specific", "original"), ("adaptive", "original"),
                         ("adaptive", "direction_specific"))
        }
        inventory["original_global_matching_pngs"] = sum(
            digest == test_hashes["global"][k] for k, digest in test_hashes["original"].items())
        require(inventory["original_global_matching_pngs"] == len(test) * len(CONDITIONS),
                "Original and global tuned PNGs differ from reported byte-for-byte parity")
        baseline_smoke = "outputs/baseline/validation"
        baseline_used = {r["sample_id"] for r in records(baseline, baseline_smoke + "/results.jsonl")}
        require(len(baseline_used) == 4 and baseline_used <= {r["sample_id"] for r in val},
                "Baseline smoke manifest coverage")
        inventory["runs"]["baseline_smoke"], _ = verify_run(
            "baseline_smoke", baseline, baseline_smoke, [r for r in val if r["sample_id"] in baseline_used],
            lambda r: [(1.0, 0.75)], journal=False)
        smoke = zips["tuning_smoke.zip"]
        smoke_manifest = records(smoke, "manifests/validation.jsonl")
        smoke_used = {r["sample_id"] for r in records(smoke, "validation/results.jsonl")}
        require(smoke_manifest == val and len(smoke_used) == 1 and smoke_used <= {r["sample_id"] for r in val},
                "Tuning smoke manifest coverage")
        # The smoke run records the full validation manifest ID despite its one-request limit.
        require(inventory["archives"]["tuning_smoke.zip"]["pngs"] == 12, "Tuning smoke PNG count")
        for label, archive, prefix, manifest, measurements, utilities in (
            ("validation_grid", validation, "validation", val,
             list(read_rows(root / "validation_scores/measurements.jsonl")),
             validation_pairs),
            ("training_grid", training, "outputs/transport/controller_candidates/train", train,
             records(controller, "train_scores/measurements.jsonl"), records(controller, "train_scores/utilities.jsonl")),
        ):
            inventory["runs"][label], _ = verify_run(
                label, archive, prefix, manifest, lambda r: ACTIONS, measurements, utilities, evaluator)
        inventory["controller_sha256"] = controller_hash
        source = source_reader(args.celeba, stack)
        for row in test:
            with Image.open(source(row["filename"])) as photo:
                require(photo.format == "JPEG", f"Invalid CelebA source for {row['sample_id']}")
                photo.load()
        inventory["decoded_test_sources"] = len(test)
    inventory["evaluator"] = evaluator
    write_json(args.output / "recovery_inventory.json", inventory)
    print(f"Verified recovery inventory: {args.output / 'recovery_inventory.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle", type=Path, default=TEST.parent.parent / "kaggle_output")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--celeba", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
