"""Resumable ChordEdit execution shared by controller generation and application."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from path_config import DEFAULT_PATHS_CONFIG, validate_sd_turbo_paths
from transport_common import (
    ACTIONS, CONDITIONS, IMAGE_SIZE, SEED, candidate_key, edit_config,
    identifier, read_json, resolve_source, write_json,
)
from transport_inference import attempt, candidate_records, load_pipeline, recover_journal


def add_run_arguments(parser, *, manifest_required=False):
    parser.add_argument("--paths-config", type=Path, default=DEFAULT_PATHS_CONFIG)
    parser.add_argument("--manifest", type=Path, required=manifest_required)
    parser.add_argument("--output-dir", type=Path, help="Dedicated output directory for this run")
    parser.add_argument("--device", help="Torch device, defaults to CUDA when available")
    parser.add_argument("--limit", type=int, help="Process only the first N requests")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", dest="overwrite", action="store_false", help="Resume missing and failed outputs (default)")
    mode.add_argument("--overwrite", action="store_true", help="Regenerate all outputs in the selected slice")
    parser.set_defaults(overwrite=False)


def result_key(row):
    if row["mode"] == "adaptive":
        return row["sample_id"], row["refinement_condition"]
    return candidate_key(row)


def run_edits(args, paths, manifest, *, predictor_factory=None, checkpoint=None):
    import torch
    from filelock import FileLock
    from PIL import Image
    from run_baseline_celeba import collect_environment_metadata

    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    splits = {row["split"] for row in manifest}
    split = next(iter(splits)) if len(splits) == 1 else "mixed"
    mode = "adaptive" if predictor_factory else "grid"
    experiment = "controller_candidates" if mode == "grid" else mode
    root = args.output_dir or paths.output_dir / "transport" / experiment / split
    root = root.resolve()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    components = validate_sd_turbo_paths(paths)
    environment = collect_environment_metadata(paths.sd_turbo_dir.resolve(), device)

    def synchronize():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)

    run = {
        "mode": mode, "manifest_id": identifier(manifest), "actions": [list(action) for action in ACTIONS],
        "edit_configs": [edit_config(*action, cleanup) for action in ACTIONS for cleanup in CONDITIONS.values()],
        "seed": SEED, "image_size": IMAGE_SIZE, "sd_turbo_dir": str(paths.sd_turbo_dir.resolve()),
        "controller_checkpoint_sha256": checkpoint["controller_checkpoint_sha256"] if checkpoint else None,
    }
    records_config = {
        **run, "environment": environment,
        "configuration_id": run["controller_checkpoint_sha256"] or identifier(run["actions"]),
    }
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".generation.lock"), timeout=0):
        info = root / "run.json"
        if info.is_file():
            if read_json(info) != run:
                raise ValueError(f"Run settings differ in {root}. Choose another --output-dir.")
        else:
            write_json(info, run)
        journal = root / "attempts.jsonl"
        snapshot = root / "results.jsonl"
        latest = recover_journal(journal, result_key)
        by_sample = {}
        for key, row in latest.items():
            by_sample.setdefault(row["sample_id"], {})[key] = row
        pipeline = predictor = None
        saved = skipped = failed = 0
        with journal.open("a", encoding="utf-8") as log:
            for item in manifest[:args.limit]:
                sid = item["sample_id"]
                source = resolve_source(paths, item, official=mode == "grid")
                prior = by_sample.get(sid, {})
                if any(row["source_image_path"] != str(source) for row in prior.values()):
                    raise ValueError(f"Source path changed for {sid}. Restore its mount or choose another --output-dir.")

                def already_saved(row):
                    return (
                        not args.overwrite
                        and prior.get(result_key(row), {}).get("status") == "success"
                        and (root / row["output_relative_path"]).is_file()
                    )

                image = source_error = None
                prediction = None
                if predictor_factory:
                    # Keep one persisted decision across retries, including a one-sided interruption.
                    previous = next((row for row in prior.values() if row["predicted_action"] is not None), None)
                    prediction = {**checkpoint, "predicted_action": None, "controller_overhead_sec": None}
                    if previous is not None:
                        for field in ("predicted_action", "controller_overhead_sec"):
                            prediction[field] = previous[field]
                    else:
                        if predictor is None:
                            predictor = predictor_factory(device)
                        started = None
                        try:
                            with Image.open(source) as raw:
                                image = raw.convert("RGB")
                            synchronize()
                            started = time.perf_counter()
                            prediction["predicted_action"] = predictor(image, item)
                        except Exception as exc:
                            source_error = f"{type(exc).__name__}: {exc}"
                        finally:
                            if started is not None:
                                synchronize()
                                prediction["controller_overhead_sec"] = time.perf_counter() - started

                pairs = ACTIONS
                if prediction is not None:
                    index = prediction["predicted_action"]
                    pairs = [ACTIONS[index] if index is not None else (None, None)]
                for row in candidate_records(item, pairs, root, source, records_config):
                    if prediction is not None:
                        row.update(prediction)
                    if already_saved(row):
                        skipped += 1
                        continue
                    snapshot.unlink(missing_ok=True)
                    output = Path(row["output_image_path"])
                    if image is None and source_error is None:
                        try:
                            with Image.open(source) as raw:
                                image = raw.convert("RGB")
                        except Exception as exc:
                            source_error = f"{type(exc).__name__}: {exc}"
                    if source_error is None:
                        if pipeline is None:
                            pipeline = load_pipeline(components, device)
                        try:
                            attempt(pipeline, row, image, output, device)
                            row["status"] = "success"
                        except Exception as exc:
                            row["error_message"] = f"{type(exc).__name__}: {exc}"
                    else:
                        row["error_message"] = source_error
                    if row["status"] == "success":
                        saved += 1
                    else:
                        output.unlink(missing_ok=True)
                        failed += 1
                        print(f"{result_key(row)}: {row['error_message']}", flush=True)
                    row["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    os.fsync(log.fileno())
                    latest[result_key(row)] = row
                print(f"{sid}: saved={saved}, skipped={skipped}, failed={failed}", flush=True)
        rows = (
            {"configuration_id": records_config["configuration_id"], **row,
             "output_image_path": str(root / row["output_relative_path"])}
            for row in latest.values()
        )
        write_json(snapshot, rows, lines=True)
        print(f"Saved {saved}, skipped {skipped}, failed {failed}. Results at {snapshot}")
