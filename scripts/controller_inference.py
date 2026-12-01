"""Resumable ChordEdit execution shared by controller generation and application."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from controller_data import (
    ACTIONS, CONDITIONS, IMAGE_SIZE, REQUEST_FIELDS, SEED, atomic_write, edit_config,
    identifier, read_jsonl, resolve_source, write_jsonl,
)
from path_config import DEFAULT_PATHS_CONFIG, validate_sd_turbo_paths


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
    return row["sample_id"], row["lambda"], row["tau"], row["refinement_condition"], row["seed"]


def recover_journal(path):
    if not path.is_file():
        return {}
    with path.open("rb+") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(offset)
                break
    return {result_key(row): row for row in read_jsonl(path)}


def load_pipeline(components, device):
    import torch
    from run_baseline_celeba import ChordEditPipeline

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return ChordEditPipeline.from_local_weights(
        component_paths=components, device=device, torch_dtype=torch.float32,
        image_size=IMAGE_SIZE, use_center_crop=True, compute_dtype=torch.float32,
        use_attention_mask=False, use_safety_checker=False,
    )


def edit_image(pipeline, image, row, output_path, synchronize):
    from run_baseline_celeba import reset_all_seeds

    reset_all_seeds(SEED)
    synchronize()
    started = time.perf_counter()
    try:
        output = pipeline(
            image=image, source_prompt=row["source_prompt"], target_prompt=row["target_prompt"],
            edit_config=row["edit_config"], seed=SEED, output_type="pil",
        )
    finally:
        synchronize()
        row["runtime_sec"] = time.perf_counter() - started
    atomic_write(output_path, lambda stream: output.images[0].save(stream, format="PNG"), binary=True)


def edit_records(item, source, root, run, environment, prediction=None):
    request = {field: item[field] for field in REQUEST_FIELDS}
    if run["mode"] == "grid":
        actions = ACTIONS
    else:
        index = prediction["predicted_action"]
        action = ACTIONS[index] if index is not None else (None, None)
        actions = (action,)
    for lam, tau in actions:
        folder = Path(f"lambda-{lam}_tau-{tau}") if run["mode"] == "grid" else Path()
        for condition, cleanup in CONDITIONS.items():
            relative = folder / condition / f"{item['sample_id']}.png"
            config = edit_config(lam, tau, cleanup) if lam is not None else None
            yield {
                **request, **(prediction or {}),
                "lambda": lam, "tau": tau, "t_start": config["t_start"] if config else None,
                "t_delta": 0.15, "t_end": 0.30, "edit_config": config,
                "refinement_condition": condition, "cleanup": cleanup, "seed": SEED,
                "source_image_path": str(source), "output_image_path": str(root / relative),
                "output_relative_path": relative.as_posix(), "image_size": IMAGE_SIZE,
                "mode": run["mode"], "manifest_id": run["manifest_id"], "environment": environment,
                "runtime_sec": None, "status": "failure", "error_message": None,
            }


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
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".generation.lock"), timeout=0):
        info = root / "run.json"
        if info.is_file():
            if json.loads(info.read_text(encoding="utf-8")) != run:
                raise ValueError(f"Run settings differ in {root}. Choose another --output-dir.")
        else:
            atomic_write(info, lambda stream: json.dump(run, stream, indent=2))
        journal = root / "attempts.jsonl"
        snapshot = root / "results.jsonl"
        latest = recover_journal(journal)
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

                for row in edit_records(item, source, root, run, environment, prediction):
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
                            edit_image(pipeline, image, row, output, synchronize)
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
            {**row, "output_image_path": str(root / row["output_relative_path"])}
            for row in latest.values()
        )
        write_jsonl(snapshot, rows)
        print(f"Saved {saved}, skipped {skipped}, failed {failed}. Results at {snapshot}")
