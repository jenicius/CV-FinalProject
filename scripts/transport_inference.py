"""Common single-pipeline runner for the grid and selected fixed baselines."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from path_config import DEFAULT_PATHS_CONFIG, load_project_paths, validate_sd_turbo_paths
from transport_common import (
    CONDITIONS, REQUEST_FIELDS, SEED, candidate_key, edit_config, identifier,
    manifest_rows, read_json, read_rows, write_json,
)


def inference_arguments(parser, default_manifest=None):
    parser.add_argument("--manifest", type=Path, default=default_manifest, required=default_manifest is None)
    parser.add_argument("--paths-config", type=Path, default=DEFAULT_PATHS_CONFIG)
    parser.add_argument("--limit", type=int, help="First N manifest requests")
    parser.add_argument("--device", help="Torch device (defaults to CUDA when available)")
    retries = parser.add_mutually_exclusive_group()
    retries.add_argument("--resume", dest="overwrite", action="store_false", help="Resume the same run (default)")
    retries.add_argument("--overwrite", action="store_true", help="Reattempt all selected keys in the same run")
    parser.set_defaults(overwrite=False)


def recover_journal(path):
    """A killed append can leave an unterminated final line. Earlier errors are fatal."""
    if not path.exists():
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
    return {candidate_key(row): row for row in read_rows(path)}


def attempt(pipeline, row, image, out, device):
    import torch
    from run_baseline_celeba import reset_all_seeds

    use_cuda = torch.device(device).type == "cuda"
    reset_all_seeds(SEED)
    if use_cuda:
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    try:
        result = pipeline(image=image, source_prompt=row["source_prompt"], target_prompt=row["target_prompt"],
                          edit_config=row["edit_config"], seed=SEED, output_type="pil")
    finally:
        if use_cuda:
            torch.cuda.synchronize(device)
        row["runtime_sec"] = time.perf_counter() - start

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    try:
        result.images[0].save(tmp, format="PNG")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


def candidate_records(item, pairs, root, source, experiment):
    request = {field: item[field] for field in REQUEST_FIELDS}
    for lam, tau in pairs:
        folder = Path(f"lambda-{lam}_tau-{tau}") if experiment["mode"] == "grid" else Path()
        for condition, cleanup in CONDITIONS.items():
            relative = folder / condition / (item["sample_id"] + ".png")
            cfg = edit_config(lam, tau, cleanup)
            yield {
                **request, "lambda": lam, "tau": tau, "t_start": cfg["t_start"],
                "t_delta": cfg["t_delta"], "t_end": cfg["t_end"], "edit_config": cfg,
                "refinement_condition": condition, "cleanup": cleanup, "seed": SEED,
                "image_size": 512, "source_image_path": str(source), "output_image_path": str(root / relative),
                "output_relative_path": relative.as_posix(), "environment": experiment["environment"],
                "manifest_id": experiment["manifest_id"], "mode": experiment["mode"],
                "configuration_id": experiment["configuration_id"], "runtime_sec": None,
                "status": "failure", "error_message": None,
            }


def load_pipeline(components, device):
    import torch
    from run_baseline_celeba import ChordEditPipeline

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return ChordEditPipeline.from_local_weights(
        component_paths=components, device=device, torch_dtype=torch.float32,
        compute_dtype=torch.float32, image_size=512, use_center_crop=True,
        use_attention_mask=False, use_safety_checker=False,
    )


def run(args, mode, pairs_for, configuration_id):
    paths = load_project_paths(args.paths_config)
    manifest = manifest_rows(args.manifest)
    manifest_id = identifier(manifest)
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    requests = manifest[:args.limit]
    split = requests[0]["split"]
    root = (paths.output_dir / "transport" / mode / split).resolve()
    # Resolve selected actions before any inference or filesystem mutations.
    schedule = [(r, pairs_for(r)) for r in requests]
    components = validate_sd_turbo_paths(paths)

    import torch
    from filelock import FileLock
    from PIL import Image
    from run_baseline_celeba import collect_environment_metadata

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    environment = collect_environment_metadata(paths.sd_turbo_dir.resolve(), device)
    experiment = dict(manifest_id=manifest_id, configuration_id=configuration_id, mode=mode,
                      images_dir=str(paths.celeba.images_dir.resolve()), environment=environment,
                      seed=SEED, image_size=512)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".generation.lock"), timeout=0):
        info = root / "run.json"
        if info.exists() and read_json(info) != experiment:
            raise ValueError(f"Run metadata differs in {root}. Use a fresh configured output_dir.")
        write_json(info, experiment)
        journal = root / "attempts.jsonl"
        latest = recover_journal(journal)
        snapshot = root / "results.jsonl"
        pipeline = None
        saved = failed = skipped = 0
        with journal.open("a", encoding="utf-8") as log:
            for item, pairs in schedule:
                sid = item["sample_id"]
                source = paths.celeba.images_dir / item["filename"]
                if item.get("image_path") and Path(item["image_path"]).is_file():
                    source = Path(item["image_path"])
                source = source.resolve()
                image = None
                for row in candidate_records(item, pairs, root, source, experiment):
                    out = Path(row["output_image_path"])
                    key = candidate_key(row)
                    prior = latest.get(key, {})
                    if (not args.overwrite and prior.get("status") == "success" and out.is_file()
                            and prior["source_image_path"] == str(source)):
                        skipped += 1
                        continue
                    if pipeline is None:
                        pipeline = load_pipeline(components, device)
                        snapshot.unlink(missing_ok=True)
                    try:
                        if image is None:
                            with Image.open(source) as raw:
                                image = raw.convert("RGB")
                        attempt(pipeline, row, image, out, device)
                        row["status"] = "success"
                        saved += 1
                    except Exception as exc:
                        row["error_message"] = f"{type(exc).__name__}: {exc}"
                        out.unlink(missing_ok=True)
                        failed += 1
                        print(f"{key}: {row['error_message']}", flush=True)
                    row["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    os.fsync(log.fileno())
                    latest[key] = row
                print(f"{sid}: saved={saved}, skipped={skipped}, failed={failed}", flush=True)
        write_json(snapshot, latest.values(), lines=True)
        print(f"{len(latest)} distinct candidates in {root}")
