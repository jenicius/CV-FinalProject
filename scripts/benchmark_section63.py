"""Controlled GPU benchmark for ChordEdit Section 6.3.

Copy to scripts/benchmark_section63.py in CV-FinalProject. This benchmark
requires original CelebA images, local FP32 SD-Turbo weights, and (for the
adaptive policy) the exact CLIP snapshot and controller checkpoint.

No generated images are saved. Preload image bytes and decode PIL portraits
before any timing. An execution is one pipeline(..., output_type='pil') call.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_config import load_project_paths, validate_sd_turbo_paths
from transport_common import ACTIONS, CONDITIONS, SEED, direction_name, edit_config, file_digest, manifest_rows, read_json
from transport_inference import load_pipeline


def synchronize(torch):
    torch.cuda.synchronize()


def timed(torch, fn):
    """Synchronize and measure full CPU+GPU call, without filesystem I/O.

    Peak allocated memory is absolute for this process: it includes model
    parameters resident before the call, unlike incremental allocation.
    """
    synchronize(torch)
    torch.cuda.reset_peak_memory_stats()
    baseline = int(torch.cuda.memory_allocated())
    t0 = time.perf_counter()
    result = fn()
    synchronize(torch)
    seconds = time.perf_counter() - t0
    peak = int(torch.cuda.max_memory_allocated())
    return result, seconds, peak, baseline


def make_controller(checkpoint_path, clip_dir, device):
    from controller_model import FrozenClip, clip_spec, controller_inputs, load_controller

    spec = clip_spec(clip_dir)
    mlp, checkpoint = load_controller(checkpoint_path, device)
    if spec != checkpoint["clip"]:
        raise ValueError("CLIP feature extractor does not match controller training")
    encoder = FrozenClip(clip_dir, spec, device)

    def predict(image, request, torch):
        with torch.inference_mode():
            embedding, feature_sec, feature_peak, feature_base = timed(torch, lambda: encoder.encode(image))
            def apply_mlp():
                return int(mlp(controller_inputs(embedding, [request])).argmax(dim=1).item())
            action, mlp_sec, mlp_peak, mlp_base = timed(torch, apply_mlp)
        return action, {"feature_sec": feature_sec, "mlp_sec": mlp_sec,
                        "feature_peak_allocated_bytes": feature_peak,
                        "mlp_peak_allocated_bytes": mlp_peak,
                        "feature_baseline_allocated_bytes": feature_base,
                        "mlp_baseline_allocated_bytes": mlp_base}

    return predict


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        for direction in ("overall", row["family"], row["edit_direction"]):
            groups[(direction, row["refinement_condition"])].append(row)
    output = []
    for (direction, condition), rows in sorted(groups.items()):
        sec = [r["inference_sec"] for r in rows]
        mem = [r["inference_peak_allocated_bytes"] / (1024**3) for r in rows]
        stats = {"group": direction, "refinement_condition": condition, "n": len(rows),
                 "inference_sec_mean": statistics.mean(sec), "inference_sec_median": statistics.median(sec),
                 "inference_sec_sd": statistics.stdev(sec) if len(sec)>1 else None,
                 "inference_peak_allocated_gib_max": max(mem),
                 "inference_peak_allocated_gib_mean": statistics.mean(mem)}
        if "feature_sec" in rows[0]:
            # Predictor is called once per request. It is deliberately copied
            # to both refinement rows; de-duplicate for total-request means.
            chosen = { (r["sample_id"], r["repeat"]): r for r in rows }
            stats["feature_sec_mean_per_request"] = statistics.mean(r["feature_sec"] for r in chosen.values())
            stats["mlp_sec_mean_per_request"] = statistics.mean(r["mlp_sec"] for r in chosen.values())
            stats["controller_overhead_sec_mean_per_request"] = statistics.mean(r["feature_sec"] + r["mlp_sec"] for r in chosen.values())
        output.append(stats)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["original", "global", "direction_specific", "adaptive"], required=True)
    parser.add_argument("--paths-config", type=Path, default=REPO_ROOT / "configs/paths.local.json")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "manifests/test.jsonl")
    parser.add_argument("--tuned", type=Path, default=REPO_ROOT / "reports/tuning/tuned.json")
    parser.add_argument("--controller", type=Path, default=REPO_ROOT / "reports/controller/controller.pt")
    parser.add_argument("--clip-dir", type=Path, help="CLIP snapshot used for controller training (adaptive only)")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON output; never edited images")
    parser.add_argument("--warmups", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="Smoke test only; omit for final benchmarking")
    args = parser.parse_args()
    if args.warmups < 2 or args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Expect warmups>=2, repeats>=1, and positive limit")
    if args.method == "adaptive" and args.clip_dir is None:
        parser.error("--clip-dir is required for adaptive")

    import torch
    from PIL import Image
    from run_baseline_celeba import reset_all_seeds

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required; use the same hardware for all method runs")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda"
    paths = load_project_paths(args.paths_config)
    components = validate_sd_turbo_paths(paths)
    requests = manifest_rows(args.manifest)[:args.limit]
    tuned = read_json(args.tuned)
    # Input I/O and PIL RGB conversion are intentionally outside measured calls.
    images = {}
    for request in requests:
        source = paths.celeba.images_dir / request["filename"]
        with Image.open(source) as image:
            images[request["sample_id"]] = image.convert("RGB")
    pipeline = load_pipeline(components, device)
    predict = make_controller(args.controller, args.clip_dir, device) if args.method == "adaptive" else None

    def choice(row, image):
        if args.method == "original":
            return (1.0, 0.75), {}
        if args.method == "global":
            c = tuned["global"]
            return (c["lambda"], c["tau"]), {}
        if args.method == "direction_specific":
            c = tuned["direction_specific"][direction_name(row)]
            return (c["lambda"], c["tau"]), {}
        index, d = predict(image, row, torch)
        return ACTIONS[index], {"predicted_action": index, **d}

    # Run all warm-ups before measured calls, for both refinement conditions.
    for i in range(args.warmups):
        req = requests[i % len(requests)]
        image = images[req["sample_id"]]
        action, _ = choice(req, image)
        for cleanup in CONDITIONS.values():
            reset_all_seeds(SEED)
            with torch.inference_mode():
                pipeline(image=image, source_prompt=req["source_prompt"], target_prompt=req["target_prompt"],
                         edit_config=edit_config(*action, cleanup), seed=SEED, output_type="pil")
            synchronize(torch)

    rows = []
    for repeat in range(args.repeats):
        order = list(requests)
        random.Random(SEED + repeat).shuffle(order)
        for i, request in enumerate(order):
            image = images[request["sample_id"]]
            action, overhead = choice(request, image)
            for condition, cleanup in CONDITIONS.items():
                reset_all_seeds(SEED)
                def run():
                    with torch.inference_mode():
                        return pipeline(image=image, source_prompt=request["source_prompt"],
                                        target_prompt=request["target_prompt"],
                                        edit_config=edit_config(*action, cleanup), seed=SEED, output_type="pil")
                result, sec, mem, baseline = timed(torch, run)
                if not result.images or result.images[0].size != (512, 512):
                    raise RuntimeError(f"Unexpected output image for {request['sample_id']}")
                del result
                rows.append({"method": args.method, "repeat": repeat, "sample_id": request["sample_id"],
                             "family": request["attribute"], "edit_direction": direction_name(request),
                             "refinement_condition": condition, "lambda": action[0], "tau": action[1],
                             "seed": SEED, "inference_sec": sec,
                             "inference_peak_allocated_bytes": mem,
                             "inference_baseline_allocated_bytes": baseline,
                             "request_peak_allocated_bytes": max(mem, overhead.get("feature_peak_allocated_bytes", 0),
                                                                 overhead.get("mlp_peak_allocated_bytes", 0)),
                             **overhead})
            if (i + 1) % 10 == 0:
                print(f"{args.method} repeat {repeat+1}/{args.repeats}: {i+1}/{len(order)} requests", flush=True)

    metadata = {"protocol": "CV_Revised_Proposal.pdf Section 6.3", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "method": args.method, "hardware": torch.cuda.get_device_name(),
                "python": platform.python_version(), "torch": torch.__version__,
                "git_ref": None, "device": device, "dtype": "fp32", "seed": SEED,
                "warmups": args.warmups, "repeats": args.repeats, "request_count": len(requests),
                "manifest_sha256": file_digest(args.manifest),
                "tuned_sha256": file_digest(args.tuned),
                "controller_sha256": file_digest(args.controller) if predict else None,
                "timing_definition": "CUDA-synchronized perf_counter around ChordEdit pipeline call; source I/O, evaluator and PNG save excluded; PIL output included",
                "gpu_memory_definition": "torch.cuda.max_memory_allocated absolute peak; baseline is memory_allocated immediately before call; includes all resident models"}
    import subprocess
    try:
        metadata["git_ref"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, timeout=10).strip()
    except Exception:
        pass
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"metadata": metadata, "summary": summarize(rows), "records": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}: {len(rows)} measurements", flush=True)


if __name__ == "__main__":
    main()
