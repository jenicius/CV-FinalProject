from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from path_config import DEFAULT_PATHS_CONFIG, load_project_paths
from transport_common import CLIP_ID, DIRECTIONS, TARGET_ATTRS, attribute_success, target_for
from transport_evaluator import FrozenEvaluator, center_crop_512

LOGGER = logging.getLogger("evaluate_baseline")


def cached_clip_dir() -> Path:
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(CLIP_ID, "config.json")
    if isinstance(cached, str):
        return Path(cached).parent
    raise FileNotFoundError(f"Pass --clip-dir with the local {CLIP_ID} snapshot")


def generate_qualitative_figures(
    test_records: List[Dict[str, Any]],
    no_ref_dir: Path,
    ref_dir: Path,
    images_dir: Path,
    figures_dir: Path,
    samples_per_page: int = 4,
) -> List[Path]:
    """Generate 1 full-page 3-column figure per editing prompt (4 rows x 3 columns)."""
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    for attr, direction in DIRECTIONS:
        subset = [r for r in test_records if r["attribute"] == attr and r["direction"] == direction]
        chosen = subset[:samples_per_page]
        if not chosen:
            continue

        n_rows = len(chosen)
        fig, axes = plt.subplots(n_rows, 3, figsize=(11.5, 3.6 * n_rows))
        if n_rows == 1:
            axes = [axes]

        src_prompt = chosen[0]["source_prompt"]
        tgt_prompt = chosen[0]["target_prompt"]
        fig.suptitle(
            f"Attribute: {attr} ({direction})\n"
            f"Source: \"{src_prompt}\"  →  Target: \"{tgt_prompt}\"",
            fontsize=12.5,
            fontweight="bold",
            y=0.995,
        )

        col_headers = [
            "Original",
            "ChordEdit (w/o prox)",
            "ChordEdit (w/ prox)",
        ]

        for row_idx, rec in enumerate(chosen):
            sid = rec["sample_id"]
            fn = rec["filename"]
            orig_img = center_crop_512(images_dir / fn)
            wo_prox_img = Image.open(no_ref_dir / f"{sid}.png").convert("RGB")
            w_prox_img = Image.open(ref_dir / f"{sid}.png").convert("RGB")

            row_imgs = [orig_img, wo_prox_img, w_prox_img]
            for col_idx, (ax, im) in enumerate(zip(axes[row_idx], row_imgs)):
                ax.imshow(im)
                if row_idx == 0:
                    ax.set_title(col_headers[col_idx], fontsize=12, fontweight="bold", pad=8)
                if col_idx == 0:
                    ax.set_ylabel(fn, fontsize=10, fontweight="bold", rotation=90, labelpad=8)
                ax.set_xticks([])
                ax.set_yticks([])

        plt.tight_layout(rect=[0, 0, 1, 0.965])
        out_file = figures_dir / f"figure_{attr.lower()}_{direction}.png"
        plt.savefig(out_file, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_file)
        LOGGER.info("Saved full-page qualitative figure: %s", out_file)

    return saved_paths


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Evaluate Baseline (Section 6.1) and generate report figures.")
    parser.add_argument("--paths-config", type=str, default=str(DEFAULT_PATHS_CONFIG))
    parser.add_argument("--samples-per-figure", type=int, default=4, help="Rows per full-page figure (default: 4).")
    parser.add_argument("--checkpoint", type=Path, help="Original celeba_attr_classifier.pt")
    parser.add_argument("--clip-dir", type=Path, help="Local CLIP ViT-B/32 snapshot")
    parser.add_argument("--buffalo-dir", type=Path, default=Path.home() / ".insightface" / "models" / "buffalo_l",
                        help="Local directory containing det_10g.onnx and w600k_r50.onnx")
    parser.add_argument("--device", help="Torch device (defaults to CUDA when available)")
    args = parser.parse_args()

    paths = load_project_paths(args.paths_config)
    test_manifest = paths.output_dir / "manifests" / "test.jsonl"
    no_ref_dir = paths.output_dir / "baseline" / "test" / "no_refinement"
    ref_dir = paths.output_dir / "baseline" / "test" / "refinement"

    # Fallback: if outputs were attached as a Kaggle Input dataset instead of /kaggle/working
    input_root = Path("/kaggle/input")
    if not test_manifest.is_file() and input_root.is_dir():
        found_test = sorted(input_root.rglob("test.jsonl"))
        if found_test:
            test_manifest = found_test[0]
            LOGGER.info("Using test manifest from /kaggle/input: %s", test_manifest)

    if not no_ref_dir.is_dir() and input_root.is_dir():
        found_noref = [p for p in input_root.rglob("no_refinement") if p.is_dir() and "test" in str(p)]
        found_ref = [p for p in input_root.rglob("refinement") if p.is_dir() and "test" in str(p)]
        if found_noref and found_ref:
            no_ref_dir = found_noref[0]
            ref_dir = found_ref[0]
            LOGGER.info("Using baseline test images from /kaggle/input: %s", no_ref_dir.parent)

    test_records = [json.loads(l) for l in test_manifest.read_text().splitlines() if l.strip()]

    eval_dir = paths.output_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = args.checkpoint or eval_dir / "celeba_attr_classifier.pt"
    try:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Mount the original CelebA classifier checkpoint: {checkpoint}")
        evaluator = FrozenEvaluator(checkpoint, args.clip_dir or cached_clip_dir(), args.buffalo_dir, args.device)
        val_agreement = evaluator.val_agreement
    except (FileNotFoundError, ImportError, ValueError) as exc:
        parser.exit(2, f"Offline baseline evaluation stopped: {exc}\n")

    # Pre-load images and evaluate
    LOGGER.info("Evaluating 120 test requests across w/o prox and w/ prox (240 edited images)...")
    orig_imgs = [center_crop_512(paths.celeba.images_dir / r["filename"]) for r in test_records]
    wo_imgs = [Image.open(no_ref_dir / f"{r['sample_id']}.png").convert("RGB") for r in test_records]
    w_imgs = [Image.open(ref_dir / f"{r['sample_id']}.png").convert("RGB") for r in test_records]

    probs_wo = evaluator.predict_probs(wo_imgs)
    probs_w = evaluator.predict_probs(w_imgs)

    attr_to_idx = {a: i for i, a in enumerate(TARGET_ATTRS)}

    per_sample_eval = []
    grouped_stats: Dict[Tuple[str, str, str], Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))

    for i, rec in enumerate(test_records):
        attr = rec["attribute"]
        direction = rec["direction"]
        t_attr, present = target_for(rec)
        t_sign = 1 if present else -1
        t_idx = attr_to_idx[t_attr]
        thr = evaluator.thresholds[t_attr]

        src_emb = evaluator.embedding(orig_imgs[i])

        for cond_label, probs_arr, edit_img in [
            ("w/o prox", probs_wo[i], wo_imgs[i]),
            ("w/ prox", probs_w[i], w_imgs[i]),
        ]:
            p_pos = float(probs_arr[t_idx])
            target_conf = p_pos if present else 1.0 - p_pos
            attr_success = attribute_success(p_pos, thr, present)

            out_emb = evaluator.embedding(edit_img)
            if src_emb is not None and out_emb is not None:
                cos_sim = float(np.dot(src_emb, out_emb))
                det_fail = 0
            else:
                cos_sim = None
                det_fail = 1

            key = (attr, direction, cond_label)
            grouped_stats[key]["attr_success"].append(attr_success)
            grouped_stats[key]["target_conf"].append(target_conf)
            grouped_stats[key]["det_fail"].append(det_fail)
            if cos_sim is not None:
                grouped_stats[key]["cos_sim"].append(cos_sim)

            per_sample_eval.append(
                {
                    "sample_id": rec["sample_id"],
                    "filename": rec["filename"],
                    "attribute": attr,
                    "direction": direction,
                    "condition": cond_label,
                    "target_attribute": t_attr,
                    "target_state": t_sign,
                    "target_confidence": round(target_conf, 4),
                    "attribute_success": bool(attr_success),
                    "arcface_cosine_sim": round(cos_sim, 4) if cos_sim is not None else None,
                    "face_detection_failure": bool(det_fail),
                }
            )

    # Save per-sample evaluation records
    with (eval_dir / "test_evaluation_records.jsonl").open("w", encoding="utf-8") as f:
        for row in per_sample_eval:
            f.write(json.dumps(row) + "\n")

    # Build quantitative summary table
    md_lines = [
        "# Baseline Quantitative Results (Section 6.1 Automatic Measurements)",
        "",
        "## 1. Validation Source-Label Agreement & Fixed Classifier Thresholds",
        "| Target Attribute | Validation Source Agreement (%) | Fixed Threshold ($\\theta$) |",
        "| :--- | :---: | :---: |",
    ]
    for a in TARGET_ATTRS:
        md_lines.append(f"| `{a}` | {val_agreement[a]:.2f}% | {evaluator.thresholds[a]:.3f} |")

    md_lines.extend(
        [
            "",
            "## 2. Held-Out Test Set Evaluation (120 Requests × 2 Conditions = 240 Outputs)",
            "| Attribute Family | Direction | N | Method | Attr. Success (%) | Mean Target Conf. | ArcFace Sim ($s_{\\text{id}}$) | Face Det. Failures |",
            "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
        ]
    )

    summary_rows = []
    for attr, direction in DIRECTIONS:
        for cond_label in ("w/o prox", "w/ prox"):
            st = grouped_stats[(attr, direction, cond_label)]
            n_total = len(st["attr_success"])
            succ_rate = 100.0 * sum(st["attr_success"]) / max(1, n_total)
            mean_conf = sum(st["target_conf"]) / max(1, n_total)
            sims = st["cos_sim"]
            mean_sim = sum(sims) / len(sims) if sims else None
            det_fails = sum(st["det_fail"])
            sim_str = f"{mean_sim:.3f}" if mean_sim is not None else "N/A"
            md_lines.append(
                f"| **{attr}** | `{direction}` | {n_total} | ChordEdit ({cond_label}) | "
                f"{succ_rate:.1f}% | {mean_conf:.3f} | {sim_str} | {det_fails}/{n_total} |"
            )
            summary_rows.append(
                {
                    "attribute": attr,
                    "direction": direction,
                    "n": n_total,
                    "method": f"ChordEdit ({cond_label})",
                    "attr_success_pct": round(succ_rate, 2),
                    "mean_target_conf": round(mean_conf, 4),
                    "mean_arcface_sim": round(mean_sim, 4) if mean_sim is not None else None,
                    "det_failures": det_fails,
                }
            )

    # Overall averages for w/o prox and w/ prox
    for cond_label in ("w/o prox", "w/ prox"):
        all_succ = [x["attribute_success"] for x in per_sample_eval if x["condition"] == cond_label]
        all_conf = [x["target_confidence"] for x in per_sample_eval if x["condition"] == cond_label]
        all_sims = [
            x["arcface_cosine_sim"]
            for x in per_sample_eval
            if x["condition"] == cond_label and x["arcface_cosine_sim"] is not None
        ]
        all_fails = [x["face_detection_failure"] for x in per_sample_eval if x["condition"] == cond_label]
        n_tot = len(all_succ)
        s_pct = 100.0 * sum(all_succ) / max(1, n_tot)
        m_conf = sum(all_conf) / max(1, n_tot)
        m_sim = sum(all_sims) / len(all_sims) if all_sims else 0.0
        f_cnt = sum(all_fails)
        md_lines.append(
            f"| **All Families** | **Overall** | **{n_tot}** | **ChordEdit ({cond_label})** | "
            f"**{s_pct:.1f}%** | **{m_conf:.3f}** | **{m_sim:.3f}** | **{f_cnt}/{n_tot}** |"
        )
        summary_rows.append(
            {
                "attribute": "OVERALL",
                "direction": "all",
                "n": n_tot,
                "method": f"ChordEdit ({cond_label})",
                "attr_success_pct": round(s_pct, 2),
                "mean_target_conf": round(m_conf, 4),
                "mean_arcface_sim": round(m_sim, 4),
                "det_failures": f_cnt,
            }
        )

    table_md_path = eval_dir / "baseline_quantitative_table.md"
    table_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    (eval_dir / "baseline_metrics_summary.json").write_text(
        json.dumps(
            {
                "val_source_agreement_pct": val_agreement,
                "fixed_thresholds": evaluator.thresholds,
                "test_summary": summary_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 3. Generate the 8 full-page qualitative figures
    figures_dir = eval_dir / "figures"
    generate_qualitative_figures(
        test_records=test_records,
        no_ref_dir=no_ref_dir,
        ref_dir=ref_dir,
        images_dir=paths.celeba.images_dir,
        figures_dir=figures_dir,
        samples_per_page=args.samples_per_figure,
    )

    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
