"""Assemble slide data and extract verified, private qualitative panels."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_paper_appendix import BOOTSTRAP_SEED, DIRECTION_LABELS, REPLICATES, paired
from build_paper_qualitative import load_archives, member_path, read_edit, verify_generation_records
from paper_results import OFF, ON, PAPER, automatic_results, efficiency_results, load_scores, score_totals
from prepare_blinded_audit import TEST_ARCHIVES, source_reader
from transport_common import direction_name, read_json, write_json
from transport_evaluator import center_crop_512

BUILD = ROOT / "presentation/.build"
POLICIES = (("direction", "direction_specific", OFF), ("atc", "adaptive", OFF))
REFINEMENT = (("off", "original", OFF), ("on", "original", ON))
CASES = {
    "objectives": ("test_smiling_add_199657", REFINEMENT),
    "timestep": ("test_mustache_add_198278", (("early", "direction_specific", ON), ("late", "adaptive", ON))),
    "refinement": ("test_mustache_add_201246", REFINEMENT),
    "mustache": ("test_mustache_add_200150", POLICIES),
    "smile": ("test_smiling_add_183361", POLICIES),
    "glasses": ("test_eyeglasses_remove_201339", POLICIES),
}


def prepare(celeba, kaggle):
    requests, scores = load_scores()
    strata = {
        direction: [sid for sid, request in requests.items() if direction_name(request) == direction]
        for direction in DIRECTION_LABELS
    }
    automatic = automatic_results(requests, scores)
    data = {
        "automatic": automatic,
        "paired": {
            condition: paired(strata, scores, ("direction_specific", condition), ("adaptive", condition))
            for condition in (OFF, ON)
        },
        "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": REPLICATES},
        "audit": read_json(PAPER / "human_audit_aggregates.json"),
        "efficiency": efficiency_results(requests),
        "workload": read_json(PAPER / "offline_workload.json"),
        "glassesDirection": {
            method: {condition: score_totals([indexed[sid, condition] for sid in strata["Eyeglasses/remove"]])
                     for condition in (OFF, ON)}
            for method, indexed in scores.items()
        },
        "cases": {},
    }
    for name, (sid, variants) in CASES.items():
        request = requests[sid]
        data["cases"][name] = {
            "sample_id": sid, "seed": 42, "attribute": request["attribute"], "direction": request["direction"],
            "source_prompt": request["source_prompt"], "target_prompt": request["target_prompt"],
            "variants": {
                key: {"policy": method, "refinement": condition, **{
                    field: scores[method][sid, condition][field]
                    for field in ("lambda", "tau", "arcface_cosine_sim", "attribute_success")
                }}
                for key, method, condition in variants
            },
        }
    BUILD.mkdir(parents=True, exist_ok=True)
    write_json(BUILD / "data.json", data)
    from PIL import Image

    output = BUILD / "private-images"
    output.mkdir(exist_ok=True)
    provenance = {}
    with ExitStack() as stack:
        source = source_reader(celeba, stack)
        archives = load_archives(kaggle, stack)
        verify_generation_records(requests, scores, archives)
        for name, (sid, variants) in CASES.items():
            filename = requests[sid]["filename"]
            jpg = source(filename).getvalue()
            source_png = output / f"{name}-source.png"
            center_crop_512(BytesIO(jpg)).save(source_png)
            record = {"source": {"filename": filename, "sha256": sha256(jpg).hexdigest(),
                                 "png_sha256": sha256(source_png.read_bytes()).hexdigest()}, "edits": {}}
            for key, method, condition in variants:
                png = read_edit(archives, method, condition, sid)
                with Image.open(BytesIO(png)) as image:
                    if image.format != "PNG" or image.size != (512, 512):
                        raise ValueError(f"Unexpected image format or size for {name}/{key}")
                (output / f"{name}-{key}.png").write_bytes(png)
                record["edits"][key] = {
                    "archive": TEST_ARCHIVES[method][0], "member": member_path(method, condition, sid),
                    "sha256": sha256(png).hexdigest(),
                }
            provenance[name] = {**data["cases"][name], **record}

        for name, key, method in (("mustache", "atc", "original"), ("glasses", "atc", "direction_specific")):
            sid = CASES[name][0]
            if (output / f"{name}-{key}.png").read_bytes() != read_edit(archives, method, OFF, sid):
                raise ValueError(f"Archived output parity no longer holds for {name}")
    write_json(BUILD / "private-assets.json", provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--celeba", type=Path, required=True, help="Authorized aligned CelebA ZIP or extracted JPEG directory")
    parser.add_argument("--kaggle", type=Path, default=ROOT / "kaggle_output")
    args = parser.parse_args()
    prepare(args.celeba, args.kaggle)
