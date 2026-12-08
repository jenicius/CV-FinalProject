"""Assemble the local evidence panel and record its request-level provenance."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

from paper_results import AUDIT_METHODS, OFF, ON, PAPER, load_scores
from prepare_blinded_audit import TEST_ARCHIVES, source_reader
from transport_common import CONDITIONS, REPO_ROOT, file_digest, read_json, write_json
from transport_evaluator import center_crop_512

CASES = (
    ("a", "Mustache addition: refinement trade-off", "test_mustache_add_201246",
     (("Original | off", "original", OFF), ("Original | on", "original", ON))),
    ("b", "Eyeglasses removal: frames remain", "test_eyeglasses_remove_201339",
     (("Direction-specific | off", "direction_specific", OFF), ("ATC | off", "adaptive", OFF))),
    ("c", "Mustache addition: stronger target edit", "test_mustache_add_200150",
     (("Direction-specific | off", "direction_specific", OFF), ("ATC | off", "adaptive", OFF))),
    ("d", "Smile addition: smaller expression change", "test_smiling_add_183361",
     (("Direction-specific | off", "direction_specific", OFF), ("ATC | off", "adaptive", OFF))),
)


def member_path(method, condition, sid):
    return f"{TEST_ARCHIVES[method][1]}/{condition}/{sid}.png"


def read_edit(archives, method, condition, sid):
    archive = TEST_ARCHIVES[method][0]
    return archives[archive].read(member_path(method, condition, sid))


def load_archives(root, stack):
    records = read_json(REPO_ROOT / "docs/chordedit_recovery_checksums.json")["archives"]
    result = {}
    for filename in sorted({value[0] for value in TEST_ARCHIVES.values()}):
        path = root / filename
        if file_digest(path) != records[filename]["sha256"]:
            raise ValueError(f"Archive hash differs from verified recovery: {filename}")
        result[filename] = stack.enter_context(ZipFile(path))
    return result


def case_record(request, source_data, scores, archives, ratings):
    sid = request["sample_id"]
    edits = {}
    for method in TEST_ARCHIVES:
        measured = "original" if method == "global" else method
        edits[method] = {}
        for condition in CONDITIONS:
            data = read_edit(archives, method, condition, sid)
            row = scores[measured][sid, condition]
            human = ratings.get((sid, method, condition))
            edits[method][condition] = {
                "archive": TEST_ARCHIVES[method][0], "member": member_path(method, condition, sid),
                "sha256": sha256(data).hexdigest(),
                "action": [row["lambda"], row["tau"]],
                "automatic": {field: row[field] for field in ("attribute_success", "probability", "threshold",
                                                              "target_attribute", "arcface_cosine_sim")},
                "human": None if human is None else {key: human[key] for key in
                    ("rater_1", "rater_2", "adjudicator", "final")},
            }
    return {
        "sample_id": sid, "edit_direction": [request["attribute"], request["direction"]],
        "source_prompt": request["source_prompt"], "target_prompt": request["target_prompt"],
        "seed": 42, "source_file": request["filename"],
        "source_sha256": sha256(source_data).hexdigest(), "edits": edits,
    }


def combined_panel(cases):
    cell, gap, gutter = 248, 8, 24
    group_width = cell * 3 + gap * 2
    group_height = cell + 72
    panel = Image.new("RGB", (group_width * 2 + gutter, group_height * 2 + gap), "white")
    draw = ImageDraw.Draw(panel)
    heading = ImageFont.load_default(size=28)
    font = ImageFont.load_default(size=23)
    for index, (letter, title, columns) in enumerate(cases):
        x0 = (index % 2) * (group_width + gutter)
        y0 = (index // 2) * (group_height + gap)
        draw.text((x0, y0), f"({letter}) {title}", font=heading, fill="#162635")
        for column, (title, img) in enumerate(columns):
            x = x0 + column * (cell + gap)
            panel.paste(img.resize((cell, cell), Image.Resampling.LANCZOS), (x, y0 + 34))
            draw.text((x + cell / 2, y0 + cell + 48), title, font=font, anchor="mm", fill="#162635")
    return panel


def compare_archive_pairs(requests, archives):
    """Count SHA-256 matches on both conditions across the complete held-out set."""
    counts = Counter()
    for sid in requests:
        for condition in CONDITIONS:
            hashes = {m: sha256(read_edit(archives, m, condition, sid)).digest() for m in TEST_ARCHIVES}
            for a, b in combinations(hashes, 2):
                counts[a, b, condition] += hashes[a] == hashes[b]
    return [{"methods": [a, b], "condition": c, "byte_identical": count, "n": len(requests)}
            for (a, b, c), count in counts.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--celeba", type=Path, required=True, help="Aligned CelebA ZIP or extracted JPEG directory")
    parser.add_argument("--kaggle", type=Path, default=REPO_ROOT / "kaggle_output")
    parser.add_argument("--ratings", type=Path, help="Optional local reconciled audit JSON")
    args = parser.parse_args()
    requests, scores = load_scores()
    ratings = {(row["sample_id"], row["method"], row["refinement_condition"]): row
               for row in read_json(args.ratings).values()} if args.ratings else {}
    cases, provenance = [], []
    with ExitStack() as stack:
        source = source_reader(args.celeba, stack)
        archives = load_archives(args.kaggle, stack)
        for letter, title, sid, variants in CASES:
            request = requests[sid]
            source_data = source(request["filename"]).getvalue()
            columns = [("Source", center_crop_512(BytesIO(source_data)))]
            for name, method, condition in variants:
                with Image.open(BytesIO(read_edit(archives, method, condition, sid))) as img:
                    if img.format != "PNG" or img.size != (512, 512):
                        raise ValueError(f"Unexpected image in {method}/{condition}/{sid}")
                    columns.append((name, img.convert("RGB")))
            cases.append((letter, title, columns))
            record = case_record(request, source_data, scores, archives, ratings)
            record["panel"] = letter
            record["displayed_outputs"] = [list(variant) for variant in variants]
            provenance.append(record)
        parity = compare_archive_pairs(requests, archives)

    # Both destinations are Git-ignored. The provenance may contain private judgments.
    figures = PAPER / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    combined_panel(cases).save(figures / "qualitative_examples.png")
    local_records = REPO_ROOT / "outputs/chordedit_audit/paper"
    local_records.mkdir(parents=True, exist_ok=True)
    write_json(local_records / "qualitative_provenance.json", {
        "celeba": str(args.celeba), "archive_root": str(args.kaggle), "cases": provenance,
        "archive_output_parity": parity,
    })


if __name__ == "__main__":
    main()
