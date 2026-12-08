"""Assemble the local evidence panels and record request-level provenance."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

from paper_results import AUDIT_METHODS, OFF, ON, PAPER, load_scores
from prepare_blinded_audit import TEST_ARCHIVES, source_reader
from transport_common import CONDITIONS, REPO_ROOT, direction_name, file_digest, read_json, write_json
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


def refinement(method, label):
    return tuple((f"{label} | {name}", method, condition)
                 for name, condition in (("off", OFF), ("on", ON)))


def policies(condition, name):
    return tuple((f"{label} | {name}", method, condition)
                 for label, method in zip(("Original", "Direction-specific", "ATC"), AUDIT_METHODS))


def gallery_comparison(variants):
    methods = {method for _, method, _ in variants}
    conditions = {condition for _, _, condition in variants}
    if len(variants) == 2 and len(methods) == 1 and conditions == CONDITIONS.keys():
        return "Refinement comparison", variants[0][0].split(" | ")[0]
    if len(variants) == 3 and methods == set(AUDIT_METHODS) and len(conditions) == 1:
        return "Policy comparison", f"refinement {'on' if ON in conditions else 'off'}"
    raise ValueError("Expected a fixed-policy or fixed-refinement gallery comparison")


# Each group contains two previously undisplayed requests for each of two directions.
GALLERY = {
    "hair": (
        ("Black to blond", "test_hair_color_black_to_blond_183451", refinement("original", "Original"),
         "Refinement smooths bright facial contours, increases hair lightening, and changes facial appearance."),
        ("Black to blond", "test_hair_color_black_to_blond_198160", refinement("original", "Original"),
         "The hair remains predominantly dark despite warmer highlights. The audit and classifier disagree."),
        ("Brown to blond", "test_hair_color_brown_to_blond_191662", refinement("adaptive", "ATC"),
         "Both produce visibly lighter hair; the refined edit smooths bright facial contours and changes the face."),
        ("Brown to blond", "test_hair_color_brown_to_blond_185763", refinement("direction_specific", "Direction-specific"),
         "The refined face is smoother, but most hair still looks brown. The audit and classifier disagree."),
    ),
    "smile": (
        ("Add smile", "test_smiling_add_199657", refinement("original", "Original"),
         "The smile is visible in both edits. Refinement reduces bright distortions around the eyes and teeth."),
        ("Add smile", "test_smiling_add_197750", policies(OFF, "off"),
         "All three edits introduce a smile but retain visible distortions. Direction-specific and ATC match byte for byte."),
        ("Remove smile", "test_smiling_remove_192999", refinement("original", "Original"),
         "Both pass the classifier. The off image has a distorted mouth; the on image shows a visibly more neutral expression."),
        ("Remove smile", "test_smiling_remove_184461", refinement("direction_specific", "Direction-specific"),
         "Refinement weakens the visible grin. The remaining expression is borderline and the audit and classifier disagree."),
    ),
    "eyeglasses": (
        ("Add eyeglasses", "test_eyeglasses_add_202373", refinement("direction_specific", "Direction-specific"),
         "Refinement replaces a distorted eye region with a visible eyeglass frame and changes the face."),
        ("Add eyeglasses", "test_eyeglasses_add_191373", policies(ON, "on"),
         "All three refined edits add visible frames. Direction-specific and ATC match byte for byte."),
        ("Remove eyeglasses", "test_eyeglasses_remove_201082", policies(OFF, "off"),
         "All three preserve visible eyeglasses. Matching direction-specific and ATC outputs reduce the strongest contour artifacts."),
        ("Remove eyeglasses", "test_eyeglasses_remove_189717", refinement("direction_specific", "Direction-specific"),
         "Dark lenses remain in both images even as refinement smooths the face and ArcFace similarity drops."),
    ),
    "mustache": (
        ("Add mustache", "test_mustache_add_198278", policies(ON, "on"),
         "ATC adds a distinct mustache where direction-specific tuning does not; ATC matches the original default."),
        ("Add mustache", "test_mustache_add_191647", policies(ON, "on"),
         "Direction-specific tuning adds more prominent facial hair than ATC, with an unintended beard as well as a mustache."),
        ("Remove mustache", "test_mustache_remove_202167", policies(OFF, "off"),
         "ATC weakens the bright upper-lip distortion and passes the classifier, but a trace of facial hair remains."),
        ("Remove mustache", "test_mustache_remove_196782", policies(OFF, "off"),
         "All outputs visibly retain upper-lip hair despite comparatively high ArcFace similarity."),
    ),
}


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


def verify_generation_records(requests, scores, archives):
    """Match archived generation journals to the held-out manifest and scores."""
    request_fields = ("filename", "attribute", "direction", "source_prompt", "target_prompt")
    expected = {(sid, condition) for sid in requests for condition in CONDITIONS}
    for method, (archive, prefix) in TEST_ARCHIVES.items():
        records = [json.loads(line) for line in archives[archive].read(f"{prefix}/results.jsonl").splitlines()]
        by_key = {(row["sample_id"], row["refinement_condition"]): row for row in records}
        if len(records) != len(expected) or by_key.keys() != expected:
            raise ValueError(f"Incomplete archive journal for {method}")
        measured = "original" if method == "global" else method
        for (sid, condition), row in by_key.items():
            score = scores[measured][sid, condition]
            relative = row.get("output_relative_path") or "/".join(PurePosixPath(row["output_image_path"]).parts[-2:])
            if (row["seed"] != score["seed"] or row["cleanup"] != CONDITIONS[condition]
                    or row["status"] != "success"
                    or any(row[field] != requests[sid][field] for field in request_fields)
                    or row["edit_config"] != score["edit_config"]
                    or f"{prefix}/{relative}" != member_path(method, condition, sid)):
                raise ValueError(f"Mismatched generation record for {method}/{condition}/{sid}")


def case_record(request, source_data, scores, archives, ratings, *, legacy=False):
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
            }
            if legacy:
                edits[method][condition]["human"] = None if human is None else {
                    key: human[key] for key in ("rater_1", "rater_2", "adjudicator", "final")}
            else:
                edits[method][condition]["human_adjudicated"] = None if human is None else human["final"]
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


def gallery_panel(cases):
    side, gap, stride = 288, 11, 340
    width = side * 4 + gap * 3
    panel = Image.new("RGB", (width, stride * len(cases)), "white")
    draw = ImageDraw.Draw(panel)
    heading = ImageFont.load_default(size=24)
    font = ImageFont.load_default(size=21)
    for index, (letter, title, columns) in enumerate(cases):
        y = index * stride
        draw.text((1, y + 1), f"({letter}) {title}", font=heading, fill="#162635")
        x = (width - (len(columns) * side + (len(columns) - 1) * gap)) // 2
        for name, img in columns:
            panel.paste(img.resize((side, side), Image.Resampling.LANCZOS), (x, y + 28))
            draw.text((x + side / 2, y + 326), name, font=font, anchor="mm", fill="#162635")
            x += side + gap
    return panel


def prepare_case(letter, title, request, variants, source, scores, archives, ratings, *, legacy=False):
    source_data = source(request["filename"]).getvalue()
    columns = [("Source", center_crop_512(BytesIO(source_data)))]
    for name, method, condition in variants:
        data = read_edit(archives, method, condition, request["sample_id"])
        with Image.open(BytesIO(data)) as img:
            if img.format != "PNG" or img.size != (512, 512):
                raise ValueError(f"Unexpected image for {method}/{condition}/{request['sample_id']}")
            columns.append((name, img.convert("RGB")))
    record = case_record(request, source_data, scores, archives, ratings, legacy=legacy)
    record["panel"] = letter
    record["displayed_outputs"] = [list(variant) for variant in variants]
    return (letter, title, columns), record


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
    cases, provenance, gallery_records = [], [], []
    figures = PAPER / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    gallery_ids = [sid for group in GALLERY.values() for _, sid, _, _ in group]
    if (len(gallery_ids) != len(set(gallery_ids)) or set(gallery_ids) & {case[2] for case in CASES}
            or Counter(direction_name(requests[sid]) for sid in gallery_ids)
            != {direction_name(r): 2 for r in requests.values()}):
        raise ValueError("Expected two new gallery cases per edit direction")
    with ExitStack() as stack:
        source = source_reader(args.celeba, stack)
        archives = load_archives(args.kaggle, stack)
        verify_generation_records(requests, scores, archives)
        for letter, title, sid, variants in CASES:
            case, record = prepare_case(letter, title, requests[sid], variants, source, scores, archives, ratings,
                                        legacy=True)
            cases.append(case)
            provenance.append(record)
        for name, specs in GALLERY.items():
            panels = []
            for letter, (title, sid, variants, observation) in zip("abcd", specs):
                comparison, fixed = gallery_comparison(variants)
                heading = f"{title}  |  {comparison} ({fixed})"
                panel, record = prepare_case(letter, heading, requests[sid], variants, source, scores, archives, ratings)
                record.update(group=name, comparison=comparison, held_fixed=fixed, rationale=observation)
                panels.append(panel)
                gallery_records.append(record)
            gallery_panel(panels).save(figures / f"qualitative_gallery_{name}.png")
        parity = compare_archive_pairs(requests, archives)

    # Both destinations are Git-ignored. The provenance may contain private judgments.
    combined_panel(cases).save(figures / "qualitative_examples.png")
    local_records = REPO_ROOT / "outputs/chordedit_audit/paper"
    local_records.mkdir(parents=True, exist_ok=True)
    write_json(local_records / "qualitative_provenance.json", {
        "celeba": str(args.celeba), "archive_root": str(args.kaggle), "cases": provenance,
        "archive_output_parity": parity,
    })
    write_json(local_records / "qualitative_gallery_provenance.json", {
        "celeba": str(args.celeba), "archive_root": str(args.kaggle), "cases": gallery_records,
    })


if __name__ == "__main__":
    main()
