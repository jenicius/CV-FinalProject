"""Freeze and package the revised CS412 proposal's blinded audit."""
from __future__ import annotations

import argparse
import csv
import hmac
import io
import json
import os
import secrets
import shutil
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from prepare_celeba_manifests import parse_partition_file
from transport_common import (
    CONDITIONS, DIRECTIONS, IMAGE_SIZE, REPO_ROOT, direction, direction_name,
    file_digest, identifier, manifest_rows, read_json, write_json,
)
from transport_evaluator import center_crop_512

TEST = REPO_ROOT / "manifests/test.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "outputs/chordedit_audit"
METHODS = ("original", "direction_specific", "adaptive")
TEST_ARCHIVES = {
    "original": ("baseline_outputs.zip", "outputs/baseline/test"),
    "global": ("tuning_test_images.zip", "global"),
    "direction_specific": ("tuning_test_images.zip", "direction_specific"),
    "adaptive": ("controller_test_images.zip", "outputs/transport/adaptive/test"),
}
FIELDS = {
    "attribute_correctness": ("yes", "no"),
    "apparent_identity": ("retained", "changed", "uncertain"),
    "artifacts": ("none", "minor", "severe"),
}
RESULT_FIELDS = ("packet_id", "item_id", *FIELDS)
SAMPLING_SEED = 42


def make_plan(manifest, partition_file):
    rows = manifest_rows(manifest)
    counts = Counter(direction(row) for row in rows)
    if counts != {key: 15 for key in DIRECTIONS} or len({r["filename"] for r in rows}) != 120:
        raise ValueError("Expected 120 unique requests with 15 in each committed test direction")
    partitions = parse_partition_file(partition_file)
    if any(r["split"] != "test" or partitions.get(r["filename"]) != 2 for r in rows):
        raise ValueError("Every request must belong to the official CelebA test partition")
    selected = []
    for key in sorted(counts):
        candidates = [r for r in rows if direction(r) == key]
        candidates.sort(key=lambda r: sha256(f'{SAMPLING_SEED}:{r["sample_id"]}'.encode()).digest())
        selected.extend(candidates[:3])
    return {
        "protocol": "CV_Revised_Proposal.pdf, section 6.2",
        "sampling": "First three IDs per direction sorted by SHA-256 of ASCII 42:<sample_id>",
        "manifest_id": identifier(rows),
        "partition_sha256": file_digest(partition_file),
        "requests": selected,
    }


def freeze(args):
    plan = make_plan(args.manifest, args.partition)
    private = args.output / "private"
    private.mkdir(parents=True, exist_ok=True)
    path = private / "selection.json"
    if path.exists():
        if read_json(path) != plan:
            raise ValueError(f"Frozen selection differs at {path}; use a fresh output directory")
    else:
        with path.open("x", encoding="utf-8") as file:
            json.dump(plan, file, indent=2)
            file.write("\n")
    print(f"Frozen {len(plan['requests'])} requests before image inspection: {path}")


def opaque(key, *parts):
    return hmac.new(key, "\0".join(parts).encode(), "sha256").hexdigest()[:24]


def source_reader(path, stack):
    if path.is_dir():
        return lambda name: io.BytesIO((path / name).read_bytes())
    archive = stack.enter_context(ZipFile(path))
    members = {}
    for info in archive.infolist():
        if not info.is_dir() and Path(info.filename).suffix.lower() == ".jpg":
            name = Path(info.filename).name
            if name in members:
                raise ValueError(f"Duplicate source filename {name} in {path}")
            members[name] = info
    return lambda name: io.BytesIO(archive.read(members[name]))


def clean_png(data, target):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"Invalid edit image for {target.name}")
        pixels = image.convert("RGB")
        pixels.info.clear()
        pixels.save(target, format="PNG")


def write_packet(folder, packet_id, public_items, images):
    template = Path(__file__).with_name("blinded_audit_form.html").read_text(encoding="utf-8")
    (folder / "images").mkdir(parents=True)
    for name in {item[k] for item in public_items for k in ("source", "edit")}:
        shutil.copyfile(images / name, folder / "images" / name)
    data = json.dumps({"packet_id": packet_id, "items": public_items}).replace("<", "\\u003c")
    (folder / "index.html").write_text(template.replace("__PACKET_DATA__", data), encoding="utf-8")


def build(args):
    private = args.output / "private"
    plan = read_json(private / "selection.json")
    if plan != make_plan(args.manifest, args.partition):
        raise ValueError("Current manifest or partition differs from the frozen selection")
    verify = read_json(args.output / "recovery_inventory.json")
    if verify["test_manifest_id"] != plan["manifest_id"]:
        raise ValueError("Recovery inventory was produced with a different test manifest")
    bundles = args.output / "rating_packets"
    if bundles.exists():
        raise FileExistsError(f"Rating packets already exist at {bundles}")

    keypath = private / "blinding_key.txt"
    if not keypath.exists():
        with keypath.open("x", encoding="ascii") as file:
            file.write(secrets.token_hex(32) + "\n")
    key = bytes.fromhex(keypath.read_text(encoding="ascii").strip())
    if len(key) != 32:
        raise ValueError("Expected a 32-byte private key")
    items = {}
    sources = {}
    with TemporaryDirectory(dir=args.output) as scratch, ExitStack() as stack:
        scratch = Path(scratch)
        images = scratch / "images"
        images.mkdir()
        archives = {}
        for filename in {TEST_ARCHIVES[method][0] for method in METHODS}:
            archive_path = args.kaggle / filename
            if file_digest(archive_path) != verify["archives"][filename]["sha256"]:
                raise ValueError(f"{filename} changed since verification")
            archives[filename] = stack.enter_context(ZipFile(archive_path))
        source = source_reader(args.celeba, stack)
        for request in plan["requests"]:
            sid = request["sample_id"]
            source_name = opaque(key, "source", sid) + ".png"
            original = source(request["filename"])
            sources[sid] = {"file": request["filename"], "sha256": sha256(original.getvalue()).hexdigest()}
            crop = center_crop_512(original)
            crop.info.clear()
            crop.save(images / source_name, format="PNG")
            for method in METHODS:
                archive, prefix = TEST_ARCHIVES[method]
                for condition in CONDITIONS:
                    item_id = opaque(key, "item", sid, method, condition)
                    member = f"{prefix}/{condition}/{sid}.png"
                    data = archives[archive].read(member)
                    clean_png(data, images / f"{item_id}.png")
                    items[item_id] = {
                        "sample_id": sid, "direction": direction_name(request),
                        "method": method, "refinement_condition": condition,
                        "archive": archive, "member": member, "sha256": sha256(data).hexdigest(),
                        "public": {
                            "item_id": item_id, "source": source_name, "edit": f"{item_id}.png",
                            "prompt": request["target_prompt"],
                        },
                    }
        if len(items) != 144 or len(sources) != 24:
            raise ValueError("Invalid audit matrix or opaque ID collision")
        packets = {}
        for rater in ("rater_1", "rater_2"):
            order = sorted(items, key=lambda item: opaque(key, "order", rater, item))
            packet_id = opaque(key, "packet", rater, plan["manifest_id"])
            packets[rater] = {"packet_id": packet_id, "order": order}
            write_packet(scratch / "rating_packets" / rater, packet_id,
                         [items[item]["public"] for item in order], images)
        write_json(private / "decoding_key.json", {
            "manifest_id": plan["manifest_id"], "packets": packets, "items": items, "sources": sources,
        })
        os.rename(scratch / "rating_packets", bundles)
    print(f"Built two independently ordered offline packets with {len(items)} items each: {bundles}")


def read_ratings(path, packet_id, expected):
    ratings = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        if rows.fieldnames != list(RESULT_FIELDS):
            raise ValueError(f"Invalid rating columns in {path}")
        for row in rows:
            item = row["item_id"]
            if row["packet_id"] != packet_id or item not in expected or item in ratings or None in row:
                raise ValueError(f"Invalid or duplicate item {item} in {path}")
            for field, choices in FIELDS.items():
                valid = choices if field in expected[item] else ("",)
                if row[field] not in valid:
                    raise ValueError(f"Invalid {field} for item {item} in {path}")
            ratings[item] = row
    if ratings.keys() != expected.keys():
        raise ValueError(f"Missing {len(expected.keys() - ratings.keys())} ratings in {path}")
    return ratings


def adjudicate(args):
    private = args.output / "private"
    decoded = read_json(private / "decoding_key.json")
    items = decoded["items"]
    expected = {item: FIELDS for item in items}
    packets = decoded["packets"]
    first = read_ratings(args.rater_1, packets["rater_1"]["packet_id"], expected)
    second = read_ratings(args.rater_2, packets["rater_2"]["packet_id"], expected)
    disputed = {item: [field for field in FIELDS if first[item][field] != second[item][field]] for item in items}
    disputed = {item: fields for item, fields in disputed.items() if fields}
    key = bytes.fromhex((private / "blinding_key.txt").read_text(encoding="ascii").strip())
    packet_id = opaque(key, "adjudication", identifier([first, second]))
    folder = args.output / "adjudication_packet"
    if disputed and args.resolved is None:
        order = sorted(disputed, key=lambda item: opaque(key, "adjudication order", item))
        with TemporaryDirectory(dir=args.output) as scratch:
            temp_packet = Path(scratch) / "packet"
            write_packet(temp_packet, packet_id, [
                {**items[item]["public"], "disputed": disputed[item]} for item in order
            ], args.output / "rating_packets/rater_1/images")
            os.rename(temp_packet, folder)
        print(f"Prepared {len(disputed)} disputed items for blinded adjudication: {folder}")
        return
    third = read_ratings(args.resolved, packet_id, disputed) if disputed else {}
    target = private / "reconciled_ratings.json"
    with target.open("x", encoding="utf-8") as file:
        json.dump({
            item: {
                **{k: items[item][k] for k in ("sample_id", "direction", "method", "refinement_condition")},
                "rater_1": first[item], "rater_2": second[item], "adjudicator": third.get(item),
                "final": {
                    f: third[item][f] if f in disputed.get(item, ()) else first[item][f] for f in FIELDS
                },
            } for item in items
        }, file, indent=2)
        file.write("\n")
    print(f"Recorded original and reconciled ratings for {len(items)} items: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    sub = parser.add_subparsers(dest="command", required=True)
    for fn in (freeze, build, adjudicate):
        cmd = sub.add_parser(fn.__name__)
        cmd.set_defaults(run=fn)
        if fn is not adjudicate:
            cmd.add_argument("--manifest", type=Path, default=TEST)
            cmd.add_argument("--partition", required=True, type=Path)
        if fn is build:
            cmd.add_argument("--celeba", required=True, type=Path, help="Aligned image directory or ZIP")
            cmd.add_argument("--kaggle", type=Path, default=REPO_ROOT / "kaggle_output")
        if fn is adjudicate:
            cmd.add_argument("--rater-1", required=True, type=Path)
            cmd.add_argument("--rater-2", required=True, type=Path)
            cmd.add_argument("--resolved", type=Path, help="Completed adjudicator export")
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
