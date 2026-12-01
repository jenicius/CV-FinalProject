"""Select the controller's 400 official CelebA training portraits."""
from __future__ import annotations

import argparse
from pathlib import Path

from controller_data import validate_balanced_split
from path_config import DEFAULT_PATHS_CONFIG, load_project_paths, validate_celeba_paths
from prepare_celeba_manifests import build_split_manifest, parse_attributes_file, parse_partition_file
from transport_common import SEED, write_json


def select_training_requests(celeba):
    partitions = parse_partition_file(celeba.partition_file)
    attributes = parse_attributes_file(celeba.attributes_file, include_all=True)
    rows = build_split_manifest(
        split_name="train",
        split_id=0,
        target_per_family=100,
        images_dir=celeba.images_dir,
        partitions=partitions,
        attributes=attributes,
        global_used_filenames=set(),
        seed=SEED,
    )
    validate_balanced_split(rows, partitions, "train", 0, 50)
    for row in rows:
        row["source_labels"] = attributes[row["filename"]]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths-config", type=Path, default=DEFAULT_PATHS_CONFIG)
    args = parser.parse_args()
    paths = load_project_paths(args.paths_config)
    validate_celeba_paths(paths)
    destination = paths.output_dir / "manifests" / "controller_train.jsonl"
    rows = select_training_requests(paths.celeba)
    write_json(destination, rows, lines=True)
    print(f"Wrote {len(rows)} training requests to {destination}")


if __name__ == "__main__":
    main()
