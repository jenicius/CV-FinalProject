"""Generate paired ChordEdit candidates for the controller's training manifest."""
from __future__ import annotations

import argparse

from controller_data import load_requests, validate_balanced_split
from controller_inference import add_run_arguments, run_edits
from path_config import load_project_paths
from prepare_celeba_manifests import parse_partition_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    args = parser.parse_args()
    paths = load_project_paths(args.paths_config)
    manifest_path = args.manifest or paths.output_dir / "manifests" / "controller_train.jsonl"
    requests = load_requests(manifest_path)
    partitions = parse_partition_file(paths.celeba.partition_file)
    validate_balanced_split(requests, partitions, "train", 0, 50)
    run_edits(args, paths, requests)


if __name__ == "__main__":
    main()
