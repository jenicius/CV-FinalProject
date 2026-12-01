"""Apply a trained controller to a CelebA manifest with both refinement conditions."""
from __future__ import annotations

import argparse
from pathlib import Path

from controller_inference import add_run_arguments, run_edits
from path_config import load_project_paths
from transport_common import file_digest, manifest_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser, manifest_required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained controller.pt")
    parser.add_argument("--clip-dir", type=Path, required=True, help="The local CLIP snapshot used in training")
    args = parser.parse_args()
    requests = manifest_rows(args.manifest, single_split=False)
    path = args.checkpoint.resolve()
    checkpoint = {
        "controller_checkpoint": str(path),
        "controller_checkpoint_sha256": file_digest(path),
    }

    def predictor_factory(device):
        from controller_model import make_predictor

        return make_predictor(path, args.clip_dir, device)

    paths = load_project_paths(args.paths_config)
    run_edits(args, paths, requests, predictor_factory=predictor_factory, checkpoint=checkpoint)


if __name__ == "__main__":
    main()
