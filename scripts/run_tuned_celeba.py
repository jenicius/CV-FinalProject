"""Apply a validation-selected fixed transport pair to both refinement conditions."""
import argparse
from pathlib import Path

from transport_common import OBJECTIVE, PROMPTS, SEED, direction_name, grid_pairs, identifier, read_json
from transport_inference import inference_arguments, run


def selected_actions(config, mode):
    if config["schema_version"] != 1 or config["objective"] != OBJECTIVE or config["seed"] != SEED:
        raise ValueError("Unsupported tuned transport configuration")
    directions = config["direction_specific"]
    if set(directions) != {"/".join(key) for key in PROMPTS}:
        raise ValueError("Expected eight direction-specific configurations")
    allowed = grid_pairs()
    for choice in [config["global"], *directions.values()]:
        if (choice["lambda"], choice["tau"]) not in allowed:
            raise ValueError(f"Selected pair is outside the experiment grid: {choice}")

    def pairs_for(row):
        choice = config["global"] if mode == "global" else directions[direction_name(row)]
        return [(choice["lambda"], choice["tau"])]

    return pairs_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inference_arguments(parser)
    parser.add_argument("--config", type=Path, required=True, help="Output of select_tuned_transport.py")
    parser.add_argument("--mode", choices=["global", "direction_specific"], required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    run(args, args.mode, selected_actions(config, args.mode), identifier(config))


if __name__ == "__main__":
    main()
