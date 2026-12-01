"""Generate paired ChordEdit candidates from a CelebA request manifest."""
import argparse

from transport_common import VALIDATION, grid_pairs, identifier
from transport_inference import inference_arguments, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inference_arguments(parser, VALIDATION)
    args = parser.parse_args()
    pairs = grid_pairs()
    run(args, "grid", lambda row: pairs, identifier(pairs))


if __name__ == "__main__":
    main()
