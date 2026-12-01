"""Controller-specific checks for its training and validation inputs."""
from collections import Counter

from prepare_celeba_manifests import PROMPTS
from transport_common import DIRECTIONS, direction, read_rows, utility_matrix


def validate_balanced_split(rows, partitions, split, partition_id, per_direction):
    if Counter(map(direction, rows)) != Counter(dict.fromkeys(DIRECTIONS, per_direction)):
        raise ValueError(f"Expected {per_direction} requests per direction in the {split} manifest")
    filenames = {row["filename"] for row in rows}
    if len(filenames) != len(rows):
        raise ValueError(f"The {split} manifest contains duplicate source filenames")
    for row in rows:
        if row["split"] != split or partitions.get(row["filename"]) != partition_id:
            raise ValueError(f"{row['filename']} must be in official CelebA {split} partition {partition_id}")
        if (row["source_prompt"], row["target_prompt"]) != PROMPTS[direction(row)]:
            raise ValueError(f"Unexpected prompt template for {row['sample_id']}")


def load_utilities(path, requests):
    if not path.is_file():
        raise FileNotFoundError(f"Missing shared scorer utilities at {path}. Score candidates with the recovered evaluator first.")
    return utility_matrix(requests, read_rows(path))
