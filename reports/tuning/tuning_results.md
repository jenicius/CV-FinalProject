# ChordEdit transport tuning results

All methods used the same retrained CelebA attribute head, frozen CLIP encoder and ArcFace evaluator. Scores for Original ChordEdit come from reevaluating its archived images.

## Selection on 80 validation requests

The six parameter pairs combine λ in {0.5, 0.7, 1.0} and τ in {0.65, 0.75}. The global configuration uses all 80 requests. Each direction-specific configuration uses 10 requests.

| Policy or direction | λ | τ |
|---|---:|---:|
| Global | 1.00 | 0.75 |
| Eyeglasses/add | 1.00 | 0.65 |
| Eyeglasses/remove | 0.50 | 0.65 |
| Hair_Color/black_to_blond | 1.00 | 0.75 |
| Hair_Color/brown_to_blond | 1.00 | 0.75 |
| Mustache/add | 1.00 | 0.65 |
| Mustache/remove | 1.00 | 0.65 |
| Smiling/add | 1.00 | 0.65 |
| Smiling/remove | 1.00 | 0.75 |

## Held-out test

| Method | Refinement | Attribute successes | ArcFace cosine (valid pairs) | Pipeline seconds |
|---|---|---:|---:|---:|
| Original ChordEdit | Off | 57/120 (47.5%) | 0.646 (120/120) | 2.819 |
| Original ChordEdit | On | 74/120 (61.7%) | 0.309 (119/120) | 3.154 |
| Global tuned | Off | 57/120 (47.5%) | 0.646 (120/120) | 2.572 |
| Global tuned | On | 74/120 (61.7%) | 0.309 (119/120) | 2.852 |
| Direction-specific tuned | Off | 56/120 (46.7%) | 0.727 (120/120) | 2.558 |
| Direction-specific tuned | On | 74/120 (61.7%) | 0.339 (120/120) | 2.863 |

Timing excludes file writing and scoring. Original and tuned runtimes were recorded in separate Kaggle jobs.
The global policy uses the original default. Its replayed PNGs match 240/240 archived PNGs byte for byte.

## Paired comparison with Original ChordEdit

| Refinement | Requests gained | Requests lost | ArcFace change on common valid pairs |
|---|---:|---:|---:|
| Off | 3 | 4 | +0.081 (n=120) |
| On | 3 | 3 | +0.029 (n=119) |

## Results by direction

| Direction | Method | Refinement | Attribute successes | ArcFace cosine (valid pairs) |
|---|---|---|---:|---:|
| Eyeglasses/add | Original ChordEdit | Off | 14/15 | 0.632 (15/15) |
| Eyeglasses/add | Original ChordEdit | On | 14/15 | 0.286 (15/15) |
| Eyeglasses/add | Global tuned | Off | 14/15 | 0.632 (15/15) |
| Eyeglasses/add | Global tuned | On | 14/15 | 0.286 (15/15) |
| Eyeglasses/add | Direction-specific tuned | Off | 13/15 | 0.757 (15/15) |
| Eyeglasses/add | Direction-specific tuned | On | 14/15 | 0.299 (15/15) |
| Eyeglasses/remove | Original ChordEdit | Off | 0/15 | 0.667 (15/15) |
| Eyeglasses/remove | Original ChordEdit | On | 0/15 | 0.300 (15/15) |
| Eyeglasses/remove | Global tuned | Off | 0/15 | 0.667 (15/15) |
| Eyeglasses/remove | Global tuned | On | 0/15 | 0.300 (15/15) |
| Eyeglasses/remove | Direction-specific tuned | Off | 0/15 | 0.930 (15/15) |
| Eyeglasses/remove | Direction-specific tuned | On | 0/15 | 0.443 (15/15) |
| Hair_Color/black_to_blond | Original ChordEdit | Off | 0/15 | 0.613 (15/15) |
| Hair_Color/black_to_blond | Original ChordEdit | On | 5/15 | 0.282 (15/15) |
| Hair_Color/black_to_blond | Global tuned | Off | 0/15 | 0.613 (15/15) |
| Hair_Color/black_to_blond | Global tuned | On | 5/15 | 0.282 (15/15) |
| Hair_Color/black_to_blond | Direction-specific tuned | Off | 0/15 | 0.613 (15/15) |
| Hair_Color/black_to_blond | Direction-specific tuned | On | 5/15 | 0.282 (15/15) |
| Hair_Color/brown_to_blond | Original ChordEdit | Off | 6/15 | 0.690 (15/15) |
| Hair_Color/brown_to_blond | Original ChordEdit | On | 8/15 | 0.330 (15/15) |
| Hair_Color/brown_to_blond | Global tuned | Off | 6/15 | 0.690 (15/15) |
| Hair_Color/brown_to_blond | Global tuned | On | 8/15 | 0.330 (15/15) |
| Hair_Color/brown_to_blond | Direction-specific tuned | Off | 6/15 | 0.690 (15/15) |
| Hair_Color/brown_to_blond | Direction-specific tuned | On | 8/15 | 0.330 (15/15) |
| Mustache/add | Original ChordEdit | Off | 13/15 | 0.741 (15/15) |
| Mustache/add | Original ChordEdit | On | 13/15 | 0.362 (14/15) |
| Mustache/add | Global tuned | Off | 13/15 | 0.741 (15/15) |
| Mustache/add | Global tuned | On | 13/15 | 0.362 (14/15) |
| Mustache/add | Direction-specific tuned | Off | 12/15 | 0.809 (15/15) |
| Mustache/add | Direction-specific tuned | On | 13/15 | 0.380 (15/15) |
| Mustache/remove | Original ChordEdit | Off | 3/15 | 0.741 (15/15) |
| Mustache/remove | Original ChordEdit | On | 9/15 | 0.424 (15/15) |
| Mustache/remove | Global tuned | Off | 3/15 | 0.741 (15/15) |
| Mustache/remove | Global tuned | On | 9/15 | 0.424 (15/15) |
| Mustache/remove | Direction-specific tuned | Off | 3/15 | 0.832 (15/15) |
| Mustache/remove | Direction-specific tuned | On | 9/15 | 0.451 (15/15) |
| Smiling/add | Original ChordEdit | Off | 14/15 | 0.516 (15/15) |
| Smiling/add | Original ChordEdit | On | 15/15 | 0.213 (15/15) |
| Smiling/add | Global tuned | Off | 14/15 | 0.516 (15/15) |
| Smiling/add | Global tuned | On | 15/15 | 0.213 (15/15) |
| Smiling/add | Direction-specific tuned | Off | 15/15 | 0.620 (15/15) |
| Smiling/add | Direction-specific tuned | On | 15/15 | 0.249 (15/15) |
| Smiling/remove | Original ChordEdit | Off | 7/15 | 0.570 (15/15) |
| Smiling/remove | Original ChordEdit | On | 10/15 | 0.282 (15/15) |
| Smiling/remove | Global tuned | Off | 7/15 | 0.570 (15/15) |
| Smiling/remove | Global tuned | On | 10/15 | 0.282 (15/15) |
| Smiling/remove | Direction-specific tuned | Off | 7/15 | 0.570 (15/15) |
| Smiling/remove | Direction-specific tuned | On | 10/15 | 0.282 (15/15) |

## Examples to review

The following request IDs identify outputs in both test archives. The attribute decisions are automatic.

- **Attribute gained.** test_mustache_remove_197504 with no_refinement. Its ArcFace cosine was 0.737 for the original policy and 0.815 for direction-specific tuning.
- **Attribute lost.** test_eyeglasses_add_200193 with no_refinement. Its ArcFace cosine was 0.694 for the original policy and 0.862 for direction-specific tuning.
- **Glasses removal still failed.** test_eyeglasses_remove_189717 with no_refinement. Its ArcFace cosine was 0.837 for the original policy and 0.973 for direction-specific tuning.

Evaluator ID: c8b362421ff4b492f71ae98186a0eddb96a7ea8116f0b024a4a44c8c88572424
