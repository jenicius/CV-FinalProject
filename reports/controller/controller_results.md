# ChordEdit adaptive transport controller results

All methods used the same frozen CelebA attribute head (`f8640fb7...`), frozen CLIP ViT-B/32 encoder, and ArcFace `buffalo_l` evaluator (`c8b36242...`) as [reports/tuning/tuning_results.md](../tuning/tuning_results.md).

## Controller training summary

- **Training split:** 400 official CelebA `partition=0` portraits (50 per direction, `seed=42`, manifest ID `ad1a84e0a41fd67cd63bd06554ca8ad40bf2fc2242589a3712ecd5e6099f17b1`), generating 4,800 candidate edits (0 generation failures, 8 face-detection failures, 2,400 paired utilities).
- **Validation split:** Committed 80-request validation manifest (`manifests/validation.jsonl`, 480 paired utilities from King's shared validation run).
- **Architecture:** Frozen L2-normalized CLIP ViT-B/32 image embedding (512) + 8-way direction one-hot → 2-layer MLP (`128`, `128`, ReLU, dropout `0.1`) → 6 action logits.
- **Optimization:** AdamW (`lr=1e-3`, `weight_decay=1e-4`, `batch_size=64`, soft targets `softmax(U / 0.25)`, `seed=42`, patience `10`).
- **Selected checkpoint:** Epoch **12**, best validation KL divergence **0.231018**.
- **Checkpoint SHA-256:** `709ec034c0fc513c66674a1edd806211f044d0984353fa970a23cc98b31b72aa` (`reports/controller/controller.pt`).

## Held-out test comparison (120 requests × 2 refinement conditions)

| Method | Refinement | Attribute successes | ArcFace cosine (valid pairs) | Pipeline seconds | Controller overhead |
|---|---|---:|---:|---:|---:|
| Original ChordEdit | Off | 57/120 (47.5%) | 0.646 (120/120) | 2.819 | — |
| Original ChordEdit | On | 74/120 (61.7%) | 0.309 (119/120) | 3.154 | — |
| Global tuned | Off | 57/120 (47.5%) | 0.646 (120/120) | 2.572 | — |
| Global tuned | On | 74/120 (61.7%) | 0.309 (119/120) | 2.852 | — |
| Direction-specific tuned | Off | 56/120 (46.7%) | 0.727 (120/120) | 2.558 | — |
| Direction-specific tuned | On | 74/120 (61.7%) | 0.339 (119/120) | 2.863 | — |
| **Adaptive controller** | **Off** | **58/120 (48.3%)** | **0.719 (120/120)** | **2.705** | **14.23 ms** |
| **Adaptive controller** | **On** | **73/120 (60.8%)** | **0.341 (119/120)** | **3.026** | *(shared per request)* |

- Mean held-out test utility (`transport-utility-v1`): **0.8269** (Refinement Off), **0.8081** (Refinement On), **0.8175** (paired mean).
- **Controller latency overhead:** `14.23 ms` per request (~0.5% of one ChordEdit call on Tesla T4; timed once per request for CLIP preprocessing, encoding, and MLP inference, excluding model loading and disk I/O).
- **Face detection failure (Refinement On):** 1/120 (`test_mustache_add_185571`, action `(1.0, 0.75)`), matching the 1/120 detection failure observed in Original and Global tuned.

### Key takeaways
1. **Refinement Off:** The adaptive controller achieves the **highest attribute success of all four methods** (`58/120`, `48.3%`), beating Original/Global (`57/120`) and Direction-specific tuned (`56/120`) while improving ArcFace cosine similarity by **`+0.073`** over Original (`0.719` vs. `0.646`).
2. **Refinement On:** The adaptive controller achieves the **highest ArcFace identity similarity of all four methods** (`0.341` vs. `0.309` Original and `0.339` Direction-specific), with `-1` attribute success (`73/120` vs. `74/120`) on `Mustache/remove` where it trades one borderline edit for `+0.039` higher identity preservation.
3. **Genuine per-image adaptation:** Unlike fixed policies, the learned MLP utilizes **all 6 `(λ, τ)` actions** across the 120 held-out test portraits while adding negligible (`14.23 ms`) overhead.

## Action distribution on the 120 test requests

| Action `(λ, τ)` | Requests selected | Share |
|---|---:|---:|
| `(0.50, 0.65)` | 18/120 | 15.0% |
| `(0.50, 0.75)` | 3/120 | 2.5% |
| `(0.70, 0.65)` | 3/120 | 2.5% |
| `(0.70, 0.75)` | 3/120 | 2.5% |
| `(1.00, 0.65)` | 24/120 | 20.0% |
| `(1.00, 0.75)` | 69/120 | 57.5% |

## Results by direction (Adaptive vs. Baselines)

| Direction | Method | Refinement | Attribute successes | ArcFace cosine (valid pairs) | Actions chosen (Adaptive) |
|---|---|---|---:|---:|---|
| Eyeglasses/add | Original / Global | Off | 14/15 | 0.632 (15/15) | `(1.0, 0.75):15` |
| Eyeglasses/add | Direction-specific | Off | 13/15 | 0.757 (15/15) | `(1.0, 0.65):15` |
| Eyeglasses/add | **Adaptive controller** | Off | **13/15** | **0.743 (15/15)** | `(1.0, 0.65):12, (1.0, 0.75):3` |
| Eyeglasses/add | Original / Global | On | 14/15 | 0.286 (15/15) | — |
| Eyeglasses/add | Direction-specific | On | 14/15 | 0.299 (15/15) | — |
| Eyeglasses/add | **Adaptive controller** | On | **14/15** | **0.305 (15/15)** | — |
| Eyeglasses/remove | Original / Global | Off | 0/15 | 0.667 (15/15) | `(1.0, 0.75):15` |
| Eyeglasses/remove | Direction-specific | Off | 0/15 | 0.930 (15/15) | `(0.5, 0.65):15` |
| Eyeglasses/remove | **Adaptive controller** | Off | **0/15** | **0.930 (15/15)** | `(0.5, 0.65):15` |
| Eyeglasses/remove | Original / Global | On | 0/15 | 0.300 (15/15) | — |
| Eyeglasses/remove | Direction-specific | On | 0/15 | 0.443 (15/15) | — |
| Eyeglasses/remove | **Adaptive controller** | On | **0/15** | **0.443 (15/15)** | — |
| Hair_Color/black_to_blond | Original / Global / Dir. | Off | 0/15 | 0.613 (15/15) | `(1.0, 0.75):15` |
| Hair_Color/black_to_blond | **Adaptive controller** | Off | **0/15** | **0.636 (15/15)** | `(0.5, 0.65):1, (0.7, 0.75):2, (1.0, 0.75):12` |
| Hair_Color/black_to_blond | Original / Global / Dir. | On | 5/15 | 0.282 (15/15) | — |
| Hair_Color/black_to_blond | **Adaptive controller** | On | **5/15** | **0.293 (15/15)** | — |
| Hair_Color/brown_to_blond | Original / Global / Dir. | Off | 6/15 | 0.690 (15/15) | `(1.0, 0.75):15` |
| Hair_Color/brown_to_blond | **Adaptive controller** | Off | **6/15** | **0.690 (15/15)** | `(1.0, 0.75):15` |
| Hair_Color/brown_to_blond | Original / Global / Dir. | On | 8/15 | 0.330 (15/15) | — |
| Hair_Color/brown_to_blond | **Adaptive controller** | On | **8/15** | **0.330 (15/15)** | — |
| Mustache/add | Original / Global | Off | 13/15 | 0.741 (15/15) | `(1.0, 0.75):15` |
| Mustache/add | Direction-specific | Off | 12/15 | 0.809 (15/15) | `(1.0, 0.65):15` |
| Mustache/add | **Adaptive controller** | Off | **13/15** | **0.750 (15/15)** | `(0.7, 0.65):1, (1.0, 0.75):14` |
| Mustache/add | Original / Global | On | 13/15 | 0.362 (14/15) | — |
| Mustache/add | Direction-specific | On | 13/15 | 0.380 (15/15) | — |
| Mustache/add | **Adaptive controller** | On | **13/15** | **0.365 (14/15)** | — |
| Mustache/remove | Original / Global | Off | 3/15 | 0.741 (15/15) | `(1.0, 0.75):15` |
| Mustache/remove | Direction-specific | Off | 3/15 | 0.832 (15/15) | `(1.0, 0.65):15` |
| Mustache/remove | **Adaptive controller** | Off | **5/15** | **0.811 (15/15)** | `(0.5, 0.65):2, (0.5, 0.75):3, (0.7, 0.65):1, (0.7, 0.75):1, (1.0, 0.75):8` |
| Mustache/remove | Original / Global | On | 9/15 | 0.424 (15/15) | — |
| Mustache/remove | Direction-specific | On | 9/15 | 0.451 (15/15) | — |
| Mustache/remove | **Adaptive controller** | On | **8/15** | **0.463 (15/15)** | — |
| Smiling/add | Original / Global | Off | 14/15 | 0.516 (15/15) | `(1.0, 0.75):15` |
| Smiling/add | Direction-specific | Off | 15/15 | 0.620 (15/15) | `(1.0, 0.65):15` |
| Smiling/add | **Adaptive controller** | Off | **14/15** | **0.627 (15/15)** | `(0.7, 0.65):1, (1.0, 0.65):12, (1.0, 0.75):2` |
| Smiling/add | Original / Global | On | 15/15 | 0.213 (15/15) | — |
| Smiling/add | Direction-specific | On | 15/15 | 0.249 (15/15) | — |
| Smiling/add | **Adaptive controller** | On | **15/15** | **0.251 (15/15)** | — |
| Smiling/remove | Original / Global / Dir. | Off | 7/15 | 0.570 (15/15) | `(1.0, 0.75):15` |
| Smiling/remove | **Adaptive controller** | Off | **7/15** | **0.570 (15/15)** | `(1.0, 0.75):15` |
| Smiling/remove | Original / Global / Dir. | On | 10/15 | 0.282 (15/15) | — |
| Smiling/remove | **Adaptive controller** | On | **10/15** | **0.282 (15/15)** | — |

## Examples to review

The following request IDs correspond directly to outputs in `controller_test_images.zip` and the baseline/tuning archives:

- **Input-conditioned win on `Mustache/remove`:** `test_mustache_remove_197504` (`no_refinement`) — Adaptive selected `(0.7, 0.65)` and succeeded automatically with ArcFace cosine **0.867**, improving over both Original (`0.737`, failed) and Direction-specific tuned (`0.815`, succeeded).
- **Soft-transport success on `Mustache/remove`:** `test_mustache_remove_187120` (`(0.5, 0.65)`, ArcFace **0.893**) and `test_mustache_remove_202167` (`(0.5, 0.65)`, ArcFace **0.898**) both succeeded without refinement while preserving near-0.90 identity similarity.
- **Unanimous preservation back-off on `Eyeglasses/remove`:** `test_eyeglasses_remove_189717` (`no_refinement`) — Adaptive learned to pick `(0.5, 0.65)` on all 15/15 portraits, raising ArcFace from `0.837` (Original) to **0.973** when SD-Turbo cannot remove glasses.
- **Face detection failure (Refinement On):** `test_mustache_add_185571` (`refinement`, action `(1.0, 0.75)`), tracked separately as 1/120.

Evaluator ID: `c8b362421ff4b492f71ae98186a0eddb96a7ea8116f0b024a4a44c8c88572424`
