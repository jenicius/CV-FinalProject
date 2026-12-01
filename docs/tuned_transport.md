# Fixed-parameter ChordEdit transport tuning

Run the commands below from the repository root. See the [integrated transport workflow](transport_experiments.md) for common setup and offline evaluator assets. The sweep uses the 80 requests in the committed `manifests/validation.jsonl`. Each request gets six actions and two refinement conditions, producing 960 candidate records and 480 paired utilities. The original default is included at λ = 1.0, τ = 0.75.

## 1. Generate the validation candidates on Kaggle

Attach the existing CelebA and FP32 SD-Turbo inputs under `/kaggle/input/`. Use the baseline Python environment with PyTorch, torchvision, Pillow, NumPy, Diffusers, Transformers and filelock. Copy the **path configuration** and edit its mount paths to match the attached inputs. The commands below assume its example output directory.

```bash
cp configs/paths.example.json configs/paths.local.json
OUT=/kaggle/working/ChordEdit/outputs
RUN="$OUT/transport/grid/validation"
SCORES="$OUT/transport/scores/validation"

python scripts/generate_transport_candidates.py \
  --paths-config configs/paths.local.json --device cuda --limit 1

python scripts/generate_transport_candidates.py \
  --paths-config configs/paths.local.json --device cuda --resume
```

The first command that runs inference exercises 12 candidates. The second resumes those requests and completes the manifest. `--manifest FILE` accepts another single-split CelebA request manifest. A valid manifest image path takes precedence, with `celeba.images_dir/filename` as the fallback for a relocated mount.

The runner loads the five local model components once per invocation with pending work. It passes RGB source images to ChordEdit for its original centered 512×512 preprocessing. Every inference call resets Python, NumPy and Torch seeds to 42, uses FP32 and passes the following edit configuration.

| Pipeline setting | Value |
| --- | --- |
| `step_scale` | λ in {0.5, 0.7, 1.0} |
| `t_start` | τ + 0.15, with τ in {0.65, 0.75} |
| `t_delta`, `t_end` | 0.15, 0.30 |
| `noise_samples`, `n_steps` | 1, 1 |
| `cleanup` | false and true for each action |

Images live under `$RUN/lambda-<λ>_tau-<τ>/<condition>/<sample_id>.png`. CUDA timing synchronizes the selected device before and after the pipeline call and excludes PNG encoding. Each completed attempt is flushed to `attempts.jsonl`. At the end of a run, `results.jsonl` contains the latest attempt for each key. Check the printed failure count. Resume retries failed attempts and missing PNGs. `--overwrite` reattempts every key in the requested slice and retains the attempt history.

The single-writer lock and atomic PNG replacement support interrupted runs. Keep the journal, images and `run.json` together. Resume requires matching manifest, model location, configuration, device and recorded environment. Point `output_dir` at a fresh writable directory for a different experiment. Manifest and configuration identifiers are SHA-256 hashes of canonical JSON, independent of line endings. Pin the Kaggle input versions and keep the environment metadata with the results.

## 2. Score saved images when the evaluator is available

Mount the recovered `celeba_attr_classifier.pt`, the corresponding local Hugging Face `openai/clip-vit-base-patch32` snapshot, and the `buffalo_l` ONNX files. The snapshot needs its image processor, configuration and vision weights. Buffalo needs `det_10g.onnx` and `w600k_r50.onnx`. Use the baseline evaluation dependencies, including InsightFace and ONNX Runtime with the desired execution provider. Replace the example evaluator mount below with the attached directory.

```bash
ASSETS=/kaggle/input/original-celeba-evaluator
python scripts/score_transport_candidates.py \
  --records "$RUN/results.jsonl" --output-dir "$SCORES" \
  --checkpoint "$ASSETS/celeba_attr_classifier.pt" \
  --clip-dir "$ASSETS/clip-vit-base-patch32" \
  --buffalo-dir "$ASSETS/buffalo_l" --device cuda
```

Scoring requires only local evaluator assets, candidate images, source images and records. On a later Kaggle session, point `--records` at the attached results alongside their image tree. Supply `--images-dir` if the CelebA mount changed. A missing asset stops scoring with its path. Restore a missing image for a recorded success before scoring it.

### Shared JSONL interface for candidate producers

Supply one JSON object per attempt. An action has two records, one for each refinement condition. The scorer accepts any split and any collection of complete action pairs. A later record for the same five-part key supersedes its earlier attempt.

| Fields | Contract |
| --- | --- |
| `sample_id`, `lambda`, `tau`, `refinement_condition`, `seed` | Unique candidate key. Use numerical parameters and an integer seed. |
| `split`, `filename`, `attribute`, `direction`, `source_prompt`, `target_prompt` | Preserve the request metadata. Attribute and direction together identify the editing task. |
| `source_image_path`, `output_image_path` | Absolute paths or paths relative to the records file. Optional `output_relative_path` takes precedence for portable image trees. |
| `t_start`, `t_delta`, `t_end`, `cleanup` | Actual settings. Pair `no_refinement` with false and `refinement` with true. |
| `runtime_sec`, `status`, `error_message` | Seconds for timed inference, null if inference never started. Status is `success` or `failure`. Failed rows retain the candidate key and reason. |
| `manifest_id` | Required for fixed validation selection and controller training. The grid runner emits it on every row. |

The checkpoint supplies `clip_id`, `head_state_dict`, `thresholds` and `val_agreement`. The classifier uses normalized projected CLIP embeddings, the original four-output linear head and sigmoid. The output order is Blond_Hair, Smiling, Eyeglasses, Mustache. Both hair directions target Blond_Hair presence. Addition succeeds at p ≥ θ and removal succeeds at p < θ. The source face is center-cropped to 512 as in baseline evaluation. The shared baseline `FaceAnalysis` evaluator uses the largest detected face per image with a 256×256 detector input.

For target presence, the signed margin is (p − θ)/(1 − θ). For absence it is (θ − p)/θ. Clip the margin to [−1, 1]. The fixed utility is **attribute success + 0.25 × margin + 0.5 × clip(cosine, 0, 1)**. A missing usable face yields −1 and a generation failure yields −2. Both conditions contribute equally to the paired utility, including their penalties.

| Scorer output | Contents |
| --- | --- |
| `measurements.jsonl` | Latest record per output plus `probability` of presence, `threshold`, `target_attribute`, `target_state` (+1/−1), `attribute_success`, `signed_margin`, raw `arcface_cosine_sim`, source/output face flags, generation/detection failures and `utility`. Unavailable measurements are null. |
| `utilities.jsonl` | One row per sample, λ, τ and seed. `condition_utilities` retains both utilities and `utility` is their arithmetic mean. |
| `evaluator.json` | Fixed thresholds, objective version, hashes for the head, encoder snapshot and both ONNX assets, and their combined `evaluator_id`. Both JSONL tables carry the evaluator ID and head hash. |

## 3. Select fixed configurations

```bash
python scripts/select_tuned_transport.py \
  --utilities "$SCORES/utilities.jsonl" --output "$SCORES/tuned.json"
```

Selection requires the entire validation grid, one seed and one evaluator. The saved file contains the global winner, one winner for each attribute/direction, all six candidate mean utilities and counts for each group, and the input table path and digest. An exact tie goes to lower λ, then lower τ. Each direction has only **10 validation requests**. A different small sample could change its ranking.

## 4. Apply a saved configuration

These examples use validation for a one-request application check. Set `MANIFEST` to the supplied manifest for a later run and omit `--limit` to process it in full.

```bash
MANIFEST=manifests/validation.jsonl
for MODE in global direction_specific; do
  python scripts/run_tuned_celeba.py --manifest "$MANIFEST" \
    --paths-config configs/paths.local.json --config "$SCORES/tuned.json" \
    --mode "$MODE" --device cuda --limit 1
done
```

Each mode writes baseline-compatible `<condition>/<sample_id>.png` and `results.jsonl` under `$OUT/transport/<mode>/<split>/`. Both outputs use the same selected parameter pair. The records retain the original baseline metadata fields and identify the chosen mode and configuration.
