# Adaptive ChordEdit transport controller

See the [integrated transport workflow](transport_experiments.md) for shared configuration, offline evaluator assets, and the comparison sequence.

The controller maps a source portrait and an edit direction to one transport action. Frozen CLIP ViT-B/32 projected image features (512 values) are L2-normalized and concatenated with an eight-way one-hot direction. A two-layer MLP with 128 units per layer, ReLU and 0.1 dropout produces six logits. Inference takes the first maximum in action order and uses that action for both refinement conditions.

The zero-based action order is `(0.5, 0.65), (0.5, 0.75), (0.7, 0.65), (0.7, 0.75), (1.0, 0.65), (1.0, 0.75)`, with each pair giving `(lambda, tau)`. The direction order is black-to-blond, brown-to-blond, smile add/remove, eyeglasses add/remove, mustache add/remove.

## 1. Prepare the training manifest

On Kaggle, attach the existing CelebA dataset and FP32 SD-Turbo Model. Use the repository's baseline Python environment with PyTorch, Pillow, Transformers, Diffusers and filelock. Copy the path configuration and set its mounts to match the attached inputs. The commands below assume the example output path and run from the repository root.

```bash
cp configs/paths.example.json configs/paths.local.json
OUT=/kaggle/working/ChordEdit/outputs
python scripts/prepare_controller_train_manifest.py
```

`$OUT/manifests/controller_train.jsonl` holds 400 distinct portraits sampled with seed 42 from official partition 0, with 50 per direction. The script reuses the baseline selection and prompt templates and preserves the original ±1 annotation values under `source_labels`. Use the committed `manifests/validation.jsonl` for model selection.

## 2. Generate candidates on Kaggle

```bash
TRAIN_RUN="$OUT/transport/controller_candidates/train"
python scripts/generate_controller_candidates.py --device cuda --limit 1
python scripts/generate_controller_candidates.py --device cuda --resume
```

The smoke run produces 12 records and the full run produces 4,800. Candidate generation and controller training resolve official CelebA filenames under the configured image mount. The generator processes source images sequentially with a single instance of the original `ChordEditPipeline` per invocation. It resets seed 42 for each candidate and uses the original 512×512 center-crop preprocessing in FP32. Each call uses one noise sample, one step, `t_start = tau + 0.15`, `t_delta = 0.15`, `t_end = 0.30` and `step_scale = lambda`. Both values of `cleanup` are generated.

Keep `run.json`, `attempts.jsonl` and the image tree together on writable storage between sessions. If restoring from a Kaggle input mount, copy the run directory to writable storage and use `--output-dir` to point at it. Resume skips recorded successes with an existing PNG and retries failures or missing images. Keep the same source and SD-Turbo mount paths when resuming. `--overwrite` regenerates the selected slice and retains the attempt history. The run writes the latest attempt for each candidate to `results.jsonl`. Each attempt contains the parameter values, seed, elapsed pipeline time, status, error and execution environment. Output paths also have a relative representation for portability.

## 3. Score with the shared evaluator

Candidate generation requires CelebA and SD-Turbo. Use `scripts/generate_transport_candidates.py` to generate the 960 outputs for the committed validation manifest. Reuse that run if it has already completed. Use the original recovered CelebA classifier checkpoint, its local CLIP snapshot and the `buffalo_l` assets for both splits.

```bash
VALIDATION_RUN="$OUT/transport/grid/validation"
SCORES="$OUT/transport/scores"
ASSETS=/kaggle/input/original-celeba-evaluator
CLIP="$ASSETS/clip-vit-base-patch32"

python scripts/generate_transport_candidates.py --manifest manifests/validation.jsonl --device cuda --resume
for SPLIT in train validation; do
  RUN="$TRAIN_RUN"
  if [ "$SPLIT" = validation ]; then RUN="$VALIDATION_RUN"; fi
  python scripts/score_transport_candidates.py \
    --records "$RUN/results.jsonl" --output-dir "$SCORES/$SPLIT" \
    --checkpoint "$ASSETS/celeba_attr_classifier.pt" --clip-dir "$CLIP" \
    --buffalo-dir "$ASSETS/buffalo_l" --device cuda
done
```

Training consumes the scorer's paired `utilities.jsonl` for each split. Each row identifies the request, action, seed, `transport-utility-v1` objective, evaluator ID and evaluator checkpoint hash. It carries `condition_utilities` for both refinement conditions and their mean in `utility`. The scorer defines all utilities, including face-detection and generation-failure penalties. Training checks for all six actions per request and a common evaluator across splits. It requires the scored files before loading CLIP or fitting the MLP.

## 4. Train and save the controller

Mount the local Hugging Face `openai/clip-vit-base-patch32` snapshot for the controller. It needs `config.json`, `preprocessor_config.json` and single-file model weights. Prefer `model.safetensors` for compatibility with offline environments.

```bash
python scripts/train_transport_controller.py \
  --train-utilities "$SCORES/train/utilities.jsonl" \
  --validation-utilities "$SCORES/validation/utilities.jsonl" \
  --clip-dir "$CLIP" --device cuda
```

The trainer caches one frozen source-feature matrix per split, keyed by the encoder and preprocessor hashes, ordered image-content hashes and software/device environment. Features use the original RGB source and the CLIP snapshot's preprocessing. Utilities supply the soft target `softmax(U / 0.25)`. AdamW optimizes only the MLP with learning rate `1e-3`, weight decay `1e-4`, batch size 64 and seed 42. Training runs up to 100 epochs and stops after 10 epochs without improving validation KL divergence on the committed 80 requests.

`$OUT/controller/controller.pt` stores the best MLP weights and validation KL, epoch, action and direction order, architecture, training settings, dataset and utility identifiers, shared evaluator identity and checkpoint hash, and the exact CLIP asset hashes and preprocessing specification. Keep the CLIP snapshot alongside the controller for inference. The saved controller loads independently of candidate images and scored utilities.

## 5. Reload and apply to a supplied manifest

```bash
MANIFEST=manifests/validation.jsonl
python scripts/run_controller_celeba.py --manifest "$MANIFEST" \
  --checkpoint "$OUT/controller/controller.pt" --clip-dir "$CLIP" \
  --device cuda --limit 1
```

Remove `--limit` for the full supplied manifest. The runner writes `<condition>/<sample_id>.png` and baseline-compatible `results.jsonl` under `$OUT/transport/adaptive/<split>/`. Use `--output-dir` to keep multiple runs of the same split or to avoid a path collision. Both rows contain the chosen action index, parameters, controller checkpoint path and hash, and runtime. `runtime_sec` times one ChordEdit call. `controller_overhead_sec` times preprocessing, CLIP encoding and MLP inference once per request and is copied to both rows. Count it once when computing request-level latency. It excludes model loading and source file reads.

Resume reuses the persisted decision when one refinement condition is missing. `--overwrite` regenerates both selected outputs with the same decision. Use a separate output directory when applying a different checkpoint.
