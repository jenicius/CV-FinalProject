# ChordEdit transport experiments on Kaggle

The completed [original baseline](../notebooks/KAGGLE_WORKFLOW_SUMMARY.md) is the reference. Use the committed 80-request validation manifest to select the fixed pairs and the controller checkpoint. Run the held-out comparison separately with a supplied test manifest.

## Kaggle setup

Attach the CelebA dataset with aligned images and the official attribute and partition files. Attach the original FP32 SD-Turbo Kaggle Model with its `unet`, `scheduler`, `vae`, `tokenizer` and `text_encoder` directories. Copy the example and set the paths to the attached versions. The commands assume the example output directory.

```bash
cp configs/paths.example.json configs/paths.local.json
OUT=/kaggle/working/ChordEdit/outputs
VAL_RUN="$OUT/transport/grid/validation"
TRAIN_RUN="$OUT/transport/controller_candidates/train"
SCORES="$OUT/transport/scores"
```

Use Kaggle's compatible PyTorch and torchvision builds and install Pillow, NumPy, Transformers, Diffusers, Accelerate and filelock if needed. For evaluation, use `insightface==0.7.3` and the ONNX Runtime distribution for the selected device (`onnxruntime-gpu` for CUDA or `onnxruntime` for CPU). Matplotlib is needed for the baseline report figures. Match the original model and software versions where available. Use local wheels if the notebook has Internet disabled.

## Shared experiment configuration

The [transport grid](../configs/transport_grid.json) and [shared contracts](../scripts/transport_common.py) define action order `(0.5,0.65), (0.5,0.75), (0.7,0.65), (0.7,0.75), (1.0,0.65), (1.0,0.75)`. They reuse the eight existing [CelebA prompt definitions](../scripts/prepare_celeba_manifests.py) in their original order. The ChordEdit runner uses seed 42 for every candidate, FP32 and a centered 512×512 source. It uses one noise sample and one step, `t_start = tau + 0.15`, `t_delta = 0.15`, `t_end = 0.30` and `step_scale = lambda`. Each action has a refinement-off and refinement-on output.

Both generators write the same candidate schema. Each candidate is keyed by request ID, lambda, tau, refinement condition and seed. Manifests and run configurations use canonical JSON SHA-256 identifiers. The scorer writes `measurements.jsonl` per output, `utilities.jsonl` per paired action, and `evaluator.json` with frozen thresholds and asset hashes. The same validation utilities feed both fixed selection and controller training.

The `transport-utility-v1` objective adds the attribute success indicator, 0.25 times the clipped signed margin relative to the frozen threshold, and 0.5 times the cosine similarity clipped to [0, 1]. A missing usable face contributes −1 and a generation failure −2. The paired utility is the mean of the two refinement conditions. The shared scorer computes these terms.

## Generate validation and controller-training candidates

These commands require CelebA and SD-Turbo. Start with a one-request check, then run the full grids when ready. Full validation produces 960 candidates and full controller training produces 4,800.

```bash
python scripts/generate_transport_candidates.py --manifest manifests/validation.jsonl --device cuda --limit 1
python scripts/prepare_controller_train_manifest.py
python scripts/generate_controller_candidates.py --device cuda --limit 1

python scripts/generate_transport_candidates.py --manifest manifests/validation.jsonl --device cuda --resume
python scripts/generate_controller_candidates.py --device cuda --resume
```

Training selection writes `$OUT/manifests/controller_train.jsonl` with 400 unique portraits from official partition 0, 50 per direction. Keep the selected manifest with the training artifacts. Archive each run's `run.json`, `attempts.jsonl` and image tree together. Restore to writable storage before resuming. Use the same source/model mounts and manifest, and for the fixed-grid runner reproduce the recorded software/device environment and Git revision. Resume retries a failure or a missing PNG and skips a recorded success with an existing file. `--overwrite` regenerates the requested slice, preserving attempt history. Use the regenerated `results.jsonl` for scoring. The controller runner accepts `--output-dir` for an alternate writable run directory.

## Offline evaluator assets

Attach the original `celeba_attr_classifier.pt` with `clip_id`, `head_state_dict`, `thresholds` and `val_agreement`. Attach the corresponding local Hugging Face `openai/clip-vit-base-patch32` snapshot with `config.json`, `preprocessor_config.json` and weights. Use a single-file `model.safetensors` snapshot for both evaluator scoring and controller training. Attach the original `buffalo_l/det_10g.onnx` and `buffalo_l/w600k_r50.onnx`.

The shared evaluator uses the baseline's `CLIPImageProcessor`, projected CLIP embeddings normalized before the linear head and sigmoid, and the checkpoint's original thresholds. Presence succeeds at p ≥ θ and absence at p < θ. Sources use the baseline LANCZOS center crop to 512×512. Edited PNGs enter as RGB. For identity, the evaluator converts RGB to BGR and uses `FaceAnalysis` with a 256×256 detector, taking the largest face's normalized ArcFace embedding. On CUDA it selects the requested device (device 0 by default). [InsightFace 0.7.3 source release](https://pypi.org/project/insightface/0.7.3/#files)

`--buffalo-dir` points at the directory containing the two ONNX files. The evaluator stages those exact files in a temporary `<root>/models/buffalo_l/` directory before constructing `FaceAnalysis`. In InsightFace 0.7.3, the model pack lookup returns that existing directory before the download branch. Hugging Face loads use `local_files_only=True`. Missing assets stop scoring with their paths. The baseline report CLI uses the same evaluator and accepts `--checkpoint`, `--clip-dir`, `--buffalo-dir` and `--device`. With locally cached baseline assets it retains the usual defaults for the checkpoint under `$OUT/evaluation`, the HF cache snapshot and `~/.insightface/models/buffalo_l`. [Model pack lookup](https://github.com/deepinsight/insightface/blob/v0.7/python-package/insightface/utils/storage.py)

## Score and select after checkpoint recovery

Set `ASSETS` to the mounted dataset holding the recovered files. Run on the completed candidate snapshots.

```bash
ASSETS=/kaggle/input/original-celeba-evaluator
CLIP="$ASSETS/clip-vit-base-patch32"
for SPLIT in validation train; do
  RUN="$VAL_RUN"
  if [ "$SPLIT" = train ]; then RUN="$TRAIN_RUN"; fi
  python scripts/score_transport_candidates.py --records "$RUN/results.jsonl" \
    --output-dir "$SCORES/$SPLIT" --checkpoint "$ASSETS/celeba_attr_classifier.pt" \
    --clip-dir "$CLIP" --buffalo-dir "$ASSETS/buffalo_l" --device cuda
done

python scripts/select_tuned_transport.py --utilities "$SCORES/validation/utilities.jsonl" \
  --output "$SCORES/validation/tuned.json"
python scripts/train_transport_controller.py --train-utilities "$SCORES/train/utilities.jsonl" \
  --validation-utilities "$SCORES/validation/utilities.jsonl" --clip-dir "$CLIP" --device cuda
```

Use `--images-dir` when scoring portable results against a relocated CelebA mount. Keep edited PNGs at their recorded relative paths beside the results file. Use the same integrated evaluator and asset revision for both splits. Its evaluator identifier includes the `FaceAnalysis` protocol, so a previous direct-ONNX score table has different provenance. The trained MLP checkpoint is `$OUT/controller/controller.pt` and the frozen feature caches are under `$OUT/controller/clip_cache/`.

## Apply the selected methods

Set `MANIFEST` to the supplied comparison manifest when the comparison is authorized. The commands below use one validation request as a smoke check.

```bash
MANIFEST=manifests/validation.jsonl
for MODE in global direction_specific; do
  python scripts/run_tuned_celeba.py --manifest "$MANIFEST" \
    --config "$SCORES/validation/tuned.json" --mode "$MODE" --device cuda --limit 1
done
python scripts/run_controller_celeba.py --manifest "$MANIFEST" \
  --checkpoint "$OUT/controller/controller.pt" --clip-dir "$CLIP" --device cuda --limit 1
```

Each method writes paired PNGs and `results.jsonl` under `$OUT/transport/{global,direction_specific,adaptive}/<split>/`. Both refinements use the same selected action. Adaptive records carry the action index and checkpoint digest and report `controller_overhead_sec` once per request (the value is copied to both records). Remove `--limit` for a full supplied manifest.

## Numerical parity check after recovery

Use existing validation PNGs to avoid rerunning ChordEdit. Select the first committed validation request in each direction and both PNGs from `$VAL_RUN/lambda-1.0_tau-0.75/`. Keep each original source photo and include a face-free fixture to exercise detection failure. Record the SHA-256 of the checkpoint and model assets and use identical versions of PyTorch, Transformers, InsightFace and ONNX Runtime, with the same device and FP32 settings for both paths.

1. Extract the legacy evaluator with `git show 37d4463:scripts/evaluate_and_plot_baseline.py > /tmp/chordedit_legacy_eval.py`. Import it with the repository's `scripts/` on `PYTHONPATH`. Restore the offline environment variables after import since the legacy file clears them. In the legacy process, direct both `from_pretrained` calls to the same local `$CLIP` snapshot with `local_files_only=True`. Require the checkpoint to exist before calling legacy `fit_or_load`. Give the legacy `FaceAnalysis` a fully mounted `<root>/models/buffalo_l/` pack via its `root` argument and keep its `prepare` and embedding logic. Use the same two detector and recognizer files as the integrated evaluator.
2. For each image, compare the legacy and shared RGB source crops byte-for-byte. Compare all four attribute probabilities on each edit using `numpy.testing.assert_allclose(atol=1e-6, rtol=1e-6)` for both the baseline's batched path and the scorer's per-image path. Require exact equality of the stored thresholds and each success decision using its direction's target. Retain raw floating-point probabilities for the comparison.
3. Compare per-image face detection, selected largest bounding box, and source/output normalized embeddings. Require identical detection status, identical box selection (coordinates within `1e-5`), and unit norms, embedding components and source/output dot products within `1e-5` absolute tolerance. Compare matched detection failures separately, including the face-free fixture. Log the maximum error and request ID by condition.
4. If comparing with legacy fixed-tuning scores, also run the old scorer from `3fb0484` on these exact paired records and report attribute decisions, detection flags, cosine, candidate utility and paired utility per key. This distinguishes differences in the former direct-ONNX adapter from baseline parity.

CPU mocks validate the shared code paths and contracts. Real-model numerical parity awaits the original assets.
