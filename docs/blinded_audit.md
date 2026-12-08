# ChordEdit recovery and blinded audit

The audit follows Section 6.2 of *Learning Adaptive Transport Control for ChordEdit*, the revised CS412 proposal (printed page 6). The 24 held-out requests cover six per attribute family and three per edit direction. The two raters each see one source/edited pair and the target prompt per item, with 144 items in independently randomized orders. The three audited policies are Original ChordEdit, the recovered direction-specific tuned policy, and the learned controller, each with refinement off and on. Global tuning remains in the automatic comparison.

The recovered fixed policy selects a pair per **edit direction**. The proposal's Section 5.2 describes a pair per **edit family**. Identify the implementation as direction-specific when reporting the audit. The packet uses the archived held-out outputs of that policy.

The final paper includes the completed audit under a potentially compromised blinding qualification, the controlled Section 6.3 benchmark, and the paired analysis. The recovery-time dependencies below describe what remained at packet preparation. [Paper and build instructions](../reports/paper/README.md)

## Recorded exposure chronology

On 8 December 2026 (UTC+07:00), the first commit containing the decoding map and the completed exports was recorded at 15:32:54. The local remote-tracking reflog records that push at 15:33:06 and a later push removing the tracked copies from the current tree at 15:49:45. The copies remain reachable in historical commits. The local export-file timestamps precede the first recorded push. The CSV exports contain neither a submission timestamp nor an access log, so the recorded push follows the existence of the captured exports without establishing the times of rating or rater access. Separately ordered packets and exports document the intended procedure. The final analysis treats maintenance of blinding and independence as unverified.

## Recovery verification

The local inventory covers 34 files totaling 2.41 GB. All seven ZIPs passed CRC verification. The verifier decoded all 960 held-out PNGs at 512 × 512 and all 120 aligned source JPEGs. It checked the official partition, unique request/condition keys, expected filenames, recorded seed and settings, and consistent generation results and measurements. For the grids, it checked exact image member coverage and CRCs. The baseline and global replay matched byte for byte for all 240 test outputs.

| Recovered artifact | Verified contents |
| --- | --- |
| `baseline_outputs.zip` | 240 test PNGs and generation records, 8 validation smoke PNGs and records, test and validation manifests |
| `baseline_rescored/` | 240 test measurements and a summary tied to the baseline archive hash |
| `tuning_test_images.zip`, `test_scores/` | 240 global and 240 direction-specific test PNGs, complete journals and run records, 480 measurements and 240 paired utilities |
| `tuning_validation.zip`, `validation_scores/` | 960 grid PNGs and records, 960 measurements and 480 paired utilities. The existing selector reproduced the committed selected policies and rankings from these utilities. |
| `tuning_smoke.zip` | 12 grid smoke PNGs for one validation request, plus the manifest, grid and run records |
| `controller_test_images.zip`, `controller_scores_and_ckpt.zip` | 240 adaptive test PNGs and generation records, 240 test measurements and 120 paired utilities, 4,800 training measurements and 2,400 paired utilities |
| `controller_train_candidates.zip`, `controller_train.jsonl`, `controller_train_results.jsonl`, `controller.pt` | 4,800 training PNGs and records for 400 training requests. The checkpoint matches the archive and committed copy byte for byte and records epoch 12 and best validation KL 0.231018. |
| `evaluator_assets/`, metadata and summaries | Frozen attribute head, CLIP files and ArcFace ONNX files match the scorer metadata by SHA-256. Saved test scores use the recovered evaluator. |

The verifier recomputed saved success decisions, margins and paired utilities from the recovered measurements, with fresh model inference outside this check. The recovered adaptive utilities and evaluator metadata match the committed copies. The [public recovery record](chordedit_recovery_checksums.json) preserves the test manifest identifier, archive sizes and SHA-256 checksums, and aggregate verification counts. The verifier writes the full inventory, including environment paths and run details, to the local audit directory.

The [tuning report](../reports/tuning/tuning_results.md) correctly gives **120/120** valid ArcFace comparisons for direction-specific tuning with refinement, with mean **0.339405**. The corresponding row in the [controller report](../reports/controller/controller_results.md) gives **119/120**. The controller itself has **119/120** valid comparisons with refinement, giving **119 common valid pairs** when the two methods are compared on the same request. In this paired comparison, the controller gains three and loses one automatic attribute success with refinement off, and gains two and loses three with refinement on. The mean paired ArcFace differences are −0.0080 and +0.0029 respectively. These are descriptive results from the recovered records.

## Rebuild locally

Run from the repository root with Python and Pillow. Use the original aligned CelebA ZIP or its extracted image directory and the official partition text file. The first command freezes selection using only the committed manifest and partition file. It selects the first three IDs per direction after sorting by SHA-256 of `42:<sample_id>`. That decision precedes image decoding and uses no scores.

```powershell
$downloads = Join-Path $env:USERPROFILE 'Downloads'
$partition = Join-Path $downloads 'list_eval_partition.txt'
$celeba = Join-Path $downloads 'img_align_celeba.zip'
python scripts/prepare_blinded_audit.py freeze --partition $partition
python scripts/verify_kaggle_recovery.py --partition $partition --celeba $celeba
python scripts/prepare_blinded_audit.py build --partition $partition --celeba $celeba
```

The default local destination is `outputs/chordedit_audit/`. Keep the generated audit directory with the organizer. It contains the selection, blinding and decoding keys, packets with embedded item metadata, rating exports, reconciled ratings, and the full recovery inventory. Git ignores `kaggle_output/`, audit directories named `outputs/chordedit_audit*`, and the standard filenames and packet directories at custom output locations. Store any renamed rating exports inside the ignored audit directory.

The previous blinding key and decoded mapping were publicly exposed. Preserve them locally for provenance of the completed round and treat them as compromised. For a new round, use a fresh ignored directory such as `outputs/chordedit_audit_round2` and pass `--output` to all three commands above (before the audit script's subcommand). The builder generates a fresh random key and new item IDs and rater orders when there is no existing key. Keep the new mapping with the organizer and collect new ratings and adjudication using only the newly built packets. If earlier exposure could affect the new round, use raters without access to the old mapping or results and freeze a fresh sample under a documented sampling protocol. The default deterministic rule reproduces the same 24 requests. The old records remain evidence of what was collected in that round.

## Rate and adjudicate

1. Give each independent rater access only to their local `rating_packets/rater_1/` or `rating_packets/rater_2/` folder in a project environment with authorized image access. Keep the `images/` folder beside `index.html`. Keep the organizer key, other rater's responses and automatic measurements out of the rating session. The packets use opaque filenames and re-encoded, metadata-free images. The original portraits and crops are for local research use.
2. Each rater opens their own `index.html` and records attribute correctness (yes/no), apparent identity (retained/changed/uncertain) and artifacts (none/minor/severe) independently. The form saves draft progress in that browser when storage is available. After all 144 items, each rater exports their own CSV.
3. Run adjudication with the two exports. The third teammate receives a local packet with only the items and questions on which the raters disagreed. Run the same command with `--resolved` after the third teammate exports their decisions. If the raters agree on every question, the first command directly writes the private result. The result preserves both original ratings, any adjudication, and the final value for each field.

```powershell
python scripts/prepare_blinded_audit.py adjudicate --rater-1 ./first.csv --rater-2 ./second.csv
python scripts/prepare_blinded_audit.py adjudicate --rater-1 ./first.csv --rater-2 ./second.csv --resolved ./third.csv
```

After ratings are locked, join `private/reconciled_ratings.json` to each method's measurements on `sample_id` and `refinement_condition`. Compare classifier decisions to adjudicated attribute judgments by direction and report identity judgments alongside the distribution of ArcFace cosine. Keep detector failures and human `uncertain` judgments visible. Include original inter-rater agreement and the count of disputes before reporting adjudicated results.

## Missing inputs and Section 6.3

- **Manual audit analysis** uses the two rating exports and the third teammate's decisions for disagreements. Document the exposure and any evidence about when the raters had access to the mapping when reporting the audit.
- **Controlled efficiency results** still require a common hardware/software run with local SD-Turbo FP32 weights or the recorded Kaggle model mount. The recovery contains synchronized pipeline timings from separate Kaggle T4 jobs and a mean adaptive overhead of 14.23 ms per request. The first adaptive overhead was 371.37 ms. No recorded peak allocated GPU memory, common warm-up schedule, or separate feature-extraction and MLP prediction timings were found. Record the device, software, weights and warm-up protocol, synchronize timed GPU sections, reset and record peak allocated memory, and keep I/O and evaluator costs outside model timings. Retain per-request keys for pairing and breakdowns by family and direction.
- **Final analysis** needs the human ratings, paired uncertainty estimates, and qualitative success and failure examples selected after the blind audit. The recorded metrics already support paired comparisons and summaries by direction. The proof-of-concept and report should reflect the size and direction of the observed differences.
- **Training diagnostics** need the original training job log if a full epoch-by-epoch validation curve is required. The recovered checkpoint verifies the selected epoch and its best validation loss.
- **Legacy evaluator parity**, if pursued, still needs the original pre-retraining attribute head and a real-output comparison. The recovered replacement head, CLIP snapshot, and ArcFace detector/recognizer are sufficient assets for the shared evaluator used by these records. The optional identity-overlap check also needs the official CelebA identity annotations, which were outside the recovered inputs.
