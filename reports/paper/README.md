# Adaptive Transport Control for Facial Attribute Editing with ChordEdit

`main.tex` is the IEEE conference paper. It uses the supplied `IEEEtran.cls` in conference mode, `IEEEtran.bst` from the TeX distribution, and the 21 scholarly references in `references.bib`. The original IEEE template and scientific manuscript remain in this directory.

## Build the paper

From this directory, build with either command. Both engines run BibTeX and resolve cross-references during the build.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
tectonic main.tex
```

Tectonic can fetch missing TeX dependencies on the first run. A clean checkout builds the public-source paper with the quantitative figures and the text descriptions of the qualitative comparisons. To include the portraits in an authorized research environment, regenerate the image panels before building. Each qualitative figure is loaded individually when its PNG is present, and its text description remains available when the PNG is absent.

For Overleaf, use `main.tex` as the main document and pdfLaTeX as the compiler. Include `main.tex`, `IEEEtran.cls`, `references.bib`, the complete `appendices/` directory (including `generated_tables.tex`), and the five vector PDFs under `figures/`. Include the five qualitative PNGs only in an authorized private project whose storage and sharing are compatible with the CelebA agreement. The plotting scripts and raw records are only needed to regenerate assets. A standard TeX installation supplies `IEEEtran.bst`.

## Regenerate the figures

From the repository root, use Python 3.11 or later with ReportLab and Pillow 10.1 or later. The methodology and quantitative figures are vector PDFs.

```sh
python -m pip install reportlab "Pillow>=10.1"
python scripts/plot_paper_figures.py
```

The plotting script reads the committed held-out score records under `reports/controller/`, `reports/evaluation/`, and `reports/tuning/`, the three raw benchmark JSONs under `reports/efficiency/`, and the aggregate-only `human_audit_aggregates.json`. The Global and Original results coincide. The exact image match was checked against the archived output bytes, and the plotting script also compares their saved scores when the Global scores are available locally.

To independently recompute the table figures and agreement statistics from the private reconciled judgments, run:

```sh
python scripts/paper_results.py --ratings outputs/chordedit_audit/private/reconciled_ratings.json --output outputs/chordedit_audit/paper/results.json
```

The `human` object reproduces `human_audit_aggregates.json`, including counts of uncertain identity judgments and the confusion matrix. The same command recomputes the automatic and benchmark aggregates from the per-request records. Omit `--ratings` if only those two sets of records are available. Latency excludes loading, disk I/O, and scoring. The two-output request time sums the pipeline calls and includes one controller invocation for ATC. Memory is peak PyTorch-allocated memory, including resident models.

Regenerate the appendix tables and optionally write machine-readable paired estimates and interval endpoints from the repository root.

```sh
python scripts/build_paper_appendix.py
python scripts/build_paper_appendix.py --json outputs/chordedit_audit/paper/paired.json
```

The script joins the committed score records by source request and compares matched outcomes. It performs 20,000 direction-stratified bootstrap replicates with seed 20261208, resampling each request's paired difference as a unit. Identity comparisons use common valid face pairs. The script also reads the aggregate human and offline workload records. Run it with `--kaggle kaggle_output` to verify the offline counts, matching scored records, and summed generation-call timings against both recovered candidate grids. The archive-backed verification requires `controller_train_candidates.zip`, `controller_scores_and_ckpt.zip`, `tuning_validation.zip`, and `validation_scores/measurements.jsonl` beneath that path.

## Attribute evaluator provenance

Appendix C documents the retrained shared evaluator used for the reported comparisons. The original baseline workflow summary describes the earlier evaluator. For the retrained head, match `thresholds` and `val_agreement` in the recovered `kaggle_output/evaluator_assets/celeba_attr_classifier.pt` and `training_provenance.json`. The checkpoint SHA-256, frozen encoder files, and evaluator ID are recorded in the committed evaluator configuration and the score records. The training notebook records fitting and threshold selection on the 80 official validation source portraits. [Retraining notebook](../../notebooks/cv-final-project-evaluator.ipynb) · [Shared evaluator configuration](../controller/adaptive_test_scores/evaluator.json)

## Local qualitative comparison

Use the aligned CelebA image ZIP or an authorized, extracted JPEG directory and the three recovered test-output archives. The default location for those archives is `kaggle_output/`. Pass `--kaggle` to use another directory. The builder reads the archived images and generation records directly. [Selection and archive paths](qualitative_selection.md)

```sh
python scripts/build_paper_qualitative.py --celeba "/path/to/img_align_celeba.zip" --ratings outputs/chordedit_audit/private/reconciled_ratings.json
```

`--ratings` is optional for panel rendering. Supplying it adds available judgments to the local provenance ledger. The builder produces `figures/qualitative_examples.png` for the main paper and four `figures/qualitative_gallery_*.png` figures for Appendix A. The gallery headings derive the comparison type and held-fixed condition from the displayed variants. All five PNGs, `main.pdf`, and the local audit directory are Git-ignored. Keep these inputs, portrait-inclusive outputs, and the audit ledger in the authorized environment. [CelebA agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)

The audit was designed with concealed labels, but the decoding map and completed exports were previously pushed together. The current tree omits those private files, while copies remain reachable in earlier history. Appendix D records the available chronology and treats the ratings as descriptive under potentially compromised blinding.
