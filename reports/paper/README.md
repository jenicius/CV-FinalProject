# Adaptive Transport Control for Facial Attribute Editing with ChordEdit

`main.tex` is the IEEE conference paper. It uses the supplied `IEEEtran.cls` in conference mode, `IEEEtran.bst` from the TeX distribution, and the 21 scholarly references in `references.bib`. The original IEEE template and scientific manuscript remain in this directory.

## Build the paper

From this directory, build with either command. Both engines run BibTeX and resolve cross-references during the build.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
tectonic main.tex
```

Tectonic can fetch missing TeX dependencies on the first run. For an authorized local build with the portrait comparison, regenerate the qualitative panel first. A checkout with no local panel builds the paper with the quantitative figures and a text description of the four qualitative observations.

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

The `human` object of that result reproduces `human_audit_aggregates.json`. The same command recomputes the automatic and benchmark aggregates from the per-request records. Omit `--ratings` if only those two sets of records are available. Latency excludes loading, disk I/O, and scoring. The reported two-output request time sums the pipeline calls and includes one controller invocation for ATC. Memory is peak PyTorch-allocated memory, including resident models.

## Local qualitative comparison

Use the aligned CelebA image ZIP or an authorized, extracted JPEG directory and the three recovered test-output archives listed in [the selection record](qualitative_selection.md). The default location for the test archives is `kaggle_output/`. Pass `--kaggle` to use another directory. No model rerun is required.

```sh
python scripts/build_paper_qualitative.py --celeba "/path/to/img_align_celeba.zip" --ratings outputs/chordedit_audit/private/reconciled_ratings.json
```

`--ratings` is optional for panel rendering. Supplying it includes the existing judgments in the local provenance ledger. The `figures/qualitative_examples.png` panel, `main.pdf`, and the local audit directory are Git-ignored. The [CelebA agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) restricts further copying, publishing, and distribution. Keep the portrait-bearing panel and PDF in the authorized local research environment. The Git source and vector figures provide a build without portraits.
