# ChordEdit research presentation

[Slide specification](SLIDE_SPEC.md) · [Paper](../reports/paper/main.tex) · [Public PowerPoint](slides.pptx) · [Public preview](preview.pdf)

The 16-slide PowerPoint follows the approved research sequence. The public version uses labeled placeholders in five slides. The local version, **slides-local.pptx**, shows the corresponding held-out portraits and outputs. Text, labels, diagrams, and the paired interval plot are native PowerPoint objects. Slide 10 contains an editable table, and slide 12 has an editable chart with an embedded workbook. The equations on slides 3–8 use editable typeset text and vector fraction rules. The photographs in the local deck are embedded PNGs.

## Build

Run the commands from the repository root. The generator uses the Codex workspace bundle with Node.js, @oai/artifact-tool, @napi-rs/canvas, JSZip, and Python 3.11 or later. The presentation skill supplies the layout and finalization helpers. Set the following PowerShell variables to the paths reported by the Codex workspace dependencies tool and the installed Presentations skill.

    $env:RUNTIME_NODE_MODULES = 'C:\path\to\bundle\dependencies\node\node_modules'
    $env:RUNTIME_PYTHON = 'C:\path\to\bundle\dependencies\python\python.exe'
    $env:PRESENTATIONS_SKILL_DIR = 'C:\path\to\skills\presentations'
    $deckNode = 'C:\path\to\bundle\dependencies\node\bin\node.exe'
    $deckSoffice = 'C:\Program Files\LibreOffice\program\soffice.com'

The public build uses the committed experiment records. The Python preparation step recomputes aggregates and the paired bootstrap from recorded measurements. It runs no generation, evaluation models, or GPU jobs.

    & $env:RUNTIME_PYTHON presentation/prepare_assets.py
    & $deckNode presentation/generate_slides.mjs --public
    & $env:RUNTIME_PYTHON presentation/render_previews.py presentation/slides.pptx presentation/renders/public --soffice $deckSoffice
    Copy-Item -LiteralPath presentation/renders/public/slides.pdf -Destination presentation/preview.pdf

For the local version, use an aligned CelebA ZIP or extracted JPEG directory you are authorized to access, plus the verified recovered archives in the ignored kaggle_output directory. The optional --kaggle argument overrides that directory. Pillow is required for this extraction. PDF and PNG previews require LibreOffice Impress and pypdfium2.

    & $env:RUNTIME_PYTHON presentation/prepare_assets.py --celeba 'C:\path\to\img_align_celeba.zip'
    & $deckNode presentation/generate_slides.mjs --local
    & $env:RUNTIME_PYTHON presentation/render_previews.py presentation/slides-local.pptx presentation/renders/local --soffice $deckSoffice

Each rendering command writes a 16-page PDF and one PNG per slide. The generator verifies the 16:9 canvas, notes, package integrity, and editable table and chart. Both exported decks were visually checked in LibreOffice and PDFium. The public files were checked for embedded portraits and the local PowerPoint’s images were matched byte for byte to the prepared PNG inputs. Microsoft PowerPoint was unavailable for a separate desktop check.

## Image provenance and access

The local slides reuse individual pixels from the paper’s archived examples. They use the evaluation crop for the source portraits and uniform display scaling for the archived 512 × 512 edits. The slides have separately editable labels and captions.

| Slide | Held-out request | Displayed outputs |
|---:|---|---|
| 2 | test_smiling_add_199657 | Source and Original with refinement off and on |
| 4 | test_mustache_add_198278 | Direction-specific at (1.0, 0.65) and ATC at (1.0, 0.75), both refined |
| 11 | test_mustache_add_201246 | Source and Original with refinement off and on |
| 13 | test_mustache_add_200150 | Source, Direction-specific, and ATC, unrefined |
| 13 | test_smiling_add_183361 | Source, Direction-specific, and ATC, unrefined |
| 14 | test_eyeglasses_remove_201339 | Source, Direction-specific, and ATC, unrefined |

Preparation verifies checksums for baseline_outputs.zip, tuning_test_images.zip, and controller_test_images.zip. It matches the archive journals to the held-out manifest and score files for filename, edit direction, prompts, seed 42, policy action, and refinement state. It also verifies the byte-exact ATC–Original match on slide 13 and the ATC–Direction-specific match on slide 14. The ignored .build/private-assets.json records archive members, hashes, prompts, conditions, and corresponding measurements. The speaker notes include per-case metadata and research sources. [Paper image selection](../reports/paper/qualitative_selection.md) · [Archive checksums](../docs/chordedit_recovery_checksums.json)

The portrait-inclusive deck, intermediate assets, and local previews are Git-ignored. Keep them in authorized local storage under the [CelebA terms](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html). The public presentation and preview contain no portraits or individual audit records.
