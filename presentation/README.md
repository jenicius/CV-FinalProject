# ChordEdit research presentation

[Approved scientific sequence](SLIDE_SPEC.md) · [Paper](../reports/paper/main.tex)

The final 19-slide presentation is generated at `presentation/slides.pptx`. It contains all six held-out comparisons, plus Conclusion, References, and Thank You slides. The PPTX opens independently of the asset directory. The deck and its rendered previews contain restricted CelebA material and stay outside Git.

## Regenerate

Run these commands from the repository root. The build uses the Codex workspace bundle for Node.js, Python, @oai/artifact-tool, JSZip, @napi-rs/canvas, and sharp. The Presentations skill supplies the shared layout and validation helpers. Set the paths below to your installed locations.

    $env:RUNTIME_NODE_MODULES = 'C:\path\to\bundle\dependencies\node\node_modules'
    $env:RUNTIME_PYTHON = 'C:\path\to\bundle\dependencies\python\python.exe'
    $env:PRESENTATIONS_SKILL_DIR = 'C:\path\to\skills\presentations'
    $deckNode = 'C:\path\to\bundle\dependencies\node\bin\node.exe'
    $deckSoffice = 'C:\Program Files\LibreOffice\program\soffice.com'

Install MathJax using the committed pnpm lockfile. The image-preparation step requires Pillow and access to an authorized aligned CelebA ZIP or extracted JPEG directory. By default it reads the recovered experiment archives from `kaggle_output/`. Use `--kaggle` to select another archive directory.

    pnpm --dir presentation/math install --frozen-lockfile --ignore-scripts
    & $env:RUNTIME_PYTHON presentation/prepare_assets.py --celeba 'C:\path\to\img_align_celeba.zip'
    & $deckNode presentation/generate_slides.mjs
    & $env:RUNTIME_PYTHON presentation/render_previews.py presentation/slides.pptx presentation/renders/final --soffice $deckSoffice

Preparation recomputes aggregates and paired bootstrap summaries from the existing measurement files. It extracts the source portraits and archived edits without invoking evaluation models or GPU generation. Rendering requires LibreOffice Impress and PDFium via `pypdfium2` and writes a 19-page PDF plus one high-resolution PNG per slide. To check portability, copy the PPTX into an empty directory and render that copy. The original asset paths are build inputs only.

## Mathematical typography

[Generation source](generate_slides.mjs) stores the original LaTeX strings for equations, notation inside diagrams, and quantitative callouts. [MathJax 3.2.2](math/package.json) typesets them as self-contained SVG glyph outlines. Each equation is embedded in the PowerPoint package with a 4× PNG fallback for viewers without SVG support. LibreOffice’s PDF export preserves the equation artwork as vectors. Edit formulas in the source to regenerate them. The prose, table, charts, and diagram shapes remain native PowerPoint elements.

## Private image provenance

The generator embeds the evaluation crops of the source portraits and the exact archived edit PNGs. The approved captions and panel order are preserved. [Paper selection notes](../reports/paper/qualitative_selection.md) · [Recorded archive checksums](../docs/chordedit_recovery_checksums.json)

| Slide | Held-out request | Displayed images |
|---:|---|---|
| 2 | test_smiling_add_199657 | Source and Original with refinement off and on |
| 4 | test_mustache_add_198278 | Direction-specific at (1.0, 0.65) and ATC at (1.0, 0.75), both refined |
| 11 | test_mustache_add_201246 | Source and Original with refinement off and on |
| 13 | test_mustache_add_200150 | Source, Direction-specific, and ATC, unrefined |
| 13 | test_smiling_add_183361 | Source, Direction-specific, and ATC, unrefined |
| 14 | test_eyeglasses_remove_201339 | Source, Direction-specific, and ATC, unrefined |

The preparation script checks archive hashes, source and target prompts, seed 42, policy actions, and refinement states against the recovered journals and measured outcomes. It verifies the byte-exact ATC–Original match on slide 13 and the ATC–Direction-specific match on slide 14. The private `.build/private-assets.json` records image hashes and request metadata. Keep the complete deck, image staging, and generated previews in authorized local storage. [CelebA terms](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
