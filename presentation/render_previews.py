"""Render exported PowerPoint packages through LibreOffice and PDFium."""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory

import pypdfium2


def render(deck: Path, output: Path, soffice: str, expected_slides: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    pdf = output / f"{deck.stem}.pdf"
    with TemporaryDirectory(prefix=".chordedit-render-", dir=output) as temp:
        staging = Path(temp)
        subprocess.run(
            [soffice, f"-env:UserInstallation={(staging / 'profile').as_uri()}", "--headless", "--convert-to",
             "pdf:impress_pdf_Export", "--outdir", temp, str(deck)],
            check=True,
        )
        staged_pdf = staging / pdf.name
        with pypdfium2.PdfDocument(staged_pdf) as document:
            if len(document) != expected_slides:
                raise ValueError(f"{pdf}: expected {expected_slides} slides, got {len(document)}")
            for idx, page in enumerate(document, 1):
                try:
                    page.render(scale=2).to_pil().save(output / f"slide-{idx:02}.png")
                finally:
                    page.close()
        copyfile(staged_pdf, pdf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--soffice", default="soffice")
    parser.add_argument("--expected-slides", type=int, default=19)
    args = parser.parse_args()
    render(args.deck.resolve(), args.output.resolve(), args.soffice, args.expected_slides)
