"""deck.pdf: deck.html printed by the installed browser.

The page size comes from the html's own print rules (@page 1280px x 720px =
13.333 x 7.5 in, margin 0), so the pdf is the html drawn by the same engine.
"""

from __future__ import annotations

from pathlib import Path

from .browser import run_headless


def print_pdf(html_path: Path, pdf_path: Path) -> Path:
    html_path, pdf_path = Path(html_path).resolve(), Path(pdf_path).resolve()
    run_headless(["--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_path.as_uri()], expect=pdf_path)
    return pdf_path
