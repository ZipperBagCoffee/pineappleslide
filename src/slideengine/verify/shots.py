"""Pictures of what each format shows: html slides (browser screenshot) and pdf pages (pypdfium2)."""

from __future__ import annotations

from pathlib import Path

import pypdfium2
from PIL import Image

from ..render.browser import run_headless
from ..specs import SpecError


def _downsample_image(image: Image.Image, width: int, height: int, scale: int, label: str) -> Image.Image:
    expected = (width * scale, height * scale)
    if image.size != expected:
        raise SpecError(f"{label}: expected {expected[0]}x{expected[1]} at scale {scale}, got {image.size[0]}x{image.size[1]}")
    return image.resize((width, height), Image.Resampling.LANCZOS)


def screenshot_slides(html_path: Path, out_dir: Path, slide_count: int, width: int, height: int,
                      scale: int = 1, *, downsample: bool = False) -> list[Path]:
    """One PNG per slide of deck.html, `width` x `height` when downsampled else `width*scale` x `height*scale`."""
    html_path, out_dir = Path(html_path).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for number in range(1, slide_count + 1):
        png = out_dir / f"slide_{number:02d}.png"
        run_headless(
            ["--hide-scrollbars", f"--force-device-scale-factor={scale}", "--disable-lcd-text",
             f"--window-size={width},{height}", f"--screenshot={png}", f"{html_path.as_uri()}#slide-{number}"],
            expect=png,
        )
        if downsample and scale > 1:
            with Image.open(png) as raw:
                down = _downsample_image(raw.convert("RGB"), width, height, scale, f"html slide {number}")
            down.save(png)
        paths.append(png)
    return paths


def pdf_page_sizes_in(pdf_path: Path) -> list[tuple[float, float]]:
    """Width and height of every pdf page, in inches."""
    document = pypdfium2.PdfDocument(str(pdf_path))
    try:
        return [(document[i].get_width() / 72, document[i].get_height() / 72) for i in range(len(document))]
    finally:
        document.close()


def render_pdf_pages(pdf_path: Path, out_dir: Path, width: int, scale: int = 1, *,
                     downsample: bool = False, height: int | None = None) -> list[Path]:
    """One PNG per pdf page, `width` wide when downsampled else `width*scale` pixels wide."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    document = pypdfium2.PdfDocument(str(pdf_path))
    paths = []
    try:
        for index in range(len(document)):
            page = document[index]
            image = page.render(scale=width * scale / page.get_width()).to_pil().convert("RGB")
            if downsample and scale > 1:
                # PDFium rounds the raster bounds to whole pixels. Only width is
                # prescribed. Preserve other page shapes for the parity report.
                if abs(image.width - width * scale) > 1:
                    raise SpecError(f"pdf page {index + 1}: expected width {width * scale}, got {image.width}")
                target_h = (height if height is not None and abs(image.height - height * scale) <= scale
                            else max(1, int(round(image.height / scale))))
                image = image.resize((width, target_h), Image.Resampling.LANCZOS)
            png = out_dir / f"slide_{index + 1:02d}.png"
            image.save(png)
            paths.append(png)
    finally:
        document.close()
    return paths
