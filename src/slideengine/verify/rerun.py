"""Script re-run check: make_charts.py and deck_data.xlsx alone, copied into an empty
folder and run there, must draw pictures with the same pixels as the deck's own."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..render import script


def _pixels(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))


def check_rerun(out_dir: Path, figure_ids: list[str], record: Path, run: Callable[[Path], None] = script.run_script) -> dict[str, Any]:
    """`run` starts the copied script."""
    out_dir = Path(out_dir)
    figures: list[dict[str, Any]] = []
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="slideengine_rerun_") as work:
        work_dir = Path(work)
        for name in (script.SCRIPT_NAME, script.DATA_NAME):
            shutil.copy2(out_dir / name, work_dir / name)
        copied = sorted(p.name for p in work_dir.iterdir())
        run(work_dir / script.SCRIPT_NAME)
        for figure_id in figure_ids:
            ours = out_dir / script.FIGURES_DIR / f"{figure_id}.png"
            again = work_dir / script.FIGURES_DIR / f"{figure_id}.png"
            item: dict[str, Any] = {"id": figure_id, "same_pixels": False}
            if not again.is_file():
                failures.append(f"re-run did not draw {figure_id}.png")
            else:
                a, b = _pixels(ours), _pixels(again)
                item["size_px"] = [int(a.shape[1]), int(a.shape[0])]
                item["different_pixels"] = int((a != b).any(axis=2).sum()) if a.shape == b.shape else None
                item["same_pixels"] = item["different_pixels"] == 0
                item["same_bytes"] = ours.read_bytes() == again.read_bytes()
                if not item["same_pixels"]:
                    failures.append(f"re-run of {figure_id}.png differs from the deck's picture "
                                    f"({item['different_pixels']} pixels; sizes {a.shape[1]}x{a.shape[0]} and {b.shape[1]}x{b.shape[0]})")
            figures.append(item)
    result = {"copied_into_empty_folder": copied, "figures": figures, "failures": failures}
    Path(record, "rerun.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
