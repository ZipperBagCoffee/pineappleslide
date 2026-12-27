"""Runs the installed Chrome or Edge headless, in a throwaway profile.

The person's own browser profile and windows are never touched: every run gets
its own --user-data-dir, which is removed afterwards.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from ..specs import SpecError
from .style import tool_settings


def find_browser() -> Path:
    candidates = tool_settings()["browsers"]
    for candidate in candidates:
        if found := shutil.which(candidate):
            return Path(found)
    raise SpecError("no Chrome, Edge or Chromium found, which prints the pdf. Install one of them, or put the one you have on PATH "
                    "under one of these names: " + ", ".join(name for name in candidates if "/" not in name))


def run_headless(arguments: list[str], expect: Path) -> None:
    """Run the browser headless with `arguments`; `expect` is the file it must have written."""
    browser = find_browser()
    timeout = float(tool_settings()["browser_timeout_seconds"])
    expect = Path(expect)
    if expect.exists():
        expect.unlink()
    with tempfile.TemporaryDirectory(prefix="slideengine_browser_", ignore_cleanup_errors=True) as profile:
        command = [
            str(browser), "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
            "--disable-extensions", "--disable-background-networking", f"--user-data-dir={profile}",
            *arguments,
        ]
        try:
            done = subprocess.run(command, capture_output=True, text=True, errors="replace",
                                  timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            raise SpecError(f"{browser.name} did not finish within {timeout:.0f} s while writing {expect.name}") from None
    if not expect.is_file() or expect.stat().st_size == 0:
        raise SpecError(
            f"{browser.name} did not write {expect} (exit {done.returncode}): {done.stderr.strip()[-400:]}"
        )
