#!/usr/bin/env python3
"""Zero-setup launcher for PineappleSlide.

Runs PineappleSlide (`slideengine` package) without requiring manual virtual
environment creation or `pip install`:
1. Uses the current Python interpreter if `slideengine.cli` is already importable.
2. Reuses `<repo>/.venv` when running from a checked-out repository that has one.
3. Otherwise creates and caches an isolated virtual environment under the OS
   cache directory (overridable via `PINEAPPLESLIDE_VENV`), installing via `uv`
   when available or stdlib `venv` + `pip` as fallback.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

REMOTE_PACKAGE_URL = "git+https://github.com/ZipperBagCoffee/pineappleslide.git"
STAMP_FILENAME = ".pineappleslide_stamp"
MIN_PYTHON = (3, 11)


def repo_root() -> Path:
    """Return the plugin/repository root three levels above this script."""
    parents = Path(__file__).resolve().parents
    return parents[3] if len(parents) > 3 else parents[-1]


def _base_python() -> Path:
    """Return the underlying base interpreter rather than an unrelated active venv."""
    candidate = Path(getattr(sys, "_base_executable", sys.executable))
    return candidate if candidate.is_file() else Path(sys.executable)


def venv_python(venv_dir: Path) -> Path:
    """Return the Python executable inside a virtual environment."""
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def cache_venv_dir() -> Path:
    """Return the persistent user-cache path for the managed virtual environment."""
    override = os.environ.get("PINEAPPLESLIDE_VENV", "").strip() or os.environ.get("SLIDEENGINE_VENV", "").strip()
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "pineappleslide" / "venv"


def install_target(root: Path) -> tuple[str, bool]:
    """Return `(spec, editable)` for installing PineappleSlide."""
    pyproject = root / "pyproject.toml"
    if pyproject.is_file() and (root / "src" / "slideengine").is_dir():
        return str(root), True
    return REMOTE_PACKAGE_URL, False


def compute_stamp(root: Path) -> str:
    """Compute a stable fingerprint so cached installs refresh when metadata changes."""
    spec, editable = install_target(root)
    digest = hashlib.sha256()
    digest.update(
        f"{spec}|editable={editable}|py={sys.version_info[0]}.{sys.version_info[1]}".encode("utf-8")
    )
    pyproject = root / "pyproject.toml"
    if editable and pyproject.is_file():
        digest.update(pyproject.read_bytes())
    return digest.hexdigest()


def can_import_slideengine(python_exe: Path) -> bool:
    """Return True if `python_exe` can import `slideengine.cli` cleanly (ignoring CWD)."""
    if not python_exe.is_file():
        return False
    probe_code = "import sys; sys.path = [p for p in sys.path if p not in ('', '.')]; import slideengine.cli"
    try:
        probe = subprocess.run(
            [str(python_exe), "-c", probe_code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return False
    return probe.returncode == 0


def _venv_usable(py: Path, require_pip: bool) -> bool:
    """Return True if `py` runs, matches the current Python minor version, and has pip if needed."""
    if not py.is_file():
        return False
    major, minor = sys.version_info[:2]
    check_code = f"import sys\nif sys.version_info[:2] != ({major}, {minor}):\n    raise SystemExit(1)\n"
    if require_pip:
        check_code += "import pip\n"
    try:
        probe = subprocess.run(
            [str(py), "-c", check_code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return False
    return probe.returncode == 0


def bootstrap_venv(venv_dir: Path, root: Path) -> Path:
    """Create or repair `venv_dir`, install PineappleSlide, and write the stamp on success."""
    if sys.version_info < MIN_PYTHON:
        raise RuntimeError(
            f"PineappleSlide requires Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+, "
            f"found {sys.version_info[0]}.{sys.version_info[1]} ({sys.executable})."
        )

    target, editable = install_target(root)
    py = venv_python(venv_dir)
    base_py = _base_python()
    uv = shutil.which("uv")
    stamp_file = venv_dir / STAMP_FILENAME

    sys.stderr.write(
        f"[pineappleslide] First-time setup: installing PineappleSlide into {venv_dir.as_posix()} ...\n"
    )
    sys.stderr.flush()
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    if stamp_file.exists():
        stamp_file.unlink(missing_ok=True)

    need_recreate = not _venv_usable(py, require_pip=not bool(uv))
    if uv:
        if need_recreate:
            subprocess.run([uv, "venv", "--clear", "--python", str(base_py), str(venv_dir)], check=True)
        install_cmd = [uv, "pip", "install", "--python", str(py)]
        if editable:
            install_cmd.append("-e")
        install_cmd.append(target)
        subprocess.run(install_cmd, check=True)
    else:
        if need_recreate:
            subprocess.run([str(base_py), "-m", "venv", "--clear", str(venv_dir)], check=True)
        install_cmd = [str(py), "-m", "pip", "install", "--disable-pip-version-check"]
        if editable:
            install_cmd.append("-e")
        install_cmd.append(target)
        subprocess.run(install_cmd, check=True)

    venv_dir.mkdir(parents=True, exist_ok=True)
    stamp_file.write_text(compute_stamp(root), encoding="utf-8")
    return py


def _read_stamp(stamp_file: Path) -> str | None:
    try:
        return stamp_file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def resolve_python(root: Path | None = None) -> Path:
    """Find or automatically bootstrap a Python interpreter with PineappleSlide installed."""
    root = repo_root() if root is None else root

    # 1. Already available in the active Python environment (with dependencies).
    try:
        import slideengine.cli  # noqa: F401
        return Path(sys.executable)
    except ImportError:
        pass

    # 2. Local repository `.venv` (instant reuse for checked-out repos).
    local_py = venv_python(root / ".venv")
    if can_import_slideengine(local_py):
        return local_py

    # 3. Persistent user-cache `.venv` (zero-setup for installed plugins/skills).
    cached_dir = cache_venv_dir()
    cached_py = venv_python(cached_dir)
    expected_stamp = compute_stamp(root)
    if (
        cached_py.is_file()
        and _read_stamp(cached_dir / STAMP_FILENAME) == expected_stamp
        and can_import_slideengine(cached_py)
    ):
        return cached_py

    return bootstrap_venv(cached_dir, root)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        py = resolve_python()
        result = subprocess.run([str(py), "-m", "slideengine", *args], check=False)
        return result.returncode
    except KeyboardInterrupt:
        return 130
    except subprocess.CalledProcessError as exc:
        sys.stderr.write(f"[pineappleslide] Automatic environment setup failed (exit {exc.returncode}).\n")
        return exc.returncode or 1
    except (OSError, RuntimeError) as exc:
        sys.stderr.write(f"[pineappleslide] {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
