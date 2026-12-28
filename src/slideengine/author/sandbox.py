"""Runs code the model wrote, behind two walls.

The first reads the code and refuses it when it names anything outside a short list (`problems_in`). The second is the
process it runs in (runner.py): before the code starts, that process gives up the network, other programs and every file
outside its own temporary folder, and it has limited time and memory. The code gets tables and returns plain data.
"""

from __future__ import annotations

import ast
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from ..draw import kit
from ..specs import SpecError

RUNNER = Path(__file__).with_name("runner.py")

MODULES = {"numpy", "pandas", "scipy", "statsmodels", "sklearn", "matplotlib", "math", "cmath", "statistics", "datetime",
           "calendar", "collections", "itertools", "functools", "operator", "re", "string", "textwrap", "fractions",
           "decimal", "random", "heapq", "bisect", "dataclasses", "typing", "enum", "colorsys", "warnings", "copy"}
# Parts of those libraries that read or write files, start programs or reach the network.
CLOSED_MODULES = {"io", "ctypeslib", "f2py", "distutils", "testing", "datasets", "backends", "tests", "_testing", "externals",
                  "animation", "sphinxext", "weave"}
CLOSED_NAMES = {"open", "exec", "eval", "compile", "input", "breakpoint", "globals", "locals", "vars", "getattr", "setattr",
                "delattr", "help", "exit", "quit", "memoryview"}
CLOSED_ATTRIBUTES = CLOSED_MODULES | {
    "os", "sys", "subprocess", "shutil", "socket", "builtins", "importlib", "ctypes", "pathlib", "pickle", "tempfile",
    "load", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile", "memmap",
    "DataSource", "savefig", "imread", "imsave", "show", "eval", "print_figure", "print_png", "register_cmap",
    "gi_frame", "f_globals", "f_locals", "f_builtins", "tb_frame", "cr_frame", "func_globals"}
SPECIAL_NAME = re.compile(r"(?<![A-Za-z0-9])__\w+?__(?![A-Za-z0-9])")        # of Python itself, such as __class__; a column "temp__c" is none
OPEN_TO = {"to_numpy", "to_dict", "to_list", "to_frame", "to_datetime", "to_timedelta", "to_numeric", "to_period",
           "to_timestamp", "to_series", "to_flat_index", "to_records", "to_string", "to_rgb", "to_rgba", "to_rgba_array",
           "to_hex", "to_offset", "to_pydatetime"}


def problems_in(source: str, entry: str) -> list[str]:
    """Why this code may not run: one line per reason, empty when it may. `entry` is the function it must define."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as error:
        return [f"the code is not valid Python: {error}"]
    found: list[str] = []
    if not any(isinstance(node, ast.FunctionDef) and node.name == entry for node in tree.body):
        found.append(f"the code must define a function named {entry} at the top level")
    for node in ast.walk(tree):
        line = f"line {getattr(node, 'lineno', '?')}"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names]
            paths = names if isinstance(node, ast.Import) else [f"{node.module or ''}.{name}" for name in names]
            for path in paths:
                parts = path.split(".")
                if (isinstance(node, ast.ImportFrom) and node.level) or parts[0] not in MODULES or set(parts) & CLOSED_ATTRIBUTES \
                        or "*" in parts or any(part.startswith("_") for part in parts):
                    found.append(f"{line}: import of {path} is not allowed (allowed: {', '.join(sorted(MODULES))})")
        elif isinstance(node, ast.Name) and (node.id in CLOSED_NAMES or node.id.startswith("__")):
            found.append(f"{line}: {node.id} is not allowed")
        elif isinstance(node, ast.Attribute):
            name = node.attr
            if name != "__name__" and (name.startswith("_") or name in CLOSED_ATTRIBUTES or name.startswith("read_")        # a name is only a text
                                       or name.startswith("to_") and name not in OPEN_TO):
                found.append(f"{line}: .{name} is not allowed")
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name.startswith("__") and node.name != "__init__":
            found.append(f"{line}: {node.name} is not allowed")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and (special := SPECIAL_NAME.search(node.value)):
            found.append(f"{line}: {special.group()} is not allowed, not even in a text")
    return list(dict.fromkeys(found))


def _imports(source: str) -> list[str]:
    """Modules the code imports, loaded before the process is closed off."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            found.append(node.module)
    return list(dict.fromkeys(found))


def _environment() -> dict[str, str]:
    """Only what Python needs to start: nothing of the person's own settings, keys or tokens."""
    import matplotlib
    kept = {name: os.environ[name] for name in ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")
            if name in os.environ}
    threads = {name: "2" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "LOKY_MAX_CPU_COUNT")}
    return {**kept, **threads, "MPLCONFIGDIR": matplotlib.get_configdir()}


def run(task: str, source: str, given: dict[str, Any], limits: dict[str, Any], *, entry: str,
        picture: Path | None = None, **job: Any) -> dict[str, Any]:
    """Run `source` and return {"ok": True, "result": …} or {"ok": False, "error": …}, both with "printed".

    `given` is what the code works on (tables, facts). `picture` is where a drawn picture is put. `job` goes to the runner.
    """
    if problems := problems_in(source, entry):
        return {"ok": False, "refused": True, "error": "\n".join(problems), "printed": ""}
    folder = Path(tempfile.mkdtemp(prefix="slideengine-code-"))
    try:
        (folder / "job.json").write_text(json.dumps({
            "task": task, "code": source, "imports": _imports(source), "memory_mb": limits["memory_mb"],
            "kit": str(Path(kit.__file__).resolve()) if picture else None, **job}, ensure_ascii=False), encoding="utf-8")
        (folder / "input.pkl").write_bytes(pickle.dumps(given))
        try:
            done = subprocess.run([sys.executable, "-I", "-X", "utf8", str(RUNNER), str(folder)], cwd=folder, env=_environment(),
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  timeout=limits["seconds"])
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"the code did not finish within {limits['seconds']} seconds", "printed": ""}
        answer = folder / "answer.json"
        if not answer.is_file():
            said = done.stderr.strip()[-600:]
            return {"ok": False, "error": f"the code ended the process (exit code {done.returncode}), possibly because it needed "
                                          f"more than {limits['memory_mb']} MB of memory. {said}".strip(), "printed": ""}
        result = json.loads(answer.read_text(encoding="utf-8"))
        if picture and (folder / "picture.png").is_file():
            picture.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / "picture.png", picture)
        return result
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def run_file(path: Path, limits: dict[str, Any]) -> None:
    """Run a generated script that holds such code, closed off in its own folder. Its code was checked when it was written."""
    path = Path(path).resolve()
    try:
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", str(RUNNER), "--file", str(path), str(limits["memory_mb"])], cwd=path.parent,
                              env=_environment(), stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=limits["seconds"])
    except subprocess.TimeoutExpired:
        raise SpecError(f"{path.name} did not finish within {limits['seconds']} seconds") from None
    if done.returncode != 0:
        raise SpecError(f"{path.name} failed (exit {done.returncode}):\n{done.stderr.strip()[-2000:]}")
