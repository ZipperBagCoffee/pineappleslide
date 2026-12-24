"""Shared writers for the example data scripts: byte-stable CSV and YAML output.

Standard library only, so each make_data.py needs nothing beyond numpy and pandas.
The output must be identical byte for byte on every run, so nothing here depends
on how a library happens to print a float or end a line.
"""

from __future__ import annotations

import json
import numbers
import re
import sys
from pathlib import Path
from typing import Any

_PLAIN_KEY = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
# Words YAML 1.1 reads as booleans or null when left unquoted.
_YAML_WORDS = {"true", "false", "yes", "no", "on", "off", "null", "y", "n"}


def target_dir(script_file: str) -> Path:
    """Folder to write into: the one command line argument, or the script's own folder."""
    if len(sys.argv) > 2:
        raise SystemExit("usage: make_data.py [output_folder]")
    out = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(script_file).resolve().parent
    if not out.is_dir():
        raise SystemExit(f"output folder not found: {out}")
    return out


def fixed(values: Any, decimals: int) -> list[str]:
    """Numbers as text with a fixed number of decimals; a missing value (NaN) becomes an empty cell."""
    return ["" if v != v else f"{v:.{decimals}f}" for v in values]


def write_csv(frame: Any, path: Path) -> None:
    """Write a pandas frame as UTF-8 CSV with LF line ends.

    Float columns are refused: the caller formats them with `fixed` first, so the
    bytes do not depend on a library's float printing.
    """
    floats = [name for name, dtype in frame.dtypes.items() if dtype.kind == "f"]
    if floats:
        raise ValueError(f"format these float columns with fixed() before writing: {floats}")
    text = frame.to_csv(index=False, lineterminator="\n")
    Path(path).write_bytes(text.encode("utf-8"))


# ---------------------------------------------------------------- YAML

def _scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, numbers.Integral):        # also numpy integers
        return str(int(value))
    if isinstance(value, numbers.Real):            # also numpy floats
        value = float(value)
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("NaN and infinity cannot be written to expected.yaml")
        text = repr(value)
        if "e" in text or "E" in text:          # YAML 1.1 readers want a plain decimal
            text = f"{value:.12f}".rstrip("0")
            text += "0" if text.endswith(".") else ""
        return text
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)   # a JSON string is a valid YAML double-quoted string
    raise TypeError(f"cannot write {type(value).__name__} to YAML: {value!r}")


def _key(key: Any) -> str:
    if not isinstance(key, str):
        raise TypeError(f"YAML keys must be text, got {key!r}")
    if _PLAIN_KEY.match(key) and key.lower() not in _YAML_WORDS:
        return key
    return json.dumps(key, ensure_ascii=False)


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (bool, str, numbers.Real))


def _lines(value: Any, indent: int) -> list[str]:
    pad = " " * indent
    if isinstance(value, dict):
        out: list[str] = []
        for key, item in value.items():
            if _is_scalar(item):
                out.append(f"{pad}{_key(key)}: {_scalar(item)}")
            elif isinstance(item, list) and all(_is_scalar(x) for x in item):
                out.append(f"{pad}{_key(key)}: [{', '.join(_scalar(x) for x in item)}]")
            elif isinstance(item, dict) and not item:
                out.append(f"{pad}{_key(key)}: {{}}")
            else:
                out.append(f"{pad}{_key(key)}:")
                out.extend(_lines(item, indent + 2))
        return out
    if isinstance(value, list):
        out = []
        for item in value:
            if _is_scalar(item):
                out.append(f"{pad}- {_scalar(item)}")
            elif isinstance(item, dict) and item:
                inner = _lines(item, indent + 2)
                out.append(f"{pad}- {inner[0].lstrip()}")
                out.extend(inner[1:])
            else:
                raise TypeError("a list may hold plain values or non-empty mappings only")
        return out
    raise TypeError(f"cannot write {type(value).__name__} to YAML")


def dump_yaml(data: dict[str, Any]) -> str:
    """A mapping as block-style YAML text; keys keep their order."""
    return "\n".join(_lines(data, 0)) + "\n"


def write_yaml(data: dict[str, Any], path: Path, header: str) -> None:
    comment = "".join(f"# {line}\n" for line in header.splitlines())
    Path(path).write_bytes((comment + dump_yaml(data)).encode("utf-8"))


GENERATED_HEADER = (
    "Written by make_data.py in this folder. Do not edit by hand: change the script and run it again.\n"
    "truth = the values the data was generated from; realized = what data.csv actually holds."
)
