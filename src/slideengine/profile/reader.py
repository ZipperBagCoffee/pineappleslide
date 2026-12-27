"""The one table a question of `quick` or a section of `compose` is about, as `run` and `inspect` read it too (author/brief.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..specs import SpecError


def read_table(path: Path, encoding: str | None = None, sheet: str | int | None = None) -> tuple[pd.DataFrame, str, list[str]]:
    """The table, where it came from, and what the file did not tell about how to read it. `sheet` is the name of a sheet (or of one of the
    tables of a json file) or its 0-based position; None takes the first that holds a table."""
    from ..author.brief import read_file            # imported here: it reads through profile.columns, which loads this package
    path = Path(path)
    parts = read_file(path, encoding)
    names = [part.sheet for part in parts]
    if sheet is None:
        part = next((part for part in parts if len(part.table)), parts[0])
    elif names == [None]:
        raise SpecError(f"{path.name}: this kind of file has no sheets (sheet {sheet!r} was asked for)")
    elif sheet in names or isinstance(sheet, int) and 0 <= sheet < len(parts):
        part = parts[sheet if isinstance(sheet, int) else names.index(sheet)]
    else:
        raise SpecError(f"{path.name}: there is no sheet {sheet!r} (sheets: {', '.join(names)})")
    if part.table.empty:
        raise SpecError(f"{path.name}: there are no rows below the header")
    return part.table, path.name if len(parts) == 1 else f"{path.name} [sheet: {part.sheet}]", part.guessed
