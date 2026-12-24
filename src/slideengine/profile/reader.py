"""Reads the data file into raw cells. The one place a data file is opened.

A csv gives every cell as text; an xlsx gives typed cells (numbers, dates, text).
Turning cells into values is `columns.parse_cells`. Anything that would make the
table ambiguous stops here with the reason.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from ..specs import SpecError


def read_table(path: Path, encoding: str, sheet: str | int | None = None) -> tuple[pd.DataFrame, str]:
    """Return (raw cells with the header row as column names, source label).

    `sheet` is an xlsx sheet name or its 0-based position; None reads the first sheet.
    """
    path = Path(path)
    if not path.is_file():
        raise SpecError(f"data file not found: {path}")
    if path.stat().st_size == 0:
        raise SpecError(f"{path.name}: the file is empty (0 bytes)")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        if sheet is not None:
            raise SpecError(f"{path.name}: a csv file has no sheets (sheet {sheet!r} was asked for)")
        grid, source = _read_csv(path, encoding), path.name
    elif suffix == ".xlsx":
        grid, source = _read_xlsx(path, sheet)
    else:
        raise SpecError(f"{path.name}: unsupported data file type {suffix!r} (use .csv or .xlsx)")
    return _split_header(grid, path.name), source


def _read_csv(path: Path, encoding: str) -> pd.DataFrame:
    try:
        text = path.read_bytes().decode(encoding)
    except UnicodeDecodeError as exc:
        raise SpecError(
            f"{path.name}: the file is not UTF-8 text (byte {exc.start} cannot be decoded). "
            "Save it as UTF-8 csv and run again."
        ) from None
    try:
        return pd.read_csv(io.StringIO(text), header=None, dtype=str, keep_default_na=False, na_filter=False)
    except pd.errors.EmptyDataError:
        raise SpecError(f"{path.name}: the file has no rows") from None
    except pd.errors.ParserError as exc:
        raise SpecError(f"{path.name}: rows do not have the same number of cells ({exc})") from None


def _read_xlsx(path: Path, sheet: str | int | None = None) -> tuple[pd.DataFrame, str]:
    try:
        with pd.ExcelFile(path, engine="openpyxl") as book:
            sheets = book.sheet_names
            name = _sheet_name(path.name, sheets, sheet)
            grid = pd.read_excel(book, sheet_name=name, header=None, dtype=object)
    except SpecError:
        raise
    except Exception as exc:  # openpyxl raises several unrelated types for a broken workbook
        raise SpecError(f"{path.name}: cannot be opened as an Excel workbook ({exc})") from None
    # Excel keeps formatted-but-empty rows and columns; they are not data.
    grid = grid.dropna(axis=0, how="all").dropna(axis=1, how="all").reset_index(drop=True)
    source = path.name if len(sheets) == 1 else f"{path.name} [sheet: {name}]"
    return grid, source


def _sheet_name(file_name: str, sheets: list[str], sheet: str | int | None) -> str:
    if sheet is None:
        return sheets[0]
    if isinstance(sheet, int) and 0 <= sheet < len(sheets):
        return sheets[sheet]
    if sheet in sheets:
        return sheet
    raise SpecError(f"{file_name}: there is no sheet {sheet!r} (sheets: {', '.join(sheets)})")


def _split_header(grid: pd.DataFrame, file_name: str) -> pd.DataFrame:
    if grid.empty:
        raise SpecError(f"{file_name}: the file has no rows")
    names = ["" if pd.isna(cell) else str(cell).strip() for cell in grid.iloc[0]]
    blank = [str(i + 1) for i, name in enumerate(names) if not name]
    if blank:
        raise SpecError(f"{file_name}: column(s) {', '.join(blank)} have no name in the header row")
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise SpecError(
            f"{file_name}: column name(s) used more than once: {', '.join(repeated)}. "
            "Give every column its own name."
        )
    body = grid.iloc[1:].reset_index(drop=True)
    body.columns = names
    if body.empty:
        raise SpecError(f"{file_name}: the file has a header row but no data rows")
    return body
