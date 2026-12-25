"""
Parse uploaded or downloaded files (CSV, Parquet, JSON, Excel, HTML and
geospatial formats) into DataFrames for a DuckDB source.
"""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile

from dataclasses import dataclass, field
from html.parser import HTMLParser

import pandas as pd

from ..util import detect_file_encoding, normalize_table_name

_DISPLAY_NONE_RE = re.compile(r"display\s*:\s*none", re.IGNORECASE)
_MAX_HTML_COLSPAN = 256
_MAX_HTML_CELLS = 100_000


def _is_hidden_attrs(attrs: dict[str, str]) -> bool:
    if "hidden" in attrs:
        return True
    style = attrs.get("style", "")
    return bool(style and _DISPLAY_NONE_RE.search(style))


def _parse_span(value: str | None, limit: int) -> int:
    if not value:
        return 1
    digits = value.strip().lstrip("0")
    if not digits.isascii() or not digits.isdecimal():
        return 1
    return limit if len(digits) > len(str(limit)) else min(int(digits), limit)


class _HTMLTableParser(HTMLParser):
    """Pure-Python HTML table extractor compatible with pandas.read_html."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[dict[str, list[list[tuple[str, str, int, int]]]]] = []
        self._stack: list[dict] = []
        self._skip_depth = 0
        self._skip_tags: list[str] = []

    def _finish_cell(self, table: dict) -> None:
        cell = table["cell"]
        if cell is None:
            return
        text = " ".join("".join(cell["parts"]).split())
        table["row"].append((cell["tag"], text, cell["rowspan"], cell["colspan"]))
        table["cell"] = None

    def _finish_row(self, table: dict) -> None:
        self._finish_cell(table)
        row = table["row"]
        if row is not None:
            if row:
                table[table["section"]].append(row)
            table["row"] = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrib: dict[str, str] = {}
        for k, v in attrs:
            attrib.setdefault(k, "" if v is None else v)
        if self._skip_depth:
            if tag not in ("br", "hr", "img", "meta", "link", "input", "col", "area", "base", "embed", "param", "source", "track", "wbr"):
                self._skip_depth += 1
                self._skip_tags.append(tag)
            return
        if tag in ("style", "script") or _is_hidden_attrs(attrib):
            if tag not in ("br", "hr", "img", "meta", "link", "input", "col", "area", "base", "embed", "param", "source", "track", "wbr"):
                self._skip_depth = 1
                self._skip_tags = [tag]
            return
        if tag == "table":
            table = {
                "thead": [],
                "tbody": [],
                "tfoot": [],
                "section": "tbody",
                "row": None,
                "cell": None,
            }
            self.tables.append(table)
            self._stack.append(table)
            return
        if not self._stack:
            return
        table = self._stack[-1]
        if tag in ("thead", "tbody", "tfoot"):
            self._finish_row(table)
            table["section"] = tag
        elif tag == "tr":
            self._finish_row(table)
            table["row"] = []
        elif tag in ("td", "th"):
            if table["row"] is None:
                table["row"] = []
            self._finish_cell(table)
            table["cell"] = {
                "tag": tag,
                "parts": [],
                "rowspan": _parse_span(attrib.get("rowspan"), _MAX_HTML_CELLS),
                "colspan": _parse_span(attrib.get("colspan"), _MAX_HTML_COLSPAN),
            }
        elif tag == "br" and table["cell"] is not None:
            table["cell"]["parts"].append(" ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "br" and not self._skip_depth and self._stack and self._stack[-1]["cell"] is not None:
            self._stack[-1]["cell"]["parts"].append(" ")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth:
            if tag in self._skip_tags:
                while self._skip_tags:
                    popped = self._skip_tags.pop()
                    self._skip_depth -= 1
                    if popped == tag:
                        break
            return
        if not self._stack:
            return
        table = self._stack[-1]
        if tag == "table":
            self._finish_row(table)
            self._stack.pop()
        elif tag in ("thead", "tbody", "tfoot"):
            self._finish_row(table)
            table["section"] = "tbody"
        elif tag == "tr":
            self._finish_row(table)
        elif tag in ("td", "th") and table["cell"] is not None:
            self._finish_cell(table)

    def close(self) -> None:
        super().close()
        while self._stack:
            self._finish_row(self._stack.pop())
        self.tables = [t for t in self.tables if t["thead"] or t["tbody"] or t["tfoot"]]

    def handle_data(self, data: str) -> None:
        if self._skip_depth or not self._stack:
            return
        cell = self._stack[-1]["cell"]
        if cell is not None:
            cell["parts"].append(data)


def _expand_html_rows(rows: list[list[tuple[str, str, int, int]]]) -> list[list[str]]:
    if not rows:
        return []
    grid: list[list[str]] = [[] for _ in rows]
    occupied: dict[tuple[int, int], str] = {}
    n_rows = len(rows)
    total_cells = 0
    for r, row in enumerate(rows):
        c = 0
        for _tag, text, rowspan, colspan in row:
            while (r, c) in occupied:
                grid[r].append(occupied.pop((r, c)))
                c += 1
            height = min(rowspan, n_rows - r)
            width = min(colspan, _MAX_HTML_COLSPAN)
            total_cells += height * width
            if total_cells > _MAX_HTML_CELLS:
                raise ValueError("HTML table exceeds cell limit")
            for dr in range(height):
                for dc in range(width):
                    if dr == 0:
                        grid[r].append(text)
                    else:
                        occupied[(r + dr, c + dc)] = text
            c += width
        while (r, c) in occupied:
            grid[r].append(occupied.pop((r, c)))
            c += 1
    return grid


def _html_table_to_dataframe(table: dict[str, list[list[tuple[str, str, int, int]]]]) -> pd.DataFrame:
    thead = table["thead"]
    tbody = table["tbody"]
    tfoot = table["tfoot"]
    if not thead and tbody:
        split = 0
        while split < len(tbody) and all(cell[0] == "th" for cell in tbody[split]):
            split += 1
        if split:
            thead = tbody[:split]
            tbody = tbody[split:]
    head = _expand_html_rows(thead)
    body = _expand_html_rows(tbody)
    foot = _expand_html_rows(tfoot)
    all_rows = head + body + foot
    if not all_rows:
        return pd.DataFrame()
    width = max(len(r) for r in all_rows)
    padded = [r + [""] * (width - len(r)) for r in all_rows]
    header: int | list[int] | None = None
    if head:
        if len(head) == 1:
            header = 0
        else:
            non_empty = [i for i, r in enumerate(head) if any(cell for cell in r)]
            header = non_empty or 0
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerows(padded)
    buf.seek(0)
    return pd.read_csv(buf, header=header, skip_blank_lines=False)


def read_html_tables(content: str | bytes, base_alias: str) -> dict[str, pd.DataFrame]:
    """
    Parse HTML content and return all tables as a dict of {table_name: DataFrame}.

    Parameters
    ----------
    content : str | bytes
        HTML content to parse.
    base_alias : str
        Base name for tables. Single table uses this directly; multiple tables
        get suffixed as ``{base_alias}_table0``, ``{base_alias}_table1``, etc.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping of table names to DataFrames.

    Raises
    ------
    ValueError
        If no HTML tables are found.
    """
    if isinstance(content, bytes):
        content = content.decode(detect_file_encoding(content))
    parser = _HTMLTableParser()
    parser.feed(content)
    parser.close()
    tables = [_html_table_to_dataframe(t) for t in parser.tables]
    if not tables:
        raise ValueError("No HTML tables found")
    if len(tables) == 1:
        return {base_alias: tables[0]}
    return {f"{base_alias}_table{i}": df for i, df in enumerate(tables)}


def read_json_to_dataframe(content: str | bytes) -> pd.DataFrame:
    """
    Parse JSON content into a DataFrame, handling common API response patterns.

    Supports:
    - JSON arrays of objects
    - JSON objects with nested data keys (data, records, rows, items, results)
    - Single JSON objects (converted to single-row DataFrame)

    Parameters
    ----------
    content : str | bytes
        JSON content to parse.

    Returns
    -------
    pd.DataFrame
        Parsed DataFrame.

    Raises
    ------
    ValueError
        If JSON structure is unsupported.
    """
    if isinstance(content, bytes):
        content = content.decode(detect_file_encoding(content))
    data = json.loads(content)

    if isinstance(data, list):
        return pd.json_normalize(data)
    if isinstance(data, dict):
        for key in ("data", "records", "rows", "items", "results"):
            if key in data and isinstance(data[key], list):
                return pd.json_normalize(data[key])
        return pd.DataFrame([data])
    raise ValueError(f"Unsupported JSON root type: {type(data).__name__}")


@dataclass
class FileReadResult:
    """Result of parsing a file into DataFrames."""

    tables: dict[str, pd.DataFrame]
    """Mapping of table names to DataFrames."""

    source_params: dict = field(default_factory=dict)
    """Extra params for ``DuckDBSource`` (e.g. spatial initializers)."""

    conversions: dict[str, str] = field(default_factory=dict)
    """Per-table SQL to execute after registering the DataFrame as
    ``{table}_temp``.  When present the caller should:

    1. ``conn.register(f"{table}_temp", df_rel)``
    2. ``conn.execute(conversion)``
    3. ``conn.unregister(f"{table}_temp")``
    """


def read_file_to_dataframes(
    file_obj: io.BytesIO | io.StringIO,
    extension: str,
    *,
    alias: str = "data",
    **read_kwargs,
) -> FileReadResult | None:
    """
    Parse a file object into one or more DataFrames.

    Handles CSV, Parquet, JSON, Excel (single or all sheets), HTML
    (all tables), and geospatial formats (GeoJSON, WKT, zipped
    shapefiles).  Returns ``None`` for unrecognised extensions.

    Parameters
    ----------
    file_obj : io.BytesIO | io.StringIO
        Seekable file-like object.
    extension : str
        Lowercase extension without dot (e.g. ``"csv"``).
    alias : str
        Base table name.  Single-result formats use this directly;
        multi-result formats append a suffix.
    **read_kwargs
        Passed through to the underlying reader.  Common examples:
        ``sheet_name`` for Excel files, ``sep`` for CSV.

    Returns
    -------
    FileReadResult | None
    """
    file_obj.seek(0)
    sheet = read_kwargs.pop("sheet_name", None)

    # ── single-DataFrame formats ──────────────────────────────────────────
    if extension == "csv":
        csv_kwargs = {"parse_dates": True, "sep": None, "engine": "python"}
        csv_kwargs.update(read_kwargs)
        # detect the encoding so non-UTF-8 files (e.g. latin-1) parse
        csv_kwargs.setdefault("encoding", detect_file_encoding(file_obj))
        df = pd.read_csv(file_obj, **csv_kwargs)
        return FileReadResult(tables={alias: df})

    if extension in ("parq", "parquet"):
        return FileReadResult(tables={alias: pd.read_parquet(file_obj, **read_kwargs)})

    if extension == "json":
        content = file_obj.read()
        return FileReadResult(tables={alias: read_json_to_dataframe(content)})

    # ── Excel (single sheet or all sheets) ────────────────────────────────
    if extension == "xlsx":
        if sheet is not None:
            df = pd.read_excel(file_obj, sheet_name=sheet, **read_kwargs)
            return FileReadResult(tables={alias: df})
        # Read all sheets
        sheets = pd.read_excel(file_obj, sheet_name=None, **read_kwargs)
        if len(sheets) == 1:
            return FileReadResult(tables={alias: next(iter(sheets.values()))})
        tables = {
            f"{alias}_{normalize_table_name(name)}": df
            for name, df in sheets.items()
        }
        return FileReadResult(tables=tables)

    # ── HTML tables ───────────────────────────────────────────────────────
    if extension in ("html", "htm"):
        content = file_obj.read()
        return FileReadResult(tables=read_html_tables(content, alias))

    # ── Geospatial (GeoJSON / WKT / zipped shapefile) ─────────────────────
    if extension in ("geojson", "wkt", "zip"):
        return read_geo_file(file_obj, extension, alias)

    return None


def read_geo_file(
    file_obj: io.BytesIO, extension: str, alias: str,
) -> FileReadResult:
    """Parse a geospatial file, returning WKB geometry + conversion SQL."""
    if extension == "zip":
        with zipfile.ZipFile(file_obj) as zf:
            has_shapefile = any(f.filename.endswith("shp") for f in zf.filelist)
        if not has_shapefile:
            raise ValueError("ZIP file does not contain a shapefile (.shp)")
        file_obj.seek(0)

    import geopandas as gpd

    geo_df = gpd.read_file(file_obj)
    if geo_df.empty:
        raise ValueError("Geospatial file contains no features")

    df = pd.DataFrame(geo_df)
    df["geometry"] = geo_df["geometry"].to_wkb()

    cols = ", ".join(f'"{c}"' for c in df.columns if c != "geometry")
    # A TEMP table is scoped to the creating connection, so it would be
    # invisible to the cursors DuckDBSource opens when querying.
    conversion = (
        f"CREATE TABLE {alias} AS SELECT {cols}, "
        f"ST_GeomFromWKB(geometry) as geometry FROM {alias}_temp"
    )

    return FileReadResult(
        tables={alias: df},
        source_params={
            "initializers": ["INSTALL spatial;\nLOAD spatial;"],
            # DuckDB stores geometry without a CRS, so carry the source CRS
            # through for DuckDBSource to reapply after the WKB roundtrip.
            "geometry_crs": str(geo_df.crs) if geo_df.crs is not None else None,
        },
        conversions={alias: conversion},
    )
