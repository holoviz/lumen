from __future__ import annotations

import asyncio
import datetime
import io
import json
import re
import zipfile

from collections.abc import Iterable
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urlparse

import httpx
import pandas as pd

from ....util import detect_file_encoding, normalize_table_name
from .constants import (
    CONTENT_TYPE_TO_EXTENSION, METADATA_EXTENSIONS, TABLE_EXTENSIONS,
    DownloadConfig,
)

_VALID_EXTENSIONS = TABLE_EXTENSIONS + METADATA_EXTENSIONS


# ─────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

def format_bytes(bytes_size: int) -> str:
    """Human-readable byte size string."""
    if bytes_size == 0:
        return "0 B"
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while bytes_size >= 1024 and i < len(size_names) - 1:
        bytes_size /= 1024.0
        i += 1
    return f"{bytes_size:.1f} {size_names[i]}"


# ─────────────────────────────────────────────────────────────────────────────
# Filename extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_filename_from_url(url: str) -> tuple[str, bool]:
    """
    Extract a filename from a URL, falling back to a hash-based name.

    Returns
    -------
    tuple[str, bool]
        ``(filename, extension_was_guessed)`` — second value is True if we
        defaulted to an extension rather than finding one in the URL.
    """
    parsed = urlparse(url)
    filename = parsed.path.split("/")[-1] if parsed.path else "downloaded_file"

    if "?" in filename:
        filename = filename.split("?")[0]

    current_ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if current_ext not in _VALID_EXTENSIONS:
        query_params = parse_qs(parsed.query)
        format_param = query_params.get("format", [None])[0]
        if format_param and format_param.lower() in _VALID_EXTENSIONS:
            base_name = filename.rsplit(".", 1)[0] if "." in filename else filename
            filename = f"{base_name}.{format_param.lower()}"
            return filename, False

    if not filename or "." not in filename:
        filename = f"data_{abs(hash(url)) % DownloadConfig.DEFAULT_HASH_MODULO}"
        return filename, True

    return filename, False


def unique_document_filename(filename: str, existing: Iterable[str]) -> str:
    """Return a unique document filename by appending a numeric suffix on collision."""
    existing_set = set(existing)
    if filename not in existing_set:
        return filename

    if "." in filename:
        stem, ext = filename.rsplit(".", 1)
        suffix = f".{ext}"
    else:
        stem, suffix = filename, ""

    counter = 1
    candidate = f"{stem}_{counter}{suffix}"
    while candidate in existing_set:
        counter += 1
        candidate = f"{stem}_{counter}{suffix}"
    return candidate


def extract_metadata_content(file_obj: io.BytesIO | io.StringIO, extension: str) -> str:
    """Extract readable text content from a metadata or document stream."""
    file_obj.seek(0)
    ext = extension.lstrip(".").lower()
    if ext in ("md", "txt", "yaml", "yml", "json"):
        raw = file_obj.read()
        if isinstance(raw, bytes):
            encoding = detect_file_encoding(raw)
            content = raw.decode(encoding, errors="replace")
        else:
            content = raw
        if ext == "json":
            try:
                return json.dumps(json.loads(content), indent=2)
            except json.JSONDecodeError:
                return content
        return content
    from ...config import get_markitdown

    return get_markitdown().convert_stream(file_obj, file_extension=ext).text_content


def extract_filename_from_headers(
    response_headers: dict, default_filename: str, extension_was_guessed: bool = False
) -> str:
    """Refine a filename using Content-Disposition or Content-Type headers."""
    if "content-disposition" in response_headers:
        cd = response_headers["content-disposition"]
        matches = re.findall('filename="?([^"]+)"?', cd)
        if matches and "." in matches[0]:
            return matches[0]

    current_ext = default_filename.rsplit(".", 1)[-1].lower() if "." in default_filename else ""

    # Only trust URL extension if it wasn't guessed
    if current_ext in _VALID_EXTENSIONS and not extension_was_guessed:
        return default_filename

    content_type_raw = response_headers.get("content-type", "")
    if not content_type_raw:
        return default_filename

    content_type = content_type_raw.lower().split(";")[0].strip()
    ext = CONTENT_TYPE_TO_EXTENSION.get(content_type)
    if ext is None:
        return default_filename

    base_name = default_filename.rsplit(".", 1)[0] if "." in default_filename else default_filename
    return f"{base_name}.{ext}"


# ─────────────────────────────────────────────────────────────────────────────
# Error formatting
# ─────────────────────────────────────────────────────────────────────────────

def format_download_error(error: Exception) -> str:
    """Consistent download error message."""
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}: {error!s}"
    if isinstance(error, httpx.RequestError):
        return f"Network error: {error!s}"
    if isinstance(error, asyncio.TimeoutError):
        return f"Download timeout ({DownloadConfig.TIMEOUT_SECONDS}s exceeded)"
    if isinstance(error, asyncio.CancelledError):
        return "Download cancelled"
    return f"Download failed: {error!s}"


# ─────────────────────────────────────────────────────────────────────────────
# Data serialization / normalization
# ─────────────────────────────────────────────────────────────────────────────

def serialize_param_value(val):
    """Serialize date/datetime values to ISO strings for API requests."""
    if isinstance(val, datetime.date):
        return val.isoformat()
    return val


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
    tables = pd.read_html(io.StringIO(content))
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
        zf = zipfile.ZipFile(file_obj)
        if not any(f.filename.endswith("shp") for f in zf.filelist):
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


def normalize_json_response(data) -> pd.DataFrame:
    """
    Flatten a JSON API response into a DataFrame.

    Handles GeoJSON feature collections, nested ``properties`` dicts
    (common in weather.gov), plain dicts, and lists.
    """
    if not isinstance(data, (dict, list)):
        return pd.DataFrame({"response": [str(data)]})

    if isinstance(data, list):
        return pd.json_normalize(data) if data else pd.DataFrame()

    # GeoJSON: extract features
    if "features" in data and isinstance(data["features"], list):
        features = data["features"]
        if not features:
            return pd.DataFrame()
        return pd.json_normalize([
            {**f.get("properties", {}), "geometry": str(f.get("geometry", ""))}
            for f in features
        ])

    # Nested properties (common in weather.gov)
    if "properties" in data and isinstance(data["properties"], dict):
        props = data["properties"]
        if "periods" in props and isinstance(props["periods"], list):
            return pd.json_normalize(props["periods"])
        return pd.json_normalize([props])

    return pd.json_normalize([data])


# ─────────────────────────────────────────────────────────────────────────────
# Progress helpers
# ─────────────────────────────────────────────────────────────────────────────

def _show_progress(progress, variant: str, message: str, value=None):
    if progress is None:
        return
    progress.description.visible = True
    progress.description.object = message
    progress.bar.variant = variant
    if value is not None:
        progress.bar.value = value
    progress.bar.visible = True


def _hide_progress(progress):
    if progress is None:
        return
    progress.bar.visible = False
    progress.description.visible = False


def _update_progress(progress, filename: str, downloaded_size: int, total_size: int):
    """Update progress bar with current download state."""
    if progress is None:
        return
    if total_size > 0:
        pct = min((downloaded_size / total_size) * 100, 100)
        progress.bar.value = pct
        progress.description.object = (
            f"Downloading {filename}: "
            f"{format_bytes(downloaded_size)}/{format_bytes(total_size)}"
        )
    else:
        progress.description.object = (
            f"Downloading {filename}: {format_bytes(downloaded_size)}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Download
# ─────────────────────────────────────────────────────────────────────────────

async def download_file(
    url: str,
    progress=None,
) -> tuple[str | None, bytes | None, str | None]:
    """
    Download a file from a URL with optional progress reporting.

    Parameters
    ----------
    url : str
        The URL to download.
    progress : Progress, optional
        A ``Progress`` instance (from ``ingest.progress``).  When provided,
        the bar and description are updated during download and hidden on
        completion.  When ``None`` the download is silent.

    Returns
    -------
    tuple[str | None, bytes | None, str | None]
        ``(filename, content_bytes, error_message)``
        On success: ``(filename, bytes, None)``
        On failure: ``(None, None, error_string)``
    """
    try:
        filename, extension_was_guessed = extract_filename_from_url(url)

        async with httpx.AsyncClient(timeout=DownloadConfig.TIMEOUT_SECONDS) as client:
            async with client.stream("GET", url) as response:
                response.raise_for_status()

                filename = extract_filename_from_headers(
                    dict(response.headers), filename, extension_was_guessed,
                )
                content_length = response.headers.get("content-length")

                if content_length:
                    total_size = int(content_length)
                    _show_progress(progress, "determinate", f"Downloading {filename}…", value=0)
                else:
                    total_size = 0
                    _show_progress(progress, "indeterminate", f"Downloading {filename}…")

                downloaded_data = io.BytesIO()
                downloaded_size = 0
                chunk_count = 0
                size_mismatch_detected = False

                async for chunk in response.aiter_bytes(DownloadConfig.CHUNK_SIZE):
                    if asyncio.current_task().cancelled():
                        raise asyncio.CancelledError()

                    downloaded_data.write(chunk)
                    downloaded_size += len(chunk)
                    chunk_count += 1

                    if not size_mismatch_detected and total_size > 0 and downloaded_size > total_size:
                        total_size = 0
                        size_mismatch_detected = True

                    if chunk_count % DownloadConfig.PROGRESS_UPDATE_INTERVAL == 0:
                        _update_progress(progress, filename, downloaded_size, total_size)

                    await asyncio.sleep(0)

                # Final progress update
                if progress is not None:
                    if total_size > 0:
                        progress.bar.value = min((downloaded_size / total_size) * 100, 100)
                        progress.description.object = (
                            f"Downloaded {filename}: "
                            f"{format_bytes(downloaded_size)}/{format_bytes(total_size)}"
                        )
                    else:
                        progress.bar.value = 100
                        progress.description.object = (
                            f"Downloaded {filename}: {format_bytes(downloaded_size)}"
                        )

                downloaded_data.seek(0)
                content = downloaded_data.read()
                _hide_progress(progress)
                return filename, content, None

    except asyncio.CancelledError:
        _hide_progress(progress)
        return None, None, format_download_error(asyncio.CancelledError())
    except Exception as e:
        _hide_progress(progress)
        return None, None, format_download_error(e)
