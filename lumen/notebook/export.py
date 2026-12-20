"""
Notebook export: cells that rebuild an Answer's chart or data from its spec
with no LLM, the data files exported code reads, and text rendered so a
notebook shows it as typed. Specs are dumped with this module's own safe
dumper; nothing here registers representers process-wide.
"""
from __future__ import annotations

import re

from pathlib import Path, PurePath
from textwrap import dedent
from typing import Any

import nbformat
import numpy as np
import pandas as pd
import yaml

from markdown_it import MarkdownIt
from panel.pane.vega import ds_to_records  # Not exported by panel.ui.

from ..config import config
from ..pipeline import Pipeline
from ..serializers import Serializer
from ..views import View

# Raw HTML in the text is escaped, so in the output every ``<`` starts a tag
_MARKDOWN = MarkdownIt("gfm-like", {"html": False})
_TAG = re.compile(r"(<[^>]*>)")
_INERT = re.compile(r"[\\$\n]")


def _inert_char(match: re.Match) -> str:
    char = match.group(0)
    return "&#10;" if char == "\n" else f"<span>&#{ord(char)};</span>"


def inert_html(markup: str) -> str:
    """
    ``markup``, whose text must be HTML-escaped, as HTML that a notebook
    shows as typed, both as an output and inside a Markdown cell. Jupyter
    renders raw HTML there and typesets math, so the block is kept from
    MathJax and each backslash and dollar sign in its text becomes its own
    element, which no math delimiter can span. Line breaks become character
    references, so a Markdown cell holds the whole block as one HTML block.
    """
    parts = _TAG.split(markup)
    parts[::2] = [_INERT.sub(_inert_char, part) for part in parts[::2]]
    return f'<div class="tex2jax_ignore mathjax_ignore">{"".join(parts)}</div>'


def inert_markdown(text: str) -> str:
    """Markdown ``text`` rendered for a notebook: formatting kept, raw HTML and math shown as typed."""
    return inert_html(_MARKDOWN.render(text)) if text else ""


# NumPy dtype kinds a spec may hold: booleans, numbers, text, datetimes and
# objects, whose elements the dumper then represents one by one
_SPEC_KINDS = frozenset("biufUTMO")


class _SpecDumper(yaml.SafeDumper):
    """
    A safe dumper for component specs, so exported cells load them with
    ``yaml.safe_load``. Tuples become lists, paths absolute strings, NumPy
    values plain Python ones (datetimes as YAML timestamps, masked values
    as null), and text with line breaks a literal block. Anything else,
    including timedeltas, complex numbers and bytes, fails to dump instead
    of writing a Python tag.
    """

    def represent_str(self, data):
        if "\n" in data:
            return self.represent_scalar("tag:yaml.org,2002:str", data, style="|")
        return super().represent_str(data)

    def represent_tuple(self, data):
        return self.represent_list(list(data))

    def represent_path(self, data):
        return self.represent_str(str(Path(data).resolve()))

    def represent_numpy(self, data):
        if data.dtype.kind not in _SPEC_KINDS:
            raise yaml.representer.RepresenterError(f"cannot represent {data!r} in a spec")
        if isinstance(np.zeros(1, data.dtype).tolist()[0], np.generic):
            # Extended-precision floats stay NumPy scalars under tolist(), which would redispatch here forever
            raise yaml.representer.RepresenterError(f"cannot represent {data!r} in a spec")
        if data.dtype.kind == "M" and np.datetime_data(data.dtype)[0] in ("h", "m", "s", "ms", "ns", "ps", "fs", "as"):
            # Units finer than microseconds have no Python datetime, so tolist() gives ints
            data = data.astype("datetime64[us]")
        # tolist() keeps the shape of matrices and n-d arrays and turns masked values into None
        return self.represent_data(data.tolist())


_SpecDumper.add_representer(str, _SpecDumper.represent_str)
_SpecDumper.add_representer(tuple, _SpecDumper.represent_tuple)
_SpecDumper.add_multi_representer(PurePath, _SpecDumper.represent_path)
_SpecDumper.add_multi_representer(np.ndarray, _SpecDumper.represent_numpy)
_SpecDumper.add_multi_representer(np.generic, _SpecDumper.represent_numpy)


def dump_spec(spec: Any) -> str:
    """``spec`` as YAML that ``yaml.safe_load`` reads back; raises ``yaml.YAMLError`` for values it cannot represent."""
    return yaml.dump(spec, Dumper=_SpecDumper, sort_keys=False)


def make_md_cell(text: str):
    return nbformat.v4.new_markdown_cell(source=text)

def make_preamble(preamble: str, extensions: list[str] | None = None, title: str | None = None):
    if extensions is None:
        extensions = []
    if 'tabulator' not in extensions:
        extensions = ['tabulator'] + extensions
    exts = ', '.join([repr(ext) for ext in extensions])
    source = (preamble + dedent(
        f"""
        import yaml

        import lumen as lm
        import panel as pn

        pn.extension({exts})
        """
    )).strip()
    imports = nbformat.v4.new_code_cell(source=source)
    if title:
        return [make_md_cell(f'# {title}'), imports]
    return [imports]


def format_output(output: Any, spec: dict | None = None, load_spec: str = "yaml.safe_load(yaml_spec)"):
    """
    A notebook cell that rebuilds an output's Pipeline or View from its spec.

    ``spec`` replaces the component's own spec, and ``load_spec`` is the
    expression the cell uses to turn ``yaml_spec`` back into a dict.
    """
    ext = None
    code = []

    if hasattr(output, 'component') and hasattr(output.component, 'to_spec'):
        component = output.component
    elif hasattr(output, 'to_spec'):
        component = output
    else:
        return None, None

    with config.param.update(serializer='csv'):
        try:
            spec = dump_spec(component.to_spec() if spec is None else spec)
        except (TypeError, yaml.YAMLError):
            return None, None
    read_code = [
        # A repr, not a triple-quoted string, so no value in the data or SQL
        # can end the string and run as code
        f'yaml_spec = {spec!r}',
        f'spec = {load_spec}',
    ]
    if isinstance(component, Pipeline):
        code.extend([
            *read_code,
            'pipeline = lm.Pipeline.from_spec(spec)',
            'pipeline'
        ])
    elif isinstance(component, View):
        ext = getattr(component, '_extension', None)
        code.extend([
            *read_code,
            'view = lm.View.from_spec(spec)',
            'view'
        ])
    return nbformat.v4.new_code_cell(source='\n'.join(code)), ext


def _records(data: Any) -> Any:
    """
    A frame as JSON records, with missing values as null. JSON has no
    NaN, and in a stacked chart one NaN blanks every series at that x.
    Data that is not a frame, e.g. GeoJSON features, is returned as is.
    """
    records = ds_to_records(data)
    if records is None:
        return data
    return [
        {key: None if pd.api.types.is_scalar(value) and pd.isna(value) else value for key, value in row.items()}
        for row in records
    ]


def _table_files(spec: Any, files: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Swap each DataFrame serialized into a DuckDB source spec for a read of
    a Parquet file in the data folder, and return the serialized frames
    by file name, for the caller to write once the spec is known to export.
    Files are named by their table with anything but letters, digits, ``_``
    and ``-`` replaced, and numbered when another table has that name.
    """
    files = {} if files is None else files
    if isinstance(spec, list):
        for item in spec:
            _table_files(item, files)
        return files
    if not isinstance(spec, dict):
        return files
    if spec.get("type") == "duckdb":
        tables = spec.setdefault("tables", {})
        mirrors = spec.get("mirrors", {})
        frames = {**{t: v for t, v in mirrors.items() if isinstance(v, dict) and "serializer" in v},
                  **{t: v for t, v in tables.items() if isinstance(v, dict)}}
        taken = {name.lower() for name in files}
        for table, serialized in frames.items():
            base = re.sub(r"[^A-Za-z0-9_-]+", "_", str(table)).strip("_") or "table"
            stem, n = base, 1
            while f"{stem.lower()}.parquet" in taken:
                n += 1
                stem = f"{base}_{n}"
            taken.add(f"{stem.lower()}.parquet")
            files[f"{stem}.parquet"] = serialized
            # The script resolves $LUMEN_DATA to the data folder next to it
            tables[table] = f"SELECT * FROM read_parquet('$LUMEN_DATA/{stem}.parquet')"
            mirrors.pop(table, None)
    for value in spec.values():
        _table_files(value, files)
    return files


def _write_table_files(files: dict[str, Any], data_dir: Path) -> None:
    """Write the frames ``_table_files`` collected as Parquet files in ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, serialized in files.items():
        Serializer.deserialize(serialized).to_parquet(data_dir / name)
