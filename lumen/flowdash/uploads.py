"""
Data files people upload to a Lumen FlowDash app.

An admin turns uploads on in the admin view's Uploads section, which
writes the project file's ``uploads:`` section:

    uploads:
      enabled: true
      groups: [analysts]       # who may upload; empty or left out: everyone who can open the app
      formats: [csv, xlsx]     # left out: every registered file type
      max_mb: 100

People who may upload then get an Add data button in the dashboard bar
and in the Data section's tables (or the admin view's Catalog, for admins,
where there is no Data section). An uploaded file becomes a source
of its own, named by the table name the uploader picks, that every
session's dashboards, component list and assistant can use, and that the
catalog lists with who uploaded it and when; the catalog's assistant
switch applies to its tables like to any other.

The files are kept beside the project file, in an ``uploads`` folder: each
upload in a folder named by its stable id, and ``manifest.json`` listing
them with who uploaded each, when, and its checksum. They are read again
when the app starts. Deleting an upload, which its uploader or an admin
may, moves its folder to ``uploads/.trash``, where it stays for
``TRASH_DAYS`` days, so a backup taken shortly before stays consistent and
``Uploads.recover`` can bring it back; only an admin can recover one.

A file is read by the upload handler registered for its extension. A
handler has the signature of Lumen AI's ``upload_handlers``:

    handler(context: dict, file: BinaryIO, alias: str, filename: str) -> Source | None

``alias`` is the source's ref and the table name the uploader picked,
``filename`` the uploaded file's name with its extension, and ``context``
holds the stored file's ``path`` (named ``data.<extension>``, never by
the uploaded name), the upload's own ``directory`` for any
files the handler derives from it, and the Excel ``sheet`` picked, if
any. CSV, TSV, Parquet, JSON, JSON Lines and Excel are registered here;
a package adds a type with ``register_upload_handler``, an entry point in
the ``lumen.upload_handlers`` group named by the extension, or an app
with ``build_routes(upload_handlers={"h5ad": handler})``.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import functools
import hashlib
import io
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import typing as t
import uuid
import weakref

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from importlib.util import find_spec
from pathlib import Path

import panel as pn
import param

from ..sources.base import Source, source_root
from .access import is_admin
from .project import (
    Problem, Project, ProjectError, Section, register_section,
)

if t.TYPE_CHECKING:
    from .connectors import Configured, Connector
    from .metadata import DescriptionStore

logger = logging.getLogger(__name__)

SECTION = "uploads"

# The key of the editor context the host puts its ``Uploads`` in.
UPLOADS_KEY = "lumen.uploads"

ENTRY_POINT_GROUP = "lumen.upload_handlers"

UPLOAD_DIR = "uploads"
MANIFEST = "manifest.json"
STORED_STEM = "data"
# Where deleted uploads wait, inside the uploads folder, and for how many days, so a backup
# taken shortly before a delete stays consistent and a delete by mistake can be undone.
TRASH = ".trash"
TRASH_DAYS = 30

DEFAULT_MAX_MB = 100

# Rows read from each table of an upload to check it before it is kept.
_CHECK_ROWS = 1

UploadHandler = Callable[[dict[str, t.Any], t.BinaryIO, str, str], "Source | None"]


class UploadError(ValueError):
    """Why an upload was refused or could not be read, to show the person uploading."""


# ---------------------------------------------------------------------------
# File types


@dataclass(frozen=True)
class UploadFormat:
    """A file type people may upload, by its extension, and the handler that reads it into a source."""

    extension: str
    label: str
    handler: UploadHandler
    requires: tuple[str, ...] = ()
    """Modules the handler needs; without them the type is not offered."""

    @property
    def available(self) -> bool:
        return all(find_spec(module) is not None for module in self.requires)


def extension_of(text: str) -> str:
    """``text``, a file name or an extension with or without its dot, as a lowercase extension."""
    text = str(text).strip()
    if "." in text:
        text = text.rsplit(".", 1)[1]
    return text.lower()


_FORMATS: dict[str, UploadFormat] = {}


def _format(extension: str, handler: t.Any, label: str | None = None, requires: Sequence[str] = ()) -> UploadFormat:
    if isinstance(handler, UploadFormat):
        return handler
    if not callable(handler):
        raise TypeError(f"The upload handler for .{extension} is not callable: {handler!r}.")
    return UploadFormat(extension, label or extension.upper(), handler, tuple(requires))


def register_upload_handler(
    extension: str, handler: UploadHandler, *, label: str | None = None, requires: Sequence[str] = (),
) -> UploadFormat:
    """
    Register ``handler`` for files with ``extension`` (e.g. ``"h5ad"``) in
    every app in the process, replacing the one registered before. ``label``
    names the type in the admin view; ``requires`` lists modules without
    which it is not offered.
    """
    extension = extension_of(extension)
    _FORMATS[extension] = upload_format = _format(extension, handler, label, requires)
    return upload_format


@functools.cache
def _entry_point_formats() -> dict[str, UploadFormat]:
    """The handlers installed packages register in the ``lumen.upload_handlers`` entry point group, by extension."""
    from importlib.metadata import entry_points

    found = {}
    for entry in entry_points(group=ENTRY_POINT_GROUP):
        extension = extension_of(entry.name)
        try:
            found[extension] = _format(extension, entry.load())
        except Exception as exc:
            logger.warning("Not offering .%s uploads: its handler %s failed to load: %s",
                           extension, entry.value, type(exc).__name__)
    return found


def upload_formats(handlers: Mapping[str, t.Any] | None = None) -> dict[str, UploadFormat]:
    """
    The file types an app offers, by extension: Lumen's, then those of the
    ``lumen.upload_handlers`` entry points, then ``handlers``, a mapping of
    extension to handler (or ``UploadFormat``) the app was given; a later
    one replaces an earlier one of the same extension. A type whose
    ``requires`` are not installed is left out.
    """
    formats = {**_FORMATS, **_entry_point_formats()}
    for extension, handler in (handlers or {}).items():
        extension = extension_of(extension)
        formats[extension] = _format(extension, handler)
    return {extension: f for extension, f in formats.items() if f.available}


def _slug(text: str) -> str:
    return re.sub(r"\W+", "_", str(text)).strip("_").lower()


def stored_name(upload: Upload) -> str:
    """
    The name ``upload``'s file is kept under in its folder. The name it was
    uploaded as is only shown: a handler that reads the file by its path,
    e.g. into SQL, then never sees what the person uploading chose.
    """
    return f"{STORED_STEM}.{re.sub(r'[^a-z0-9]+', '', upload.format.lower()) or 'bin'}"


def read_file(context: dict[str, t.Any], file: t.BinaryIO, alias: str, filename: str) -> Source:
    """CSV, TSV, Parquet and JSON Lines: a DuckDB source reading the stored file, as ``lumen serve`` reads a served one."""
    from ..sources.data import resolve_data

    (source,) = resolve_data([(alias, str(context["path"]))])
    return source


def _write_parquet(frame: t.Any, path: Path) -> None:
    import duckdb

    connection = duckdb.connect()
    try:
        connection.register("frame", frame)
        escaped = str(path).replace("'", "''")
        connection.execute(f"COPY (SELECT * FROM frame) TO '{escaped}' (FORMAT parquet)")
    finally:
        connection.close()


def read_frames(context: dict[str, t.Any], file: t.BinaryIO, alias: str, filename: str) -> Source:
    """
    JSON and Excel: parsed as Lumen AI's file upload parses them, a table
    per sheet of an Excel file unless ``context["sheet"]`` picks one, and
    stored as Parquet in the upload's directory for a DuckDB source to read.
    """
    from ..sources.data import resolve_data
    from ..sources.ingest import read_file_to_dataframes

    result = read_file_to_dataframes(file, extension_of(filename), alias=alias, sheet_name=context.get("sheet") or None)
    if result is None or not result.tables:
        raise UploadError(f"{filename} holds no table.")
    directory = Path(context["directory"])
    items = []
    for name, frame in result.tables.items():
        table = _slug(name) or alias
        path = directory / f"{table}.parquet"
        _write_parquet(frame, path)
        items.append((table, str(path)))
    (source,) = resolve_data(items)
    return source


for _extension, _handler, _label, _requires in (
    ("csv", read_file, "CSV", ()),
    ("tsv", read_file, "TSV", ()),
    ("parquet", read_file, "Parquet", ()),
    ("json", read_frames, "JSON", ()),
    ("jsonl", read_file, "JSON Lines", ()),
    ("xlsx", read_frames, "Excel", ("openpyxl",)),
):
    register_upload_handler(_extension, _handler, label=_label, requires=_requires)


def excel_sheets(content: bytes) -> list[str]:
    """The sheet names of an Excel file, or none if it cannot be read."""
    import pandas as pd

    try:
        return [str(name) for name in pd.ExcelFile(io.BytesIO(content)).sheet_names]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# The uploads: section


@dataclass(frozen=True)
class UploadSettings:
    enabled: bool = False
    groups: tuple[str, ...] = ()
    formats: tuple[str, ...] | None = None
    max_mb: int = DEFAULT_MAX_MB


def _valid_formats(value: t.Any, section: Section) -> str | None:
    bad = [item for item in value if not re.fullmatch(r"\.?[A-Za-z0-9]+", item.strip())]
    return f"`formats` lists extensions such as csv; not {', '.join(map(repr, bad))}." if bad else None


def _settings_groups(groups: t.Any = None, formats: t.Any = None):
    """
    The settings of the ``uploads:`` section. The admin form passes the
    ``groups`` and ``formats`` to choose from, as ``Setting.options``.
    """
    from panel_flowdash.admin import Group, Setting

    return (
        Group(
            "Uploads",
            (
                Setting(
                    "enabled", "Let people upload data",
                    "An Add data button in the dashboard bar and with the app's tables. Admins can always add data.",
                    kind="switch", default=False,
                ),
                Setting(
                    "max_mb", "Largest file", "", kind="number", unit="MB", integer=True,
                    bounds=(1, None), default=DEFAULT_MAX_MB,
                ),
            ),
        ),
        Group(
            "Who and what",
            (
                Setting(
                    "groups", "Who can upload",
                    "Members of these groups, and admins. Without groups, everyone who can open the app.",
                    kind="names", unit="a group", default=[], options=groups, placeholder="Everyone",
                ),
                Setting(
                    "formats", "File types", "The types of file people may upload.",
                    kind="names", unit="a file type", default=None, allow_none=True, validate=_valid_formats,
                    options=formats, placeholder="None",
                ),
            ),
        ),
    )


def load_section(section: Section) -> dict[str, t.Any]:
    """The loader of the ``uploads:`` section: its settings, checked, as the admin view's form edits them."""
    from panel_flowdash.admin import settings_loader

    return settings_loader(_settings_groups())(section)


def upload_settings(project: Project | None) -> UploadSettings:
    """The ``uploads:`` section of ``project`` as it is now; uploads stay off if it cannot be read."""
    if project is None:
        return UploadSettings()
    try:
        value = project.get(SECTION) or {}
    except ProjectError as exc:
        from panel_flowdash.value_text import error_text

        logger.warning("Not using the project file's uploads settings: %s", error_text(exc))
        return UploadSettings()
    formats = value.get("formats")
    return UploadSettings(
        enabled=bool(value.get("enabled", False)),
        groups=tuple(value.get("groups") or ()),
        formats=None if formats is None else tuple(extension_of(f) for f in formats),
        max_mb=int(value.get("max_mb", DEFAULT_MAX_MB)),
    )


def _settings_view(project: Project, editable: bool) -> t.Any:
    from .uploads_admin import uploads_settings

    return uploads_settings(project, editable)


def _register() -> None:
    from .metrics import _LumenSection

    register_section(_LumenSection(
        SECTION, load_section, title="Uploads", icon="upload_file",
        description="Let people add data files to the app. An upload is a source everyone who can open the app "
        "can use in dashboards and, unless its table is turned off for it, the assistant.",
        settings_view=_settings_view, group="Data",
    ))


# ---------------------------------------------------------------------------
# Uploads


@dataclass
class Upload:
    """An uploaded file, as the manifest records it."""

    ref: str
    filename: str
    format: str
    tables: list[str]
    uploaded_at: str
    size: int
    sheet: str | None = None
    id: str = ""
    """Stable for the upload's life, and the name of its folder."""
    sha256: str = ""
    """The checksum of the uploaded file."""
    uploaded_by: str = ""
    """
    Who uploaded it, by the app's identity name; empty for a record kept
    from before this was recorded, which only an admin may then delete.
    """

    @property
    def when(self) -> dt.datetime | None:
        try:
            return dt.datetime.fromisoformat(self.uploaded_at)
        except ValueError:
            return None


@dataclass
class Connection:
    """
    A source an admin connected in the app: a database, a database file or
    a data file, by its location. The manifest never holds its credentials:
    a location with a password or token keeps only its masked form, and the
    whole location goes in ``secret``, encrypted as panel-flowdash stores a
    model provider's key (see ``panel_flowdash.secret_store``); a password
    written as a ``${VARIABLE}`` reference is kept as written and read from
    the server's environment when it connects.
    """

    ref: str
    location: str
    """What ``lumen serve`` would be given for it, a path, a URL or a connection string, credentials masked."""
    added_by: str
    added_at: str
    id: str = ""
    secret: dict[str, str] | None = None
    """The location with its credentials, encrypted, when it has any written out; for a ``connector``, its secret
    fields, encrypted together."""
    connector: str = ""
    """The ``connectors.Connector`` it was made with, by name; empty for a location."""
    options: dict[str, str] | None = None
    """The connector's fields, but for each secret written out, which is in ``secret``."""

    @property
    def when(self) -> dt.datetime | None:
        try:
            return dt.datetime.fromisoformat(self.added_at)
        except ValueError:
            return None

    @property
    def shown(self) -> str:
        """The location to show: masked, with any ``${VARIABLE}`` reference as written."""
        from panel_flowdash.value_text import redact_secrets

        return self.location if _REFERENCE.search(self.location) else redact_secrets(self.location)


# A reference to an environment variable in a location, e.g. the password of
# postgresql://ana:${FLOWDASH_CONNECTOR_PG_PASSWORD}@host/db; ``connectors.check_references`` says which are allowed.
_REFERENCE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*(?::-[^}]*)?\}")


def stored_location(location: str, *, signed_in: bool = False) -> tuple[str, dict[str, str] | None]:
    """
    What the manifest keeps of ``location``: the location itself when it
    holds no credentials, or only ``${VARIABLE}`` references to them; else
    its masked form and the whole location encrypted. Raises
    ``UploadError`` when it holds credentials and nothing here can encrypt
    them; with ``signed_in`` (people sign in to the app) that includes a
    server without ``FLOWDASH_SECRET_KEY``, as ``encrypt_secret`` asks.
    """
    from panel_flowdash.secret_store import (
        INSTALL_HINT, SecretError, encrypt_secret, encryption_available,
    )
    from panel_flowdash.value_text import redact_secrets

    masked = redact_secrets(location)
    if masked == location:
        return location, None
    # With each reference standing where a secret would, only a secret written out is left to mask.
    referenced = _REFERENCE.sub("***", location)
    if redact_secrets(referenced) == referenced:
        return location, None
    if not encryption_available():
        raise UploadError(
            f"{INSTALL_HINT} Or write the password as a reference to an environment variable the server "
            "has, e.g. postgresql://user:${FLOWDASH_CONNECTOR_PG_PASSWORD}@host/db."
        )
    try:
        return masked, encrypt_secret(location, signed_in=signed_in)
    except SecretError as exc:
        raise UploadError(f"Could not store its credentials: {exc}") from None


# The one place a location may reference a secret: its password, e.g. scheme://user:${VARIABLE}@host/...
_PASSWORD_REFERENCE = re.compile(r"^([A-Za-z][\w+.-]*://[^:/@\s]*:)\$\{[A-Za-z_][A-Za-z0-9_]*(?::-[^}]*)?\}@")


def check_reference_places(location: str) -> None:
    """
    Raise ``UploadError`` if ``location`` references an environment variable
    anywhere but as its password, where it is only sent to the server the
    location names when it signs in, never in a host, path or query.
    """
    if _REFERENCE.search(_PASSWORD_REFERENCE.sub(r"\1@", location.strip())):
        raise UploadError(
            "A ${VARIABLE} reference may only stand for the password of a connection string, "
            "e.g. postgresql://user:${FLOWDASH_CONNECTOR_PG_PASSWORD}@host/db."
        )


def location_secrets(location: str) -> list[str]:
    """
    The secrets in ``location``, to mask in what it shows: its password,
    written out or read from the ``${VARIABLE}`` standing for it.
    """
    from urllib.parse import unquote, urlsplit

    location = location.strip()
    found: list[str] = []
    if (match := _PASSWORD_REFERENCE.match(location)) is not None:
        from .connectors import expand_references

        # Expanded on its own: a password with @, # or ? would cut the expanded location short.
        try:
            found.append(expand_references(location[match.end(1):match.end() - 1]))
        except ValueError:
            pass
    else:
        try:
            found.append(urlsplit(location).password if "://" in location else None)
        except ValueError:
            pass
    return [part for part in dict.fromkeys(p for value in found if value for p in (value, unquote(value))) if part]


def signed_in(app: t.Any) -> bool:
    """Whether people sign in to ``app`` (OAuth or a users file), so its admin is not the server's operator."""
    from panel_flowdash.admin.access import has_sign_in

    identity = getattr(app, "identity", None)
    if identity is None:
        identity = getattr(app, "_identity", None)
    return has_sign_in(identity)


def _exists(path: str) -> bool:
    try:
        return Path(path).exists()
    except (OSError, ValueError):
        return False


def _without(text: str, secrets: Sequence[str]) -> str:
    """``text``, e.g. a driver's error, with each of ``secrets``, and each line of one, masked."""
    parts = {part.strip() for secret in secrets for part in [secret, *secret.splitlines()]}
    for part in sorted((p for p in parts if len(p) >= 4), key=len, reverse=True):
        text = text.replace(part, "***")
    return text


def resolved_location(connection: Connection) -> str:
    """
    The location ``connection`` connects to, with its credentials:
    decrypted, and its references read from the environment. Raises
    ``UploadError`` saying why they cannot be read, never what they are.
    """
    from panel_flowdash.secret_store import SecretError, resolve_secret

    from .connectors import expand_references

    try:
        location = resolve_secret(connection.secret) if connection.secret else connection.location
    except (SecretError, ValueError) as exc:
        raise UploadError(f"Its credentials can't be read, so it is not connected. {exc}") from None
    check_reference_places(location)
    try:
        return expand_references(location)
    except ValueError as exc:
        raise UploadError(f"Its credentials can't be read, so it is not connected. {exc}") from None


@dataclass(frozen=True)
class Listing:
    """The tables a connected source listed, when, and why it could not, if it failed."""

    tables: tuple[str, ...]
    checked_at: str
    error: str | None = None


@dataclass
class TablePreview:
    """A table of a file or source not added yet: its columns with their types and first values."""

    table: str
    columns: list[tuple[str, str, str]] = field(default_factory=list)
    """Each column's name, type and first few values, as text."""


@dataclass
class Preview:
    """What adding a file or a source would add: the source's ref and its tables, the first ones previewed."""

    ref: str
    tables: list[str]
    previews: list[TablePreview] = field(default_factory=list)


# The rows a preview reads of a table, and the tables it previews at most.
PREVIEW_ROWS = 4
PREVIEW_TABLES = 3


def _kind(dtype: t.Any) -> str:
    """A column's pandas ``dtype`` as the catalog names types."""
    from pandas.api import types

    if types.is_bool_dtype(dtype):
        return "boolean"
    if types.is_integer_dtype(dtype):
        return "integer"
    if types.is_float_dtype(dtype) or types.is_numeric_dtype(dtype):
        return "number"
    if types.is_datetime64_any_dtype(dtype):
        return "datetime"
    return "string"


def table_preview(source: Source, table: str, rows: int = PREVIEW_ROWS) -> TablePreview:
    """The columns of ``table`` with their types and first ``rows`` values; reads them, so run it off the event loop."""
    import datetime as _dt

    import pandas as pd

    from .catalog import plain_text, sample_sql
    from .nodes import execute

    if hasattr(source, "get_sql_expr"):
        frame = execute(source, sample_sql(source, table, rows))
    else:
        frame = source.get(table).head(rows)
    preview = TablePreview(table)
    for column in frame.columns:
        values = frame[column]
        kind = _kind(values.dtype)
        items = values.tolist()
        if kind == "string" and len(values.dropna()) and values.map(lambda v: isinstance(v, _dt.date)).all():
            kind = "date"
        elif kind == "datetime" and all(pd.isna(v) or v == v.normalize() for v in items):
            # Days read from a spreadsheet arrive as midnights.
            kind, items = "date", [None if pd.isna(v) else v.date() for v in items]
        shown = ", ".join(plain_text(v) for v in items if plain_text(v))
        preview.columns.append((str(column), kind, shown))
    return preview


@dataclass
class _Session:
    doc: t.Any
    loop: asyncio.AbstractEventLoop | None


def _identity_name(app: t.Any) -> str:
    return getattr(getattr(app, "identity", None), "user", None) or "someone"


def _has_identity(app: t.Any) -> bool:
    """Whether app's session carries a real identity, as opposed to the "someone" every identity-less session shares."""
    return bool(getattr(getattr(app, "identity", None), "user", None))


def _is_uploader(app: t.Any, upload: Upload) -> bool:
    """Whether app's session is the one who made upload; a record kept before uploaders were recorded is no one's,
    and neither is one made or checked by a session without a real identity, since every such session would
    otherwise match under the shared "someone" placeholder."""
    return bool(upload.uploaded_by) and _has_identity(app) and _identity_name(app) == upload.uploaded_by


class Uploads:
    """
    The uploads of an app: the files in ``directory``, each read by the
    handler of its type in ``formats`` into a source added to ``sources``,
    the app's sources by ref, which every new session's editor starts
    from. Sessions given to ``attach`` get each upload, and lose each
    deleted one, at once, and an Add data button in their dashboard bar.
    """

    def __init__(
        self, directory: str | os.PathLike, sources: dict[str, Source],
        formats: Mapping[str, UploadFormat] | None = None, project: Project | None = None,
        trash_days: float = TRASH_DAYS, *, project_dir: str | os.PathLike | None = None,
    ):
        self.project_dir = Path(project_dir).resolve() if project_dir is not None else None
        self.directory = self.project_dir / directory if self.project_dir is not None else Path(directory)
        self.sources = sources
        self.formats = dict(upload_formats() if formats is None else formats)
        self.project = project
        self.trash_days = trash_days
        self._uploads: dict[str, Upload] = {}
        self._connections: dict[str, Connection] = {}
        # Why each connection that is listed but not served could not connect, e.g. its credentials are unreadable.
        self._broken: dict[str, str] = {}
        self._descriptions: DescriptionStore | None = None
        # The tables each connected source listed when it was connected or last checked, by ref.
        self._listings: dict[str, Listing] = {}
        # The refs of uploads being read, taken until they are added or fail.
        self._reserved: set[str] = set()
        self._lock = threading.RLock()
        self._editors: weakref.WeakKeyDictionary[t.Any, _Session] = weakref.WeakKeyDictionary()

    # ------------------------------------------------------------------
    # What may be uploaded

    def settings(self) -> UploadSettings:
        return upload_settings(self.project)

    def allowed(self) -> dict[str, UploadFormat]:
        """The file types people may upload: the registered ones the settings allow."""
        chosen = self.settings().formats
        return {ext: f for ext, f in self.formats.items() if chosen is None or ext in chosen}

    def max_bytes(self) -> int:
        return self.settings().max_mb * 2**20

    def offered(self, app: t.Any, *, admin: bool | None = None) -> bool:
        """
        Whether ``app``'s session gets the Add data button: uploads are on
        and it is an admin or in the groups. A view drawing the button passes
        the session's ``admin`` status it has; without it the project file is
        read again, as an upload does.
        """
        settings = self.settings()
        if not settings.enabled or app is None:
            return False
        if not settings.groups or (is_admin(app) if admin is None else admin):
            return True
        identity = getattr(app, "identity", None)
        return identity is not None and identity.in_groups(settings.groups)

    def may_upload(self, app: t.Any) -> bool:
        """Whether ``app``'s session may upload: an admin always, anyone else as ``offered`` says."""
        admin = is_admin(app)
        return admin or self.offered(app, admin=admin)

    def may_delete(self, upload: Upload | None, app: t.Any, *, admin: bool | None = None) -> bool:
        """
        Whether ``app``'s session may delete ``upload``: an admin always, or
        whoever uploaded it, themself. A view drawing a row per upload passes
        the session's ``admin`` status it has; ``delete`` reads the project
        file again.
        """
        if upload is None:
            return False
        return (is_admin(app) if admin is None else admin) or _is_uploader(app, upload)

    # ------------------------------------------------------------------
    # The uploads

    def uploads(self) -> list[Upload]:
        with self._lock:
            return list(self._uploads.values())

    def get(self, ref: str) -> Upload | None:
        return self._uploads.get(ref)

    def connections(self) -> list[Connection]:
        with self._lock:
            return list(self._connections.values())

    def connection(self, ref: str) -> Connection | None:
        """The source an admin connected as ``ref``, if it is one."""
        return self._connections.get(ref)

    def connection_problem(self, ref: str) -> str | None:
        """Why the connected source ``ref`` is listed but not served, e.g. its credentials can't be read."""
        return self._broken.get(ref)

    def listing(self, ref: str) -> Listing | None:
        """The tables connected source ``ref`` listed when it was connected or last checked; None if it never was."""
        with self._lock:
            return self._listings.get(ref)

    def list_tables(self, ref: str, tables: Sequence[str] | None = None) -> Listing | None:
        """
        List the tables of connected source ``ref`` now, or record
        ``tables`` as what it listed, and keep the result for ``listing``.
        A failure is kept with its message, credentials redacted. None when
        ``ref`` is not a served connected source.
        """
        with self._lock:
            source = self.sources.get(ref) if ref in self._connections else None
        if source is None:
            return None
        now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        if tables is None:
            from panel_flowdash.value_text import error_text, redact_secrets

            from .nodes import listed_tables

            try:
                listing = Listing(tuple(listed_tables(source)), now)
            except Exception as exc:
                listing = Listing((), now, f"Could not read it: {redact_secrets(error_text(exc))}")
        else:
            listing = Listing(tuple(tables), now)
        with self._lock:
            # The source may have been removed or replaced while it was listed.
            if self.sources.get(ref) is source:
                self._listings[ref] = listing
        return listing

    def _list_in_background(self, refs: Sequence[str]) -> None:
        """List the tables of the connected sources ``refs`` in a thread, so a slow warehouse holds up no one."""
        if not refs:
            return

        def run() -> None:
            for ref in refs:
                self.list_tables(ref)

        threading.Thread(target=run, name="lumen-list-sources", daemon=True).start()

    def _manifest_path(self) -> Path:
        return self.directory / MANIFEST

    def folder(self, upload: Upload) -> Path:
        """The folder holding ``upload``'s file and any files its handler derived from it."""
        return self.directory / (upload.id or upload.ref)

    def _write_manifest(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._manifest_path()
        temporary = path.with_suffix(".json.tmp")
        manifest = {
            "uploads": [asdict(u) for u in self._uploads.values()],
            "sources": [asdict(c) for c in self._connections.values()],
        }
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(temporary, path)

    def _read(self, upload: Upload, content: bytes | None = None, directory: Path | None = None) -> Source:
        """The source ``upload``'s handler reads from its stored file, named by its ref."""
        from ..sources.duckdb import DuckDBSource

        upload_format = self.formats.get(upload.format)
        if upload_format is None:
            raise UploadError(f"No upload handler reads .{upload.format} files.")
        if directory is None:
            directory = self.folder(upload)
            self._rename_legacy_file(upload, directory)
        path = directory / stored_name(upload)
        if content is None:
            content = path.read_bytes()
        context = {"path": path, "directory": directory, "sheet": upload.sheet, "user": upload.uploaded_by}
        if self.project_dir is not None:
            context["project_dir"] = self.project_dir
        with source_root(self.project_dir):
            source = upload_format.handler(context, io.BytesIO(content), upload.ref, upload.filename)
        if source is None:
            raise UploadError(f"{upload.filename} could not be read as {upload_format.label}.")
        if isinstance(source, DuckDBSource):
            # Queries on an upload, the assistant's included, may read its own files and nothing else.
            try:
                source.lock_down([directory])
            except Exception:
                source.close()
                raise
        with param.edit_constant(source):
            source.name = upload.ref
        return source

    @staticmethod
    def _rename_legacy_file(upload: Upload, directory: Path) -> None:
        """Move a file kept under the name it was uploaded as to its stored name, so it is read by that name."""
        stored = directory / stored_name(upload)
        legacy = directory / Path(str(upload.filename).replace("\\", "/")).name
        # A link would let the stored name read a file outside the folder
        if not stored.exists() and legacy != stored and not legacy.is_symlink() and legacy.is_file():
            legacy.rename(stored)

    def _check(self, source: Source) -> list[str]:
        """The tables of ``source``, each read once, so a file that cannot be read is refused now."""
        from .nodes import execute, listed_tables

        tables = listed_tables(source)
        if not tables:
            raise UploadError("The file holds no table.")
        if hasattr(source, "get_sql_expr"):
            from ..transforms.sql import SQLLimit

            for table in tables:
                execute(source, SQLLimit(limit=_CHECK_ROWS, write=source.dialect).apply(
                    source.get_sql_expr(source.normalize_table(table))
                ))
        return tables

    def restore(self) -> None:
        """
        Read the uploads ``manifest.json`` lists back into ``sources``; one
        that fails is logged and left out. Purges the trash.
        """
        self.purge_trash()
        path = self._manifest_path()
        if not path.is_file():
            return
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Not reading the uploads in %s: %s", path, type(exc).__name__)
            return
        entries = manifest.get("uploads") or []
        connected: list[str] = []
        for entry in manifest.get("sources") or []:
            try:
                connection = Connection(**entry)
            except TypeError:
                logger.warning("Skipping a source %s lists that it cannot read.", path)
                continue
            if connection.ref in self.sources:
                logger.warning("Not restoring the source %r: a served source has its name.", connection.ref)
                continue
            # A source that cannot connect stays listed, so an admin can enter its credentials again or remove it.
            self._connections[connection.ref] = connection
            try:
                if connection.connector:
                    source = self._build(connection.connector, self._resolved(connection), connection.ref)
                else:
                    source = self._open(resolved_location(connection), connection.ref)
            except UploadError as exc:
                self._broken[connection.ref] = str(exc)
                logger.warning("Not connecting the source %r: %s", connection.ref, exc)
                continue
            except Exception as exc:
                # The error may quote the connection's credentials, which are not logged.
                self._broken[connection.ref] = f"Could not connect to it ({type(exc).__name__})."
                logger.warning("Could not connect the source %r: %s", connection.ref, type(exc).__name__)
                continue
            self.sources[connection.ref] = source
            connected.append(connection.ref)
        self._list_in_background(connected)
        for entry in entries:
            try:
                upload = Upload(**entry)
            except TypeError:
                logger.warning("Skipping an upload %s lists that it cannot read.", path)
                continue
            if upload.ref in self.sources:
                logger.warning("Not restoring the upload %r: a served source has its name.", upload.ref)
                continue
            try:
                source = self._read(upload)
            except Exception as exc:
                # The error may quote the file, which is not logged.
                logger.warning("Could not read the upload %r (%s): %s", upload.ref, upload.filename, type(exc).__name__)
                continue
            self._uploads[upload.ref] = upload
            self.sources[upload.ref] = source

    def _ref(self, name: str, free: t.Collection[str] = ()) -> str:
        """A ref for ``name`` no source, upload or connection has, except those in ``free``."""
        base = _slug(name) or "upload"
        if base[0].isdigit():
            base = f"t_{base}"
        with self._lock:
            taken = {*self.sources, *self._uploads, *self._connections, *self._reserved} - set(free)
        ref, n = base, 1
        while ref in taken:
            n += 1
            ref = f"{base}_{n}"
        return ref

    def refusal(self, filename: str, size: int, app: t.Any) -> str | None:
        """Why ``app``'s session may not upload ``filename`` of ``size`` bytes, or None if it may."""
        if not self.may_upload(app):
            return "Uploads are turned off for you; an admin can turn them on under Admin, Uploads."
        extension = extension_of(filename)
        allowed = self.allowed()
        if "." not in filename or extension not in allowed:
            names = ", ".join(f.label for f in allowed.values()) or "none"
            return f"{filename} is not a file type you can upload here. Allowed: {names}."
        if size > self.max_bytes():
            return f"{filename} is larger than the {self.settings().max_mb} MB uploads may have."
        return None

    def preview(
        self, content: bytes, filename: str, name: str | None = None, *, app: t.Any = None,
        sheet: str | None = None,
    ) -> Preview:
        """
        What ``add`` would add for the same arguments: the ref, the tables
        and the first rows of the first tables, read by the handler of the
        file's type in a scratch folder that is removed again. Raises
        ``UploadError`` like ``add``. Reads the file, so call it off the
        event loop.
        """
        from .nodes import listed_tables

        filename = Path(str(filename).replace("\\", "/")).name
        if (refusal := self.refusal(filename, len(content), app)) is not None:
            raise UploadError(refusal)
        ref = self._ref(name or Path(filename).stem)
        upload = Upload(
            ref=ref, filename=filename, format=extension_of(filename), tables=[], uploaded_by=_identity_name(app),
            uploaded_at="", size=len(content), sheet=sheet or None,
        )
        with tempfile.TemporaryDirectory(prefix="lumen-preview-") as scratch:
            directory = Path(scratch)
            (directory / stored_name(upload)).write_bytes(content)
            try:
                source = self._read(upload, content, directory)
                tables = listed_tables(source)
                previews = [table_preview(source, table) for table in tables[:PREVIEW_TABLES]]
            except UploadError:
                raise
            except Exception as exc:
                from panel_flowdash.value_text import (
                    error_text, redact_secrets,
                )

                raise UploadError(f"{filename} could not be read: {redact_secrets(error_text(exc))}") from None
        if not tables:
            raise UploadError("The file holds no table.")
        return Preview(ref, tables, previews)

    def add(
        self, content: bytes, filename: str, name: str | None = None, *, app: t.Any = None,
        sheet: str | None = None, assistant: bool = True,
    ) -> Upload:
        """
        Keep ``content``, uploaded as ``filename``, as a source named
        ``name`` (by default its file name), read by the handler of its
        type, and give it to every session; with ``assistant`` off its
        tables are turned off for the assistant, which the person uploading
        may do for their own upload. Raises ``UploadError`` with why it was
        refused or could not be read. Reads the file, so call it off the
        event loop.
        """
        filename = Path(str(filename).replace("\\", "/")).name
        if (refusal := self.refusal(filename, len(content), app)) is not None:
            raise UploadError(refusal)
        user = _identity_name(app)
        with self._lock:
            ref = self._ref(name or Path(filename).stem)
            upload = Upload(
                ref=ref, filename=filename, format=extension_of(filename), tables=[], uploaded_by=user,
                uploaded_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), size=len(content),
                sheet=sheet or None, id=uuid.uuid4().hex, sha256=hashlib.sha256(content).hexdigest(),
            )
            directory = self.folder(upload)
            directory.mkdir(parents=True)
            self._reserved.add(ref)
        try:
            (directory / stored_name(upload)).write_bytes(content)
            source = self._read(upload, content)
            upload.tables = self._check(source)
        except BaseException as exc:
            with self._lock:
                self._reserved.discard(ref)
            shutil.rmtree(directory, ignore_errors=True)
            if isinstance(exc, UploadError) or not isinstance(exc, Exception):
                raise
            from panel_flowdash.value_text import error_text, redact_secrets

            # Shown to the person who uploaded the file, but not logged, as it may quote the file.
            logger.info("Upload: %s's %s could not be read (%s).", user, filename, type(exc).__name__)
            raise UploadError(f"{filename} could not be read: {redact_secrets(error_text(exc))}") from None
        with self._lock:
            self._reserved.discard(ref)
            self._uploads[ref] = upload
            self._write_manifest()
            self.sources[ref] = source
            sessions = list(self._editors.items())
        self._restore_descriptions(ref, source)
        logger.info("Upload: %s added %s (%d bytes) as %r with tables %s.", user, filename, len(content), ref,
                    ", ".join(upload.tables))
        if not assistant and self.project is not None:
            self._hide(ref, upload.tables)
        for editor, session in sessions:
            self._in_session(session, partial(_bind, editor, source, ref))
        return upload

    def _hide(self, ref: str, tables: Sequence[str]) -> None:
        """Turn ``tables`` of the new source ``ref`` off for the assistant in the project file's ``catalog:``."""
        from panel_flowdash.project import FILE_LOCK

        from .catalog import SECTION as CATALOG, raw_section

        try:
            with FILE_LOCK:
                section = raw_section(self.project)
                entry = section.get(ref)
                if not isinstance(entry, dict):
                    entry = section[ref] = {}
                if not isinstance(entry.get("tables"), dict):
                    entry["tables"] = {}
                for table in tables:
                    settings = entry["tables"].get(table)
                    if isinstance(settings, dict):
                        settings["assistant"] = False
                    else:
                        entry["tables"][table] = {"assistant": False}
                self.project.set(CATALOG, section)
        except (ProjectError, OSError) as exc:
            logger.warning("Could not turn the new source %r off for the assistant: %s", ref, type(exc).__name__)

    # ------------------------------------------------------------------
    # Connected sources

    def _open(self, location: str, ref: str) -> Source:
        """The one source ``location`` names, read as ``lumen serve`` reads its data, named ``ref``."""
        from .app import resolve_sources

        location = location.strip()
        if not location:
            raise UploadError("Give a file, a URL or a connection string.")
        if _REFERENCE.search(location):
            from .connectors import ConnectorError, expand_references

            check_reference_places(location)
            try:
                location = expand_references(location)
            except ConnectorError as exc:
                raise UploadError(str(exc)) from None
        sources = resolve_sources([location], project_dir=self.project_dir)
        if len(sources) != 1:
            raise UploadError(f"That gives {len(sources)} sources; connect one at a time.")
        (source,) = sources
        with param.edit_constant(source):
            source.name = ref
        return source

    @staticmethod
    def _resolved(connection: Connection) -> dict[str, str]:
        from .connectors import ConnectorError, get_connector, resolved_values

        connector = get_connector(connection.connector)
        if connector is None:
            raise UploadError(f"No connector {connection.connector!r} is installed here.")
        try:
            return resolved_values(connector, connection.options or {}, connection.secret)
        except ConnectorError as exc:
            raise UploadError(str(exc)) from None

    def _build(self, name: str, values: Mapping[str, str], ref: str) -> Source:
        """The source the connector ``name`` builds from ``values``, named ``ref``."""
        from .connectors import ConnectorError, get_connector

        connector = get_connector(name)
        if connector is None:
            raise UploadError(f"No connector {name!r} is installed here.")
        if (missing := connector.missing()) is not None:
            raise UploadError(missing)
        values = {key: value for key, value in values.items() if value}
        if problems := connector.problems(values):
            raise UploadError(" ".join(problems))
        try:
            with source_root(self.project_dir):
                source = connector.build(values)
        except (ConnectorError, UploadError) as exc:
            raise UploadError(str(exc)) from None
        with param.edit_constant(source):
            source.name = ref
        return source

    def _preview(self, source: Source, ref: str) -> Preview:
        from .nodes import listed_tables

        tables = listed_tables(source)
        previews = [table_preview(source, table) for table in tables[:PREVIEW_TABLES]]
        if not tables:
            raise UploadError("It has no tables.")
        return Preview(ref, tables, previews)

    def read_connector(
        self, connector: str, values: Mapping[str, str], name: str | None = None, *, app: t.Any,
    ) -> tuple[Preview, Source]:
        """
        ``read_location`` for a source the connector ``connector`` builds
        from the fields ``values``, with ``${VARIABLE}`` references read from
        the environment. Queries the source, so call it off the event loop.
        """
        from .connectors import ConnectorError, expanded_values, get_connector

        if not is_admin(app):
            raise UploadError("Only admins can connect sources.")
        found = get_connector(connector)
        if found is None:
            raise UploadError(f"No connector {connector!r} is installed here.")
        ref = self._ref(name or values.get("database") or values.get("project_id") or found.name, free=self._broken)
        try:
            expanded = expanded_values(found, values)
        except ConnectorError as exc:
            raise UploadError(str(exc)) from None
        secrets = [expanded[f.name] for f in found.fields if f.secret and expanded.get(f.name)]
        if signed_in(app):
            from .outbound import OutboundError

            try:
                found.check_hosts(expanded)
            except OutboundError as exc:
                raise UploadError(str(exc)) from None
        try:
            source = self._build(connector, expanded, ref)
            return self._preview(source, ref), source
        except UploadError as exc:
            raise UploadError(_without(str(exc), secrets)) from None
        except Exception as exc:
            from panel_flowdash.value_text import error_text, redact_secrets

            raise UploadError(f"Could not read it: {_without(redact_secrets(error_text(exc)), secrets)}") from None

    def sql_sources(self) -> list[str]:
        """The refs of the app's SQL sources, e.g. the one a semantic layer runs its metrics on."""
        from ..sources.base import BaseSQLSource

        return sorted(ref for ref, source in self.sources.items() if isinstance(source, BaseSQLSource))

    def _configuring(self, connector: str, values: Mapping[str, str], app: t.Any) -> tuple[Connector, dict[str, str]]:
        """The connector ``connector``, which configures the project, and ``values`` checked here; or ``UploadError``."""
        from .connectors import get_connector

        if not is_admin(app):
            raise UploadError("Only admins can connect sources.")
        found = get_connector(connector)
        if found is None or found.configure is None:
            raise UploadError(f"No connector {connector!r} is installed here.")
        if (missing := found.missing()) is not None:
            raise UploadError(missing)
        values = {key: value for key, value in values.items() if value}
        if problems := found.problems(values):
            raise UploadError(" ".join(problems))
        served = self.sql_sources()
        for f in found.active(values):
            if f.sources and values.get(f.name) not in served:
                raise UploadError(f"There is no SQL source {values.get(f.name)!r} to run it on; connect one first.")
        return found, values

    def read_configured(self, connector: str, values: Mapping[str, str], *, app: t.Any) -> Configured:
        """
        What adding the connector ``connector``, which configures the project
        rather than adding a source (e.g. a semantic layer), would give with
        the fields ``values``, checked with its service; only for an admin.
        Raises ``UploadError`` with why not. Call it off the event loop.
        """
        from .connectors import Configured, ConnectorError, expanded_values

        found, values = self._configuring(connector, values, app)
        try:
            expanded = expanded_values(found, values)
        except ConnectorError as exc:
            raise UploadError(str(exc)) from None
        secrets = [expanded[f.name] for f in found.fields if f.secret and expanded.get(f.name)]
        from .outbound import OutboundError

        try:
            if signed_in(app):
                found.check_hosts(expanded)
            result = found.build(expanded)
        except (ConnectorError, OutboundError) as exc:
            raise UploadError(_without(str(exc), secrets)) from None
        except Exception as exc:
            from panel_flowdash.value_text import error_text, redact_secrets

            raise UploadError(f"Could not read it: {_without(redact_secrets(error_text(exc)), secrets)}") from None
        if not isinstance(result, Configured):
            raise UploadError(f"The {found.label} connector did not say what it adds.")
        return result

    def configure(
        self, connector: str, values: Mapping[str, str], *, app: t.Any, checked: Configured | None = None,
    ) -> Configured:
        """
        Write what the connector ``connector`` configures with the fields
        ``values`` to the project file; ``checked`` is what
        ``read_configured`` found for them, if it did. Only an admin may.
        Raises ``UploadError`` with why it was refused or could not be read.
        """
        from .connectors import ConnectorError

        found, values = self._configuring(connector, values, app)
        if self.project is None:
            raise UploadError("This app has no project file to keep it in.")
        if checked is None:
            checked = self.read_configured(connector, values, app=app)
        secrets = [values[f.name] for f in found.fields if f.secret and values.get(f.name)]
        try:
            found.configure(self.project, values, signed_in(app))
        except ConnectorError as exc:
            raise UploadError(_without(str(exc), secrets)) from None
        logger.info("Admin: %s connected %s (%s).", _identity_name(app), found.label, found.describe(values))
        return checked

    def read_location(self, location: str, name: str | None = None, *, app: t.Any) -> tuple[Preview, Source]:
        """
        The source ``location`` names, as ``connect`` would add it, and a
        preview of it; only for an admin. Raises ``UploadError`` with why it
        cannot be read. Queries the source, so call it off the event loop.
        """
        if not is_admin(app):
            raise UploadError("Only admins can connect sources.")
        # Backslash joins the URL/path separators so a Windows local path's drive
        # letter and directories are not swept into the stem with it.
        stem = re.split(r"[/\\:?@]", location.strip().rstrip("/"))[-1].rsplit(".", 1)[0] if location else ""
        # A source listed without its credentials is replaced by connecting it again under its name.
        ref = self._ref(name or stem or "source", free=self._broken)
        self._check_location(location, app)
        secrets = location_secrets(location)
        try:
            source = self._open(location, ref)
            return self._preview(source, ref), source
        except UploadError as exc:
            raise UploadError(_without(str(exc), secrets)) from None
        except Exception as exc:
            from panel_flowdash.value_text import error_text, redact_secrets

            raise UploadError(f"Could not read it: {_without(redact_secrets(error_text(exc)), secrets)}") from None

    def _check_location(self, location: str, app: t.Any) -> None:
        """
        Raise ``UploadError`` if ``location`` references a variable it may
        not, or where it may not, or reaches where it may not.
        """
        from .connectors import (
            ConnectorError, check_references, expand_references,
        )

        # Stripped as ``_open`` strips it, so the location checked is the one opened.
        location = location.strip()
        try:
            check_references(location)
        except ConnectorError as exc:
            raise UploadError(str(exc)) from None
        check_reference_places(location)
        if not signed_in(app):
            return
        from .app import data_path
        from .outbound import OutboundError, check_location

        def anchored(text: str) -> str:
            # Checked where ``resolve_sources`` opens it: relative files are read from the project folder.
            return text if self.project_dir is None else data_path(text, self.project_dir)

        try:
            check_location(anchored(location))
        except OutboundError as exc:
            raise UploadError(str(exc)) from None
        if not _REFERENCE.search(location):
            return
        try:
            opened = expand_references(location)
        except ConnectorError as exc:
            raise UploadError(str(exc)) from None
        try:
            check_location(anchored(opened))
        except OutboundError:
            # Its error could quote part of the password, so it is not shown.
            raise UploadError(
                "The password the ${VARIABLE} stands for changes where the location connects; the server's "
                "operator writes its @, / or ? as %40, %2F or %3F."
            ) from None

    def connect(
        self, location: str = "", name: str | None = None, *, app: t.Any, assistant: bool = True,
        source: Source | None = None, connector: str = "", values: Mapping[str, str] | None = None,
        replaces: str | None = None, tables: Sequence[str] | None = None,
    ) -> Connection:
        """
        Add the source ``location`` names, or the connector ``connector``
        builds from the fields ``values``, as ``name``, for every session,
        and keep it in the manifest so it is connected again when the app
        starts; ``source`` is the one ``read_location`` or
        ``read_connector`` read, if it did. ``replaces`` names a connected
        source this one takes the place of, e.g. with new credentials; its
        name is free for it, and a new name takes over its catalog settings.
        ``tables`` are the tables the read listed; without them they are
        listed in a thread. Only an admin may. Raises ``UploadError`` with
        why it was refused or could not be read.
        """
        if not is_admin(app):
            raise UploadError("Only admins can connect sources.")
        if replaces is not None and replaces not in self._connections:
            raise UploadError(f"There is no connected source {replaces!r} any more.")
        options: dict[str, str] | None = None
        if connector:
            from .connectors import (
                ConnectorError, get_connector, stored_values,
            )

            found = get_connector(connector)
            if found is None:
                raise UploadError(f"No connector {connector!r} is installed here.")
            values = dict(values or {})
            if signed_in(app):
                from .outbound import OutboundError

                try:
                    found.check_hosts(values)
                except OutboundError as exc:
                    raise UploadError(str(exc)) from None
            try:
                options, secret = stored_values(found, values, signed_in=signed_in(app))
            except ConnectorError as exc:
                raise UploadError(str(exc)) from None
            kept = found.describe(values)
            if source is None:
                _, source = self.read_connector(connector, values, name, app=app)
        else:
            location = location.strip()
            self._check_location(location, app)
            if self.project_dir is None and "://" not in location and _exists(location):
                # Without a project root, keep the full path so a restart elsewhere still finds it.
                location = str(Path(location).resolve())
            kept, secret = stored_location(location, signed_in=signed_in(app))
            if source is None:
                _, source = self.read_location(location, name, app=app)
        user = _identity_name(app)
        with self._lock:
            previous = self._connections.pop(replaces, None) if replaces is not None else None
            if previous is not None:
                self._broken.pop(replaces, None)
                self.sources.pop(replaces, None)
                self._listings.pop(replaces, None)
            # Without a new name the source keeps the one of the source it replaces.
            ref = self._ref((name or replaces) if previous else source.name, free=self._broken)
            with param.edit_constant(source):
                source.name = ref
            connection = Connection(
                ref=ref, location=kept, added_by=previous.added_by if previous else user,
                added_at=previous.added_at if previous else dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                id=previous.id if previous else uuid.uuid4().hex, secret=secret, connector=connector, options=options,
            )
            self._broken.pop(ref, None)
            self._connections[ref] = connection
            self._write_manifest()
            self.sources[ref] = source
            sessions = list(self._editors.items())
        renamed = previous is not None and replaces != ref
        if renamed:
            for editor, session in sessions:
                self._in_session(session, partial(_unbind, editor, replaces))
            self._move_catalog(replaces, ref)
        self._restore_descriptions(ref, source)
        logger.info("Admin: %s %s the source %r.", user, "updated" if previous else "connected", ref)
        if tables is None:
            self._list_in_background([ref])
        else:
            self.list_tables(ref, tables)
        if not assistant and self.project is not None:
            from .nodes import listed_tables

            self._hide(ref, listed_tables(source))
        for editor, session in sessions:
            self._in_session(session, partial(_bind, editor, source, ref))
        return connection

    def disconnect(self, ref: str, *, app: t.Any) -> list[Problem]:
        """Remove the source an admin connected as ``ref``, for everyone, and its catalog settings. Only an admin may."""
        if not is_admin(app):
            return [Problem("Only admins can remove sources, so this was not removed.")]
        with self._lock:
            connection = self._connections.pop(ref, None)
            if connection is None:
                return [Problem(f"There is no connected source {ref!r} any more.")]
            self._broken.pop(ref, None)
            self._listings.pop(ref, None)
            self.sources.pop(ref, None)
            self._write_manifest()
            sessions = list(self._editors.items())
        for editor, session in sessions:
            self._in_session(session, partial(_unbind, editor, ref))
        if self.project is not None:
            self._forget_catalog(ref)
        logger.info("Admin: %s removed the source %r.", _identity_name(app), ref)
        return []

    def delete(self, ref: str, *, app: t.Any) -> list[Problem]:
        """
        Delete the upload ``ref`` for everyone: its source and its catalog
        settings. Its folder moves to the trash, with a note of who deleted
        it and when, and is removed ``trash_days`` later. Only an admin, or
        whoever uploaded it, may.
        """
        with self._lock:
            upload = self._uploads.get(ref)
        if upload is None:
            return [Problem(f"There is no upload {ref!r} any more.")]
        if not self.may_delete(upload, app):
            return [Problem("Only admins or whoever uploaded it can delete it, so this was not deleted.")]
        user = _identity_name(app)
        with self._lock:
            upload = self._uploads.pop(ref, None)
            if upload is None:
                return [Problem(f"There is no upload {ref!r} any more.")]
            self.sources.pop(ref, None)
            self._write_manifest()
            sessions = list(self._editors.items())
            self._to_trash(upload, user, self._pop_descriptions(ref))
        self.purge_trash()
        for editor, session in sessions:
            self._in_session(session, partial(_unbind, editor, ref))
        if self.project is not None:
            self._forget_catalog(ref)
        logger.info("Upload: %s deleted the upload %r (%s).", user, ref, upload.filename)
        return []

    def _to_trash(self, upload: Upload, user: str, descriptions: Mapping[str, t.Any] | None = None) -> None:
        folder = self.folder(upload)
        trash = self.directory / TRASH / folder.name
        trash.parent.mkdir(parents=True, exist_ok=True)
        if folder.is_dir():
            if trash.exists():
                shutil.rmtree(trash, ignore_errors=True)
            shutil.move(str(folder), str(trash))
        else:
            trash.mkdir(parents=True, exist_ok=True)
        note = {**asdict(upload), "deleted_by": user, "deleted_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
        if descriptions:
            note["descriptions"] = dict(descriptions)
        (trash / "upload.json").write_text(json.dumps(note, indent=2), encoding="utf-8")

    def purge_trash(self, now: dt.datetime | None = None) -> list[str]:
        """Remove the deleted uploads that have been in the trash longer than ``trash_days``; returns their ids."""
        trash = self.directory / TRASH
        if not trash.is_dir():
            return []
        now = now or dt.datetime.now(dt.UTC)
        purged = []
        for folder in trash.iterdir():
            try:
                deleted = dt.datetime.fromisoformat(json.loads((folder / "upload.json").read_text())["deleted_at"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if (now - deleted).total_seconds() > self.trash_days * 86400:
                shutil.rmtree(folder, ignore_errors=True)
                purged.append(folder.name)
        return purged

    def _trash_folder(self, upload_id: str) -> Path:
        """
        ``upload_id``'s folder directly inside the trash, as ``folder`` names one
        for a deleted upload: never a path that escapes the trash, the way
        ``add`` keeps an uploaded file's name to its last component.
        """
        name = Path(str(upload_id).replace("\\", "/")).name
        trash = self.directory / TRASH
        folder = (trash / name).resolve() if name and name not in (".", "..") else None
        if folder is None or not folder.is_relative_to(trash.resolve()):
            raise UploadError(f"There is no deleted upload {upload_id!r} in the trash.")
        return folder

    def recover(self, upload_id: str, *, app: t.Any) -> Upload:
        """Bring back the deleted upload ``upload_id`` from the trash, under a free name if its own was taken since."""
        if not is_admin(app):
            raise UploadError("Only admins can bring back deleted uploads.")
        trash = self._trash_folder(upload_id)
        try:
            note = json.loads((trash / "upload.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise UploadError(f"There is no deleted upload {upload_id!r} in the trash.") from exc
        fields = {key: note[key] for key in Upload.__dataclass_fields__ if key in note}
        with self._lock:
            upload = Upload(**{**fields, "ref": self._ref(fields["ref"])})
            folder = self.folder(upload)
            shutil.move(str(trash), str(folder))
            (folder / "upload.json").unlink(missing_ok=True)
            source = self._read(upload)
            self._uploads[upload.ref] = upload
            self._write_manifest()
            self.sources[upload.ref] = source
            sessions = list(self._editors.items())
        if isinstance(descriptions := note.get("descriptions"), Mapping) and descriptions:
            self.descriptions.put(upload.ref, descriptions)
        self._restore_descriptions(upload.ref, source)
        for editor, session in sessions:
            self._in_session(session, partial(_bind, editor, source, upload.ref))
        logger.info("Upload: %s brought back the upload %r (%s).", _identity_name(app), upload.ref, upload.filename)
        return upload

    @property
    def descriptions(self) -> DescriptionStore:
        """The table and column descriptions admins saved, kept beside the manifest."""
        if self._descriptions is None:
            from .metadata import DESCRIPTIONS_FILE, DescriptionStore

            self._descriptions = DescriptionStore(self.directory / DESCRIPTIONS_FILE)
        return self._descriptions

    def _restore_descriptions(self, ref: str, source: Source) -> None:
        """Apply the saved descriptions of ``ref`` to its new source, e.g. a source connected again."""
        try:
            self.descriptions.restore({ref: source})
        except Exception as exc:
            logger.warning("Could not apply the saved descriptions of %r: %s", ref, type(exc).__name__)

    def _pop_descriptions(self, ref: str) -> dict[str, t.Any]:
        """Remove the saved descriptions of the deleted upload ``ref``, so a new upload under its name starts without them."""
        try:
            return self.descriptions.pop(ref)
        except OSError as exc:
            logger.warning("Could not remove the saved descriptions of %r: %s", ref, type(exc).__name__)
            return {}

    def _forget_catalog(self, ref: str) -> None:
        from panel_flowdash.project import FILE_LOCK

        from .catalog import SECTION as CATALOG, raw_section

        try:
            with FILE_LOCK:
                section = raw_section(self.project)
                if ref in section:
                    section.pop(ref)
                    self.project.set(CATALOG, section)
        except (ProjectError, OSError) as exc:
            logger.warning("Could not remove the catalog settings of the deleted upload %r: %s", ref, type(exc).__name__)

    def _move_catalog(self, old: str, new: str) -> None:
        """Give the renamed source ``new`` the saved descriptions and catalog settings of ``old``."""
        try:
            self.descriptions.rename(old, new)
        except OSError as exc:
            logger.warning("Could not move the saved descriptions of %r: %s", old, type(exc).__name__)
        if self.project is None:
            return
        from panel_flowdash.project import FILE_LOCK

        from .catalog import SECTION as CATALOG, raw_section

        try:
            with FILE_LOCK:
                section = raw_section(self.project)
                if old in section:
                    section[new] = section.pop(old)
                    self.project.set(CATALOG, section)
        except (ProjectError, OSError) as exc:
            logger.warning("Could not move the catalog settings of the renamed source %r: %s", old, type(exc).__name__)

    # ------------------------------------------------------------------
    # Sessions

    @staticmethod
    def _in_session(session: _Session, callback: Callable[[], t.Any]) -> None:
        from .nodes import _schedule

        _schedule(callback, session.doc, session.loop)

    def attach(self, app: t.Any) -> t.Any:
        """
        Give ``app``'s session the uploads made from now on, and an Add data
        button in its dashboard bar, shown to someone ``offered`` says may
        upload.
        """
        editor = getattr(app, "editor", None)
        if editor is None:
            return None
        doc = pn.state.curdoc if getattr(pn.state.curdoc, "session_context", None) else None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        from .add_data import UploadButton

        with self._lock:
            self._editors[editor] = _Session(doc, loop)
        button = UploadButton(self, app)
        editor.toolbar_extra = [*editor.toolbar_extra, button]
        return button


def _bind(editor: t.Any, source: Source, ref: str) -> None:
    from .nodes import bind_source

    bind_source(editor, source, ref)


def _unbind(editor: t.Any, ref: str) -> None:
    from .nodes import unbind_source

    unbind_source(editor, ref)


_register()


__all__ = [
    "ENTRY_POINT_GROUP", "SECTION", "UPLOADS_KEY", "Connection", "Listing", "Preview", "TablePreview", "Upload",
    "UploadError", "UploadFormat", "UploadSettings", "Uploads", "excel_sheets", "extension_of", "read_file",
    "read_frames", "register_upload_handler", "resolved_location", "stored_location", "table_preview",
    "upload_formats", "upload_settings",
]
