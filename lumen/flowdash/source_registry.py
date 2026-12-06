"""
The sources an admin connects from panel-flowdash's admin view (Admin,
Sources), for a Lumen FlowDash app: ``SourceRegistry`` offers each
connector of ``lumen.flowdash.connectors`` as a kind of source, a file,
URL or connection string, PostgreSQL, S3, Snowflake and BigQuery among
them, and lists, connects and disconnects them through the app's
``Uploads``. A connector whose package is not installed is offered as
needing it.

A source connected here is the same as one connected from the Add data
dialog: kept in the uploads manifest with its secrets encrypted by
panel-flowdash's secret store, connected again when the app starts, and
given to every open session at once, so its tables appear in Data, the
Ask chips and the catalog without a restart.
"""
from __future__ import annotations

import datetime as dt
import threading
import typing as t

from collections.abc import Mapping, Sequence

from panel_flowdash.sources import (
    ConnectedSource, SourceCheck, SourceError, SourceKind,
    SourceRegistry as _SourceRegistry, SourceRequest,
)

from .connectors import (
    LOCATION, Connector, ConnectorError, connectors, get_connector, masked,
)
from .uploads import Connection, UploadError, Uploads

if t.TYPE_CHECKING:
    from ..sources.base import Source

# The tables each connected source listed when it was connected or last checked, and when, by uploads and ref.
_CHECKED: dict[tuple[int, str], tuple[tuple[str, ...], str, str | None]] = {}
_CHECKED_LOCK = threading.Lock()


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def schema(connector: Connector) -> dict[str, t.Any]:
    """The JSON schema of ``connector``'s form, as panel-flowdash's Connect a source dialog reads it."""
    properties: dict[str, t.Any] = {}
    for f in connector.fields:
        spec: dict[str, t.Any] = {"type": "string", "title": f.label}
        if f.placeholder:
            spec["description"] = f.placeholder
        if f.secret:
            spec["writeOnly"] = True
        if f.multiline:
            spec["format"] = "textarea"
        if f.options:
            spec["oneOf"] = [{"const": value, "title": label} for label, value in f.options.items()]
        if f.when:
            spec["x-when"] = {f.when[0]: f.when[1]}
        properties[f.name] = spec
    return {
        "type": "object",
        "properties": properties,
        "required": [f.name for f in connector.fields if f.required],
    }


def _strings(values: Mapping[str, t.Any]) -> dict[str, str]:
    return {key: str(value) for key, value in values.items() if value is not None and value != ""}


class SourceRegistry(_SourceRegistry):
    """The connectors as kinds of source, and the sources ``uploads`` connected, for ``app``'s admin."""

    def __init__(self, uploads: Uploads, app: t.Any):
        self.uploads = uploads
        self.app = app

    # ------------------------------------------------------------------
    # Kinds

    def kinds(self) -> list[SourceKind]:
        return [
            SourceKind(
                name=connector.name,
                label=connector.label,
                schema=schema(connector),
                test=self.test,
                connect=self.connect,
                description=connector.hint,
                missing=connector.missing(),
            )
            for connector in connectors().values()
        ]

    def _connector(self, name: str) -> Connector:
        connector = get_connector(name)
        if connector is None:
            raise SourceError(f"No connector {name!r} is installed here.")
        return connector

    def _values(self, request: SourceRequest) -> dict[str, str]:
        """The request's values, with the secrets left empty taken from the source it edits."""
        values = _strings(request.values)
        connection = self.uploads.connection(request.replaces) if request.replaces else None
        if connection is None:
            return values
        if not connection.connector:
            if values.get("location") == connection.shown:
                from .uploads import resolved_location

                values["location"] = resolved_location(connection)
            return values
        try:
            stored = Uploads._resolved(connection)
        except UploadError as exc:
            raise SourceError(str(exc)) from None
        connector = self._connector(connection.connector)
        for f in connector.fields:
            if f.secret and not values.get(f.name) and stored.get(f.name):
                values[f.name] = stored[f.name]
        return values

    def _read(self, request: SourceRequest) -> tuple[list[str], Source]:
        values = self._values(request)
        try:
            if request.kind == LOCATION.name:
                preview, source = self.uploads.read_location(values.get("location", ""), request.name, app=self.app)
            else:
                preview, source = self.uploads.read_connector(request.kind, values, request.name, app=self.app)
        except (UploadError, ConnectorError) as exc:
            raise SourceError(str(exc)) from None
        return list(preview.tables), source

    def test(self, request: SourceRequest) -> SourceCheck:
        """Read the source the request describes and list its tables, without connecting it."""
        try:
            tables, _ = self._read(request)
        except SourceError as exc:
            return SourceCheck(False, str(exc))
        return SourceCheck(True, "Connected.", tuple(tables))

    def connect(self, request: SourceRequest) -> ConnectedSource:
        """Connect the source the request describes for every session, or put it in the place of the one it edits."""
        tables, source = self._read(request)
        values = self._values(request)
        try:
            if request.kind == LOCATION.name:
                connection = self.uploads.connect(
                    values.get("location", ""), request.name, app=self.app, source=source,
                    replaces=request.replaces,
                )
            else:
                connection = self.uploads.connect(
                    name=request.name, app=self.app, source=source, connector=request.kind, values=values,
                    replaces=request.replaces,
                )
        except UploadError as exc:
            raise SourceError(str(exc)) from None
        self._checked(connection.ref, tuple(tables), "connected")
        return self._source(connection)

    # ------------------------------------------------------------------
    # Connected sources

    def _checked(self, ref: str, tables: tuple[str, ...], status: str, message: str | None = None) -> None:
        with _CHECKED_LOCK:
            _CHECKED[(id(self.uploads), ref)] = (tables, _now(), message if status == "error" else None)

    def _tables(self, connection: Connection) -> tuple[tuple[str, ...], str | None]:
        """The tables a source listed when last checked, and when; listed now if it never was."""
        with _CHECKED_LOCK:
            known = _CHECKED.get((id(self.uploads), connection.ref))
        if known is not None:
            return known[0], known[1]
        source = self.uploads.sources.get(connection.ref)
        if source is None:
            return (), None
        from .nodes import listed_tables

        try:
            tables = tuple(listed_tables(source))
        except Exception:
            return (), None
        self._checked(connection.ref, tables, "connected")
        return tables, None

    def _source(self, connection: Connection) -> ConnectedSource:
        problem = self.uploads.connection_problem(connection.ref)
        connector = get_connector(connection.connector) if connection.connector else LOCATION
        if connection.connector and connector is not None:
            values = masked(connector, connection.options or {})
        else:
            values = {"location": connection.shown}
        tables, checked = ((), None) if problem else self._tables(connection)
        with _CHECKED_LOCK:
            failed = _CHECKED.get((id(self.uploads), connection.ref), ((), None, None))[2]
        return ConnectedSource(
            name=connection.ref,
            kind=connection.connector or LOCATION.name,
            status="error" if problem or failed else "connected",
            message=problem or failed or "",
            tables=tables,
            location=connection.shown,
            added_by=connection.added_by,
            added_at=connection.added_at,
            checked_at=checked,
            values=values,
        )

    def sources(self) -> list[ConnectedSource]:
        return [self._source(connection) for connection in self.uploads.connections()]

    def disconnect(self, name: str, person: str | None = None) -> None:
        if problems := self.uploads.disconnect(name, app=self.app):
            raise SourceError(" ".join(p.message for p in problems))
        with _CHECKED_LOCK:
            _CHECKED.pop((id(self.uploads), name), None)

    def check(self, name: str) -> SourceCheck:
        """List the tables of connected source ``name`` again."""
        if problem := self.uploads.connection_problem(name):
            return SourceCheck(False, problem)
        source = self.uploads.sources.get(name)
        if source is None:
            return SourceCheck(False, f"There is no connected source {name!r} any more.")
        from panel_flowdash.value_text import error_text, redact_secrets

        from .nodes import listed_tables

        try:
            tables = tuple(listed_tables(source))
        except Exception as exc:
            message = f"Could not read it: {redact_secrets(error_text(exc))}"
            self._checked(name, (), "error", message)
            return SourceCheck(False, message)
        self._checked(name, tables, "connected")
        return SourceCheck(True, "Connected.", tables)

    def used_by(self, name: str) -> Sequence[str]:
        """The titles of the dashboards and reports whose spec reads source ``name``."""
        return dashboards_using(getattr(self.app, "store", None), name)


def dashboards_using(store: t.Any, ref: str) -> list[str]:
    """The titles of the dashboards and reports in ``store`` with a Lumen node reading the source ``ref``."""
    if store is None or not hasattr(store, "all_assets"):
        return []
    try:
        assets = store.all_assets(None)
    except Exception:
        return []
    return [
        model.title for model in assets
        if model.kind != "chat" and any(
            item.component_id.startswith("Lumen/") and (item.config or {}).get("ref") == ref for item in model.items
        )
    ]


def attach_source_registry(app: t.Any, uploads: Uploads | None) -> SourceRegistry | None:
    """Give ``app`` a registry of ``uploads``' sources, for its admin view's Sources section."""
    if uploads is None or "source_registry" not in app.param:
        return None
    registry = SourceRegistry(uploads, app)
    app.source_registry = registry
    return registry


__all__ = ["SourceRegistry", "attach_source_registry", "dashboards_using", "schema"]
