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

The registry also lists the sources the app serves that no admin
connected, locked: those given to ``build_routes`` (in code or on the
command line) as defined in code, and uploads as defined in Data. They
can be checked, which lists their tables again, but not edited or
disconnected here.
"""
from __future__ import annotations

import datetime as dt
import typing as t
import weakref

from collections.abc import Mapping, Sequence

from panel_flowdash.sources import (
    ConnectedSource, SourceCheck, SourceError, SourceKind,
    SourceRegistry as _SourceRegistry, SourceRequest,
)

from .connectors import (
    LOCATION, Connector, ConnectorError, connectors, get_connector, masked,
    value_of,
)
from .uploads import (
    Connection, UploadError, Uploads, resolved_location,
)

if t.TYPE_CHECKING:
    from ..sources.base import Source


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


# Whether panel-flowdash lists a source locked, as defined elsewhere; an older one would offer to edit it.
_FD_LISTS_LOCKED = "defined_in" in getattr(ConnectedSource, "__dataclass_fields__", {})

# When each source served without an admin connecting it was last checked here, as an ISO 8601 time.
_CHECKED: weakref.WeakKeyDictionary[Source, str] = weakref.WeakKeyDictionary()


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
        """
        The request's values, with the secrets left empty taken from the
        source it edits, as long as it still connects to the same place: a
        stored password is never sent to a host the admin typed in.
        """
        values = _strings(request.values)
        connection = self.uploads.connection(request.replaces) if request.replaces else None
        if connection is None or request.kind != (connection.connector or LOCATION.name):
            return values
        if not connection.connector:
            if values.get("location") == connection.shown:
                values["location"] = resolved_location(connection)
            return values
        connector = self._connector(connection.connector)
        empty = [f for f in connector.fields if f.secret and not values.get(f.name)]
        if not empty:
            return values
        try:
            stored = Uploads._resolved(connection)
        except UploadError as exc:
            raise SourceError(str(exc)) from None
        empty = [f for f in empty if stored.get(f.name)]
        options = connection.options or {}
        moved = [
            name for name in connector.location_fields
            if value_of(connector, values, name) != value_of(connector, options, name)
        ]
        if empty and moved:
            raise SourceError(
                f"Enter the {' and '.join(f.label.lower() for f in empty)} again when you change where it connects."
            )
        for f in empty:
            values[f.name] = stored[f.name]
        return values

    def _read(self, request: SourceRequest) -> tuple[dict[str, str], list[str], Source]:
        """The values the request resolves to, and the tables and source read from them."""
        values = self._values(request)
        try:
            if request.kind == LOCATION.name:
                preview, source = self.uploads.read_location(values.get("location", ""), request.name, app=self.app)
            else:
                preview, source = self.uploads.read_connector(request.kind, values, request.name, app=self.app)
        except (UploadError, ConnectorError) as exc:
            raise SourceError(str(exc)) from None
        return values, list(preview.tables), source

    def test(self, request: SourceRequest) -> SourceCheck:
        """Read the source the request describes and list its tables, without connecting it."""
        try:
            _, tables, _ = self._read(request)
        except SourceError as exc:
            return SourceCheck(False, str(exc))
        return SourceCheck(True, "Connected.", tuple(tables))

    def connect(self, request: SourceRequest) -> ConnectedSource:
        """
        Connect the source the request describes for every session, or put
        it in the place of the one it edits. A source the dashboards read
        keeps its name.
        """
        self._refuse_rename_in_use(request)
        values, tables, source = self._read(request)
        try:
            if request.kind == LOCATION.name:
                connection = self.uploads.connect(
                    values.get("location", ""), request.name, app=self.app, source=source,
                    replaces=request.replaces, tables=tables,
                )
            else:
                connection = self.uploads.connect(
                    name=request.name, app=self.app, source=source, connector=request.kind, values=values,
                    replaces=request.replaces, tables=tables,
                )
        except UploadError as exc:
            raise SourceError(str(exc)) from None
        return self._source(connection)

    def _refuse_rename_in_use(self, request: SourceRequest) -> None:
        old = request.replaces
        if not old or self.uploads.connection(old) is None:
            return
        if self.uploads._ref(request.name or old, free={old}) == old:
            return
        if used := self.used_by(old):
            raise SourceError(
                f"{', '.join(used)} read{'s' if len(used) == 1 else ''} {old!r}, so it keeps its name; "
                "change it there first, or connect the source again under the new name."
            )

    # ------------------------------------------------------------------
    # Connected sources

    def _source(self, connection: Connection) -> ConnectedSource:
        """
        The card of ``connection``, from what it listed when it was connected
        or last checked; never queried here, so a slow or unreachable
        warehouse holds up no one. Unknown until it was listed.
        """
        problem = self.uploads.connection_problem(connection.ref)
        connector = get_connector(connection.connector) if connection.connector else LOCATION
        if connection.connector and connector is not None:
            values = masked(connector, connection.options or {})
        else:
            values = {"location": connection.shown}
        listing = None if problem else self.uploads.listing(connection.ref)
        if problem or (listing is not None and listing.error):
            status = "error"
        else:
            status = "unknown" if listing is None else "connected"
        return ConnectedSource(
            name=connection.ref,
            kind=connection.connector or LOCATION.name,
            status=status,
            message=problem or (listing and listing.error) or "",
            tables=listing.tables if listing else (),
            location=connection.shown,
            added_by=connection.added_by,
            added_at=connection.added_at,
            checked_at=listing.checked_at if listing else None,
            values=values,
        )

    def _served(self) -> dict[str, Source]:
        """The sources the app serves that no admin connected here, by ref: given in code, or uploaded."""
        with self.uploads._lock:
            connected = {connection.ref for connection in self.uploads.connections()}
            served = list(self.uploads.sources.items())
        return {ref: source for ref, source in served if ref not in connected}

    def _defined(self, ref: str, source: Source) -> ConnectedSource:
        """
        The locked row of ``ref``, served without an admin connecting it,
        from the tables it listed last; never queried here.
        """
        from panel_flowdash.value_text import redact_secrets

        from .catalog import known_tables, listing_error
        from .data import (
            _location, data_roots, display_path, source_kind,
        )
        from .nodes import served_file

        upload = self.uploads.get(ref)
        tables = known_tables(source)
        if tables is None and upload is not None:
            tables = upload.tables
        error = listing_error(source)
        if upload is not None:
            kind, location = "Upload", upload.filename
        else:
            kind, location = source_kind(source), _location(source, data_roots(self.uploads.project))
            if not location:
                files = [path for table in tables or () if (path := served_file(source, table))]
                location = ", ".join(dict.fromkeys(display_path(path).rsplit("/", 1)[-1] for path in files))
        return ConnectedSource(
            name=ref,
            kind=kind,
            status="error" if error else ("unknown" if tables is None else "connected"),
            message=error or "",
            tables=tuple(tables or ()),
            # A location given in code may carry a credential, e.g. DuckDB's md:db?motherduck_token=...
            location=redact_secrets(location),
            added_by=(upload.uploaded_by or None) if upload is not None else None,
            added_at=upload.uploaded_at if upload is not None else None,
            checked_at=_CHECKED.get(source),
            defined_in="Data" if upload is not None else "code",
            can_refresh=False,
        )

    def sources(self) -> list[ConnectedSource]:
        connected = [self._source(connection) for connection in self.uploads.connections()]
        if not _FD_LISTS_LOCKED:
            return connected
        return connected + [self._defined(ref, source) for ref, source in self._served().items()]

    def disconnect(self, name: str, person: str | None = None) -> None:
        if problems := self.uploads.disconnect(name, app=self.app):
            raise SourceError(" ".join(p.message for p in problems))

    def check(self, name: str) -> SourceCheck:
        """List the tables of source ``name`` again, connected here or served by the app."""
        from .access import can_access_source, is_admin

        # An explicit deny holds for admins too
        context = getattr(self.uploads, "project", None)
        context = getattr(context, "context", None)
        if not is_admin(self.app) or not can_access_source(name, context, app=self.app):
            return SourceCheck(False, f"You may not check {name!r}.")
        if self.uploads.connection(name) is None and (source := self._served().get(name)) is not None:
            return self._check_served(source)
        if problem := self.uploads.connection_problem(name):
            return SourceCheck(False, problem)
        listing = self.uploads.list_tables(name)
        if listing is None:
            return SourceCheck(False, f"There is no connected source {name!r} any more.")
        if listing.error:
            return SourceCheck(False, listing.error)
        return SourceCheck(True, "Connected.", listing.tables)

    @staticmethod
    def _check_served(source: Source) -> SourceCheck:
        from .catalog import list_tables, safe_error

        _CHECKED[source] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        try:
            tables = list_tables(source)
        except Exception as exc:
            return SourceCheck(False, f"Could not read it: {safe_error(exc)}")
        return SourceCheck(True, "Connected.", tuple(tables))

    def used_by(self, name: str) -> Sequence[str]:
        """The titles of the dashboards and reports whose spec reads source ``name``, for an admin only."""
        from .access import is_admin

        if not is_admin(self.app):
            return []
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
        if model.kind != "chat" and any((read := _lumen_read(item)) and read[0] == ref for item in model.items)
    ]


def _lumen_read(item: t.Any) -> tuple[str, str | None] | None:
    """The source ``ref`` and ``table`` a stored Lumen node reads, or None for any other node."""
    config = item.config or {}
    ref = config.get("ref")
    if not item.component_id.startswith("Lumen/") or not isinstance(ref, str) or not ref:
        return None
    table = config.get("table")
    return ref, table if isinstance(table, str) and table else None


def lineage_reads(model: t.Any) -> list[t.Any]:
    """
    What the nodes of the stored asset ``model`` read, for panel-flowdash's
    lineage (``FlowDashApp.lineage_reads``), which shows them as "Used by"
    in Admin, Sources: the source ``ref`` (and ``table``) of each Lumen
    node, and the ``source`` and ``table`` of any other node.
    """
    from panel_flowdash.lineage import DataRead, config_reads

    reads = [DataRead(*read, item.instance_id) for item in model.items if (read := _lumen_read(item))]
    return reads + config_reads(model)


def attach_source_registry(app: t.Any, uploads: Uploads | None) -> SourceRegistry | None:
    """Give ``app`` a registry of ``uploads``' sources, for its admin view's Sources section."""
    if uploads is None or "source_registry" not in app.param:
        return None
    registry = SourceRegistry(uploads, app)
    app.source_registry = registry
    return registry


__all__ = ["SourceRegistry", "attach_source_registry", "dashboards_using", "lineage_reads", "schema"]
