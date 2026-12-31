"""
Connectors: the kinds of source an admin can connect from the Add data
dialog, each declaring the fields its form asks for, which of them are
secret and how the source is built from them.

A connection keeps the fields that are not secret in the uploads
manifest as written. Each secret field is kept as written when it is a
``${VARIABLE}`` reference, read from the server's environment when it
connects; the others are encrypted together with panel-flowdash's secret
store, the one the admin view stores model provider keys with, and never
written out in plain text. ``stored_values`` and ``resolved_values`` do
the two directions.

A reference may only name a variable the server's operator allows in
``FLOWDASH_CONNECTOR_SECRET_ENV_VARS`` (comma-separated names or glob
patterns, by default ``FLOWDASH_CONNECTOR_*``), as panel-flowdash limits
the references of ``mcp:`` servers, so an admin cannot send the server's
other secrets, e.g. ``AWS_SECRET_ACCESS_KEY``, to a database of their
choosing. Only secret fields are read from the environment; the others,
which a source card, its tables' names and driver errors may show, are
taken as written.

``LOCATION`` is the connector of a path, URL or connection string, as
``lumen serve`` takes them; ``Uploads.read_location`` reads it. Snowflake
and BigQuery have logins that do not fit a URL; PostgreSQL and S3 ask for
their parts so the password or secret key is a field of its own. dbt
adds no source: a connector with ``configure`` writes the project file
instead, here the ``metrics: dbt:`` entry of a dbt Semantic Layer. A
package adds a connector with ``register_connector``.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import typing as t

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec

if t.TYPE_CHECKING:
    from ..sources.base import Source
    from .project import Project

# The whole of a value that is a reference to an environment variable, e.g. ${FLOWDASH_CONNECTOR_SF_PASSWORD}.
_REFERENCE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
# A reference inside a location, e.g. postgresql://ana:${FLOWDASH_CONNECTOR_PG_PASSWORD}@host/db.
_REFERENCES = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}")

SECRET_ENV_VARS_ENV = "FLOWDASH_CONNECTOR_SECRET_ENV_VARS"

DEFAULT_SECRET_ENV_VARS: tuple[str, ...] = ("FLOWDASH_CONNECTOR_*",)


class ConnectorError(ValueError):
    """Why a connector's fields cannot make a source, to show the admin."""


@dataclass(frozen=True)
class Configured:
    """
    What adding a connector with ``configure`` gives: the ``summary`` and
    ``names`` (e.g. of metrics) its preview shows, and the ``note`` by Add.
    """

    summary: str
    names: tuple[str, ...]
    note: str


@dataclass(frozen=True)
class Field:
    """One field of a connector's form."""

    name: str
    label: str
    secret: bool = False
    required: bool = False
    placeholder: str = ""
    multiline: bool = False
    options: Mapping[str, str] | None = None
    """For a choice, its options by label; the first is the default."""
    when: tuple[str, str] | None = None
    """``(field, value)``: the field is only asked for, and only used, while ``field`` has ``value``."""
    sources: bool = False
    """A choice of the SQL sources the app serves, which the dialog offers as its options."""

    @property
    def default(self) -> str:
        return next(iter(self.options.values())) if self.options else ""


@dataclass(frozen=True)
class Connector[Input, Output]:
    """
    A kind of source: its fields, ``build``, which makes the source from
    their values, and ``describe``, the location a source card shows for
    them, which holds no secret.
    """

    name: str
    label: str
    fields: tuple[Field, ...]
    build: Callable[[Input], Output]
    describe: Callable[[dict[str, str]], str]
    hint: str = ""
    requires: tuple[str, ...] = ()
    """The modules the source needs, e.g. ``snowflake.connector``; ``psycopg2|psycopg`` is either of them."""
    extra: str = ""
    """The ``lumen`` extra that installs them."""
    location_fields: tuple[str, ...] = ()
    """The fields that say where it connects, e.g. the host; a stored secret is only reused while they stay the same."""
    together: tuple[tuple[str, ...], ...] = ()
    """Groups of fields given all or none, e.g. an access key ID and its secret."""
    hosts: tuple[str, ...] = ()
    """The fields naming a host or URL it connects to, which ``outbound.check_host`` checks where people sign in."""
    group: str = "Other"
    """The heading its tile is under in the Add data dialog, e.g. "Warehouses"."""
    icon: str = ""
    """The file name of its logo under ``lumen/flowdash/static/connectors``; empty for a generic glyph."""
    configure: Callable[[Project, dict[str, str], bool], None] | None = None
    """
    For a connector that configures the project rather than adding a
    source, e.g. a semantic layer: writes its values, as entered, to the
    project file (the ``bool`` says whether people sign in, for
    ``encrypt_secret``), raising ``ConnectorError`` if it can't. Its
    ``build`` then checks the values with the service and returns a
    ``Configured`` saying what adding it gives.
    """

    def available(self) -> bool:
        return all(_importable(*group.split("|")) for group in self.requires)

    def missing(self) -> str | None:
        """Why the source can't be built here, or None."""
        if self.available():
            return None
        extra = f" Install it with `pip install 'lumen[{self.extra}]'`." if self.extra else ""
        needs = ", ".join(" or ".join(group.split("|")) for group in self.requires)
        return f"Connecting {self.label} needs {needs}, which this server does not have.{extra}"

    def active(self, values: Mapping[str, str]) -> list[Field]:
        """The fields that apply to ``values``: those without a ``when`` and those whose ``when`` holds."""
        return [f for f in self.fields if f.when is None or value_of(self, values, f.when[0]) == f.when[1]]

    def location(self, values: Mapping[str, str]) -> dict[str, str]:
        """The active destination fields, including defaults omitted from storage."""
        return {
            f.name: value_of(self, values, f.name) for f in self.active(values) if f.name in self.location_fields
        }

    def problems(self, values: Mapping[str, str]) -> list[str]:
        problems = [f"{f.label} is required." for f in self.active(values) if f.required and not values.get(f.name)]
        labels = {f.name: f.label for f in self.fields}
        for group in self.together:
            given = [name for name in group if values.get(name)]
            if given and len(given) < len(group):
                problems.append(f"{' and '.join(labels[name] for name in group)} go together: give both or neither.")
        return problems

    def check_hosts(self, values: Mapping[str, str], environ: Mapping[str, str] | None = None) -> None:
        """Raise ``outbound.OutboundError`` if a host ``values`` connect to is one connections may not reach."""
        from .outbound import check_host, endpoint_host

        for name in self.hosts:
            if value := (values.get(name) or "").strip():
                check_host(endpoint_host(value), environ)


def _importable(*modules: str) -> bool:
    """Whether any of ``modules`` can be imported."""
    for module in modules:
        try:
            if find_spec(module) is not None:
                return True
        except (ImportError, ValueError):
            continue
    return False


def allowed_env_vars(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The names or glob patterns of the environment variables a connection may reference."""
    env = os.environ if environ is None else environ
    if SECRET_ENV_VARS_ENV in env:
        return tuple(item.strip() for item in env[SECRET_ENV_VARS_ENV].split(",") if item.strip())
    return DEFAULT_SECRET_ENV_VARS


def check_references(text: str, environ: Mapping[str, str] | None = None, also: Sequence[str] = ()) -> None:
    """
    Raise ``ConnectorError`` if ``text`` references an environment variable
    that is not allowed; ``also`` names more that are, e.g. a service's own.
    """
    patterns = (*allowed_env_vars(environ), *also)
    for name in _REFERENCES.findall(text or ""):
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
            continue
        if not patterns:
            raise ConnectorError(
                f"${{{name}}} is not read: this server allows no environment variables in connections."
            )
        raise ConnectorError(
            f"${{{name}}} is not read: connections may only reference environment variables named "
            f"{', '.join(patterns)}. The server's operator allows others in {SECRET_ENV_VARS_ENV}."
        )


def expand_references(text: str, environ: Mapping[str, str] | None = None) -> str:
    """``text`` with its ``${VARIABLE}`` references read from the environment, if each is allowed."""
    from panel_flowdash.project import expand_env

    check_references(text, environ)
    try:
        return expand_env(text, environ)
    except ValueError as exc:
        raise ConnectorError(str(exc)) from None


def _is_reference(value: str) -> bool:
    return bool(_REFERENCE.match(value.strip()))


def expanded_values(
    connector: Connector, values: Mapping[str, str], environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """``values`` with each secret field written as a ``${VARIABLE}`` reference read from the environment."""
    secret = {f.name for f in connector.fields if f.secret}
    return {
        key: expand_references(value.strip(), environ) if key in secret and _is_reference(value) else value
        for key, value in values.items()
    }


def value_of(connector: Connector, values: Mapping[str, str], name: str) -> str:
    """The value of the field ``name``, or its default."""
    if (value := values.get(name)):
        return value
    return next((f.default for f in connector.fields if f.name == name), "")


def reuse_secrets(
    connector: Connector, values: dict[str, str], stored: Mapping[str, str], options: Mapping[str, str],
) -> None:
    """Restore empty secret fields only for the same destination."""
    empty = [f for f in connector.fields if f.secret and not values.get(f.name) and stored.get(f.name)]
    if empty and connector.location(values) != connector.location(options):
        raise ConnectorError(
            f"Enter the {' and '.join(f.label.lower() for f in empty)} again when you change where it connects."
        )
    for f in empty:
        values[f.name] = stored[f.name]


def stored_values(
    connector: Connector, values: Mapping[str, str], *, signed_in: bool = False,
) -> tuple[dict[str, str], dict[str, str] | None]:
    """
    What the manifest keeps of ``values``: the fields that apply, with each
    secret written out left out, and those secrets encrypted together.
    Raises ``ConnectorError`` when there are secrets to keep and nothing
    here can encrypt them; with ``signed_in`` (people sign in to the app)
    that includes a server without ``FLOWDASH_SECRET_KEY``, as
    ``panel_flowdash.secret_store.encrypt_secret`` asks.
    """
    from panel_flowdash.secret_store import (
        INSTALL_HINT, SecretError, encrypt_secret, encryption_available,
    )

    kept: dict[str, str] = {}
    secrets: dict[str, str] = {}
    for f in connector.active(values):
        value = (values.get(f.name) or "").strip() if not f.multiline else (values.get(f.name) or "")
        if not value.strip():
            continue
        if f.secret and not _is_reference(value):
            secrets[f.name] = value
        else:
            if f.secret:
                check_references(value)
            kept[f.name] = value.strip()
    if not secrets:
        return kept, None
    if not encryption_available():
        raise ConnectorError(
            f"{INSTALL_HINT} Or write each secret as a reference to an environment variable the server has, "
            "e.g. ${FLOWDASH_CONNECTOR_SNOWFLAKE_PASSWORD}."
        )
    try:
        return kept, encrypt_secret(json.dumps(secrets), signed_in=signed_in)
    except SecretError as exc:
        raise ConnectorError(f"Could not store its credentials: {exc}") from None


def resolved_values(
    connector: Connector, options: Mapping[str, str], secret: Mapping[str, str] | None,
) -> dict[str, str]:
    """
    The values a connection was made with: ``options`` with the secrets
    decrypted and each secret field written as a ``${VARIABLE}`` read from
    the environment. Raises ``ConnectorError`` saying why they cannot be
    read, never what they are.
    """
    from panel_flowdash.secret_store import SecretError, resolve_secret

    try:
        values = expanded_values(connector, options)
        if secret:
            decrypted = json.loads(resolve_secret(secret) or "{}")
            if not isinstance(decrypted, dict):
                raise ValueError("The stored credentials are not readable.")
            values.update(decrypted)
        return values
    except (SecretError, ValueError) as exc:
        raise ConnectorError(f"Its credentials can't be read, so it is not connected. {exc}") from None


def masked(connector: Connector, values: Mapping[str, str]) -> dict[str, str]:
    """``values`` to fill a form in again with: references kept, secrets written out left empty."""
    return {
        f.name: values[f.name] for f in connector.fields
        if f.name in values and (not f.secret or _is_reference(values[f.name]))
    }


# ---------------------------------------------------------------------------
# The connectors

_CONNECTORS: dict[str, Connector] = {}


def register_connector(connector: Connector) -> Connector:
    """Offer ``connector`` in the Add data dialog, replacing one of its name."""
    _CONNECTORS[connector.name] = connector
    return connector


def connectors() -> dict[str, Connector]:
    """The connectors by name, ``LOCATION`` first."""
    return dict(_CONNECTORS)


def get_connector(name: str) -> Connector | None:
    return _CONNECTORS.get(name)


def _location_only(values: dict[str, str]) -> Source:
    raise ConnectorError("A location is read by Uploads.read_location.")


LOCATION = register_connector(Connector(
    name="location", label="File, URL or connection string",
    fields=(Field(
        "location", "File, URL or connection string", required=True,
        placeholder="e.g. windfarm.duckdb, https://example.com/data.parquet or postgresql://user@host/db",
    ),),
    build=_location_only, describe=lambda values: values.get("location", ""), group="Files and URLs",
    hint="Read as lumen serve reads its data. A password is stored encrypted, or write it as "
         "${FLOWDASH_CONNECTOR_...} to read it from the server's environment.",
))


def _split(text: str) -> list[str]:
    return [item.strip() for item in re.split(r"[,\s]+", text or "") if item.strip()]


def _snowflake(values: dict[str, str]) -> Source:
    from ..sources.snowflake import SnowflakeSource

    params: dict[str, t.Any] = {
        "account": values["account"], "user": values["user"], "database": values["database"],
    }
    for name in ("warehouse", "schema"):
        if values.get(name):
            params[name] = values[name]
    if values.get("role"):
        params["conn_kwargs"] = {"role": values["role"]}
    if values.get("auth") == "key_pair":
        # SnowflakeSource reads a private_key naming a file from disk, which a pasted key must never do.
        if "-----BEGIN" not in values["private_key"]:
            raise ConnectorError("The private key is not a PEM key; paste the contents of the .p8 key file.")
        params["authenticator"] = "SNOWFLAKE_JWT"
        params["private_key"] = values["private_key"]
        if values.get("private_key_password"):
            params["private_key_password"] = values["private_key_password"]
    else:
        params["authenticator"] = "snowflake"
        params["password"] = values["password"]
    if tables := _split(values.get("tables", "")):
        params["tables"] = tables
    return SnowflakeSource(**params)


def _snowflake_location(values: dict[str, str]) -> str:
    path = "/".join(part for part in (values.get("database"), values.get("schema")) if part)
    return f"snowflake://{values.get('user', '')}@{values.get('account', '')}/{path}"


SNOWFLAKE = register_connector(Connector(
    name="snowflake", label="Snowflake",
    fields=(
        Field("account", "Account", required=True, placeholder="e.g. myorg-myaccount"),
        Field("user", "User", required=True, placeholder="e.g. LUMEN_SERVICE"),
        Field("auth", "Sign in with", options={"Password": "password", "Key pair": "key_pair"}),
        Field("password", "Password", secret=True, required=True, when=("auth", "password")),
        Field("private_key", "Private key (PEM)", secret=True, required=True, multiline=True,
              placeholder="The contents of the .p8 key file", when=("auth", "key_pair")),
        Field("private_key_password", "Private key passphrase", secret=True, when=("auth", "key_pair")),
        Field("database", "Database", required=True, placeholder="e.g. ANALYTICS"),
        Field("schema", "Schema", placeholder="e.g. PUBLIC"),
        Field("warehouse", "Warehouse", placeholder="e.g. COMPUTE_WH"),
        Field("role", "Role", placeholder="The user's default role"),
        Field("tables", "Tables", placeholder="All tables of the database; or e.g. ORDERS, CUSTOMERS"),
    ),
    build=_snowflake, describe=_snowflake_location, requires=("snowflake.connector", "cryptography"),
    location_fields=("account",),
    extra="snowflake", group="Warehouses", icon="snowflake.svg",
    hint="A password or private key is stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to read it from "
         "the server's environment. Browser sign-in (SSO) is not offered, as the server has no browser to sign in with.",
))


def _service_account(text: str) -> dict[str, t.Any]:
    try:
        info = json.loads(text)
    except ValueError:
        raise ConnectorError("The service account key is not JSON; paste the key file Google Cloud gave you.") from None
    if not isinstance(info, dict) or info.get("type") != "service_account":
        raise ConnectorError("That is not a service account key: its JSON has no \"type\": \"service_account\".")
    return info


def _bigquery(values: dict[str, str]) -> Source:
    from ..sources.bigquery import BigQuerySource

    info = _service_account(values["service_account"])
    params: dict[str, t.Any] = {
        "service_account_info": info, "project_id": values.get("project_id") or info.get("project_id") or "",
    }
    if values.get("location"):
        params["location"] = values["location"]
    if datasets := _split(values.get("datasets", "")):
        params["datasets"] = datasets
    return BigQuerySource(**params)


def _bigquery_location(values: dict[str, str]) -> str:
    project = values.get("project_id", "")
    if not project and values.get("service_account"):
        try:
            project = json.loads(values["service_account"]).get("project_id", "")
        except (ValueError, AttributeError):
            project = ""
    datasets = ",".join(_split(values.get("datasets", "")))
    return f"bigquery://{project}" + (f"/{datasets}" if datasets else "")


BIGQUERY = register_connector(Connector(
    name="bigquery", label="BigQuery",
    fields=(
        Field("service_account", "Service account key (JSON)", secret=True, required=True, multiline=True,
              placeholder='{"type": "service_account", "project_id": ...}'),
        Field("project_id", "Project", placeholder="The key's project"),
        Field("datasets", "Datasets", placeholder="All datasets; or e.g. sales, marketing"),
        Field("location", "Location", placeholder="e.g. US or europe-west3"),
    ),
    build=_bigquery, describe=_bigquery_location, requires=("google.cloud.bigquery",), extra="bigquery",
    group="Warehouses", icon="googlebigquery.svg",
    location_fields=("project_id",),
    hint="The key is stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to read it from the server's "
         "environment.",
))


def _server(values: Mapping[str, str], default_port: int, *names: str) -> tuple[str, int]:
    """
    The host and port ``values`` name, refusing a host, or a field of
    ``names`` (e.g. the database), that would add a path or options to the
    URL SQLAlchemy builds.
    """
    try:
        port = int(values.get("port") or default_port)
    except ValueError:
        raise ConnectorError("The port is not a number.") from None
    if not 0 < port < 65536:
        raise ConnectorError("The port is not a port number.")
    # SQLAlchemy renders the host and database unquoted, so these characters would start URL options.
    host = values["host"].strip()
    if any(char in host for char in "/?#@\\%&,") or any(char.isspace() for char in host):
        raise ConnectorError("The host is a host name or address, without a path or options.")
    for name in names:
        if any(char in (values.get(name) or "") for char in "/?#&"):
            raise ConnectorError(f"The {name} is a name, without a path or options.")
    return host, port


def _postgres(values: dict[str, str]) -> Source:
    from sqlalchemy.engine import URL

    host, port = _server(values, 5432, "database")
    driver = "postgresql+psycopg2" if _importable("psycopg2") else "postgresql+psycopg"
    query = {"sslmode": values["sslmode"]} if values.get("sslmode") else {}
    url = URL.create(
        driver, username=values["user"], password=values.get("password") or None, host=host, port=port,
        database=values["database"], query=query,
    )
    return _sqlalchemy_source(url, values, schema=values.get("schema"))


def _postgres_location(values: dict[str, str]) -> str:
    return _location("postgresql", values, "5432", "database")


POSTGRES = register_connector(Connector(
    name="postgres", label="PostgreSQL",
    fields=(
        Field("host", "Host", required=True, placeholder="e.g. db.example.com"),
        Field("port", "Port", placeholder="5432"),
        Field("database", "Database", required=True, placeholder="e.g. analytics"),
        Field("user", "User", required=True, placeholder="e.g. lumen_reader"),
        Field("password", "Password", secret=True, placeholder="Empty for a server that trusts this one"),
        Field("schema", "Schema", placeholder="public"),
        Field("sslmode", "SSL", options={
            "Prefer": "prefer", "Require": "require", "Verify the certificate": "verify-full", "Off": "disable",
        }),
        Field("tables", "Tables", placeholder="All tables of the schema; or e.g. orders, customers"),
    ),
    build=_postgres, describe=_postgres_location, requires=("sqlalchemy", "psycopg2|psycopg"),
    location_fields=("host", "port", "database", "sslmode"), hosts=("host",), group="Databases", icon="postgresql.svg",
    hint="The password is stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to read it from the "
         "server's environment.",
))


def _sql_text(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _file_tables(
    paths: list[str], valid: Callable[[str], bool], kind: str, *, delta: bool = False,
) -> dict[str, str]:
    """
    A table for each of ``paths``, read by DuckDB, named after its file;
    ``valid`` says which paths are ``kind``. With ``delta`` a folder, a
    path without a file suffix or a ``*``, is read as a Delta table.
    """
    tables: dict[str, str] = {}
    for path in paths:
        if not valid(path):
            raise ConnectorError(f"{path} is not {kind}.")
        name = re.sub(r"\W+", "_", path.rstrip("/").rsplit("/", 1)[-1].split(".", 1)[0].replace("*", "")).strip("_")
        name = base = name or "data"
        n = 1
        while name in tables:
            n += 1
            name = f"{base}_{n}"
        lower = path.lower()
        if lower.endswith((".csv", ".csv.gz", ".tsv")):
            reader = "read_csv_auto"
        elif lower.endswith((".parquet", ".parq")):
            reader = "read_parquet"
        elif delta and "*" not in path and "." not in path.rstrip("/").rsplit("/", 1)[-1]:
            reader = "delta_scan"
        elif delta:
            raise ConnectorError(
                f"{path} is not a Parquet or CSV file or a Delta table; give a path ending in .parquet or .csv, "
                "or the folder of a Delta table."
            )
        else:
            raise ConnectorError(f"{path} is not a Parquet or CSV file; give a path ending in .parquet or .csv.")
        tables[name] = f"SELECT * FROM {reader}({_sql_text(path)})"
    return tables


def _s3_tables(paths: list[str]) -> dict[str, str]:
    return _file_tables(paths, lambda path: path.startswith("s3://"), "an s3:// path")


def _s3(values: dict[str, str]) -> Source:
    from ..sources.duckdb import DuckDBSource

    paths = _split(values.get("paths", ""))
    if not paths:
        raise ConnectorError("Give at least one s3:// path.")
    tables = _s3_tables(paths)
    secret = ["TYPE s3"]
    if values.get("access_key_id") and values.get("secret_access_key"):
        secret += [f"KEY_ID {_sql_text(values['access_key_id'])}", f"SECRET {_sql_text(values['secret_access_key'])}"]
    if values.get("region"):
        secret.append(f"REGION {_sql_text(values['region'])}")
    if endpoint := values.get("endpoint", "").strip():
        host = re.sub(r"^https?://", "", endpoint).rstrip("/")
        secret += [f"ENDPOINT {_sql_text(host)}", "URL_STYLE 'path'"]
        if endpoint.startswith("http://"):
            secret.append("USE_SSL false")
    initializers = ["INSTALL httpfs;", "LOAD httpfs;", f"CREATE OR REPLACE SECRET ({', '.join(secret)});"]
    return DuckDBSource(uri=":memory:", initializers=initializers, tables=tables)


def _paths_location(values: dict[str, str], empty: str) -> str:
    paths = _split(values.get("paths", ""))
    return paths[0] + (f" and {len(paths) - 1} more" if len(paths) > 1 else "") if paths else empty


def _s3_location(values: dict[str, str]) -> str:
    return _paths_location(values, "s3://")


S3 = register_connector(Connector(
    name="s3", label="S3 (Parquet or CSV)",
    fields=(
        Field("paths", "Files", required=True, multiline=True,
              placeholder="s3://bucket/sales/orders.parquet, one per line; a * matches many files"),
        Field("region", "Region", placeholder="e.g. eu-central-1"),
        Field("access_key_id", "Access key ID", placeholder="Empty for a public bucket"),
        Field("secret_access_key", "Secret access key", secret=True),
        Field("endpoint", "Endpoint", placeholder="For S3-compatible storage, e.g. https://minio.example.com"),
    ),
    build=_s3, describe=_s3_location, requires=("duckdb",),
    location_fields=("endpoint",), hosts=("endpoint",), together=(("access_key_id", "secret_access_key"),),
    group="Lakes and object storage",
    hint="Each file is a table, read by DuckDB. The secret key is stored encrypted, or write it as "
         "${FLOWDASH_CONNECTOR_...} to read it from the server's environment.",
))


def _host(value: str, label: str, example: str) -> str:
    """``value``, a host name or ``https://`` and one, as a bare host name; a port goes in its own field."""
    from .outbound import OutboundError, endpoint_host

    bare = re.sub(r"^https://", "", value.strip(), flags=re.I).rstrip("/").lower().rstrip(".")
    try:
        if endpoint_host(value) == bare:
            return bare
    except OutboundError:
        pass
    raise ConnectorError(f"The {label} is a host name, e.g. {example}, without a path or port.")


def _port(values: dict[str, str], default: int) -> int:
    try:
        port = int(values.get("port") or default)
    except ValueError:
        raise ConnectorError("The port is not a number.") from None
    if not 0 < port < 65536:
        raise ConnectorError("The port is not a port number.")
    return port


class _DatabricksOAuth:
    """
    The ``credentials_provider`` of a Databricks service principal signing
    in with OAuth machine-to-machine: a token from the workspace's own
    token endpoint, fetched again shortly before it expires. Reads nothing
    from the environment or a config file, as the Databricks SDK would.
    """

    def __init__(self, host: str, client_id: str, client_secret: str):
        import threading

        self._url = f"https://{host}/oidc/v1/token"
        self._auth = (client_id, client_secret)
        self._lock = threading.Lock()
        self._token = ""
        self._expires = 0.0

    def __repr__(self) -> str:
        # Stable across builds of one connection, for the source's cache key; never the secret.
        return f"_DatabricksOAuth({self._url!r}, client_id={self._auth[0]!r})"

    def __call__(self) -> Callable[[], dict[str, str]]:
        return self._headers

    def _headers(self) -> dict[str, str]:
        import time

        import requests

        with self._lock:
            if not self._token or time.monotonic() > self._expires - 60:
                response = requests.post(
                    self._url, data={"grant_type": "client_credentials", "scope": "all-apis"}, auth=self._auth,
                    timeout=30, allow_redirects=False,
                )
                if response.status_code != 200:
                    raise ConnectorError(
                        f"Databricks refused the service principal's client ID and secret (HTTP {response.status_code})."
                    )
                try:
                    token = response.json()
                    access_token = token["access_token"]
                    expires = float(token.get("expires_in") or 3600)
                except (ValueError, KeyError, TypeError, AttributeError):
                    raise ConnectorError("Databricks answered the sign-in without an access token.") from None
                self._token = access_token
                self._expires = time.monotonic() + expires
            return {"Authorization": f"Bearer {self._token}"}


# A warehouse's HTTP path, e.g. /sql/1.0/warehouses/abc123, or a cluster's, sql/protocolv1/o/123/0123-456-abc.
_HTTP_PATH = re.compile(r"/?[A-Za-z0-9_.\-]+(/[A-Za-z0-9_.\-]+)*")


def _databricks(values: dict[str, str]) -> Source:
    from sqlalchemy.engine import URL

    from ..sources.sqlalchemy import SQLAlchemySource

    host = _host(values["server_hostname"], "server hostname", "dbc-a1b2c3d4-e5f6.cloud.databricks.com")
    http_path = values["http_path"].strip()
    if not _HTTP_PATH.fullmatch(http_path):
        raise ConnectorError("The HTTP path is the warehouse's path, e.g. /sql/1.0/warehouses/abc123.")
    query = {"http_path": http_path}
    for name in ("catalog", "schema"):
        if values.get(name):
            query[name] = values[name].strip()
    params: dict[str, t.Any] = {}
    if values.get("auth") == "oauth":
        url = URL.create("databricks", host=host, query=query)
        params["connect_args"] = {
            "credentials_provider": _DatabricksOAuth(host, values["client_id"].strip(), values["client_secret"]),
        }
    else:
        url = URL.create("databricks", username="token", password=values["token"].strip(), host=host, query=query)
    params["url"] = url.render_as_string(hide_password=False)
    if values.get("schema"):
        params["schema"] = values["schema"].strip()
    if tables := _split(values.get("tables", "")):
        params["tables"] = tables
    return SQLAlchemySource(**params)


def _databricks_location(values: dict[str, str]) -> str:
    path = "/".join(part for part in (values.get("catalog"), values.get("schema")) if part)
    return f"databricks://{values.get('server_hostname', '').removeprefix('https://').strip('/')}" + (
        f"/{path}" if path else ""
    )


DATABRICKS = register_connector(Connector(
    name="databricks", label="Databricks",
    fields=(
        Field("server_hostname", "Server hostname", required=True,
              placeholder="e.g. dbc-a1b2c3d4-e5f6.cloud.databricks.com"),
        Field("http_path", "HTTP path", required=True, placeholder="e.g. /sql/1.0/warehouses/abc123"),
        Field("auth", "Sign in with", options={
            "Personal access token": "token", "OAuth service principal": "oauth",
        }),
        Field("token", "Access token", secret=True, required=True, when=("auth", "token")),
        Field("client_id", "Client ID", required=True, when=("auth", "oauth"),
              placeholder="The service principal's application ID"),
        Field("client_secret", "Client secret", secret=True, required=True, when=("auth", "oauth")),
        Field("catalog", "Catalog", placeholder="The workspace's default, e.g. main"),
        Field("schema", "Schema", placeholder="e.g. default"),
        Field("tables", "Tables", placeholder="All tables of the schema; or e.g. orders, customers"),
    ),
    build=_databricks, describe=_databricks_location, requires=("sqlalchemy", "databricks.sqlalchemy"),
    extra="databricks", location_fields=("server_hostname", "http_path"), hosts=("server_hostname",),
    group="Warehouses", icon="databricks.svg",
    hint="From the warehouse's Connection details. The token or client secret is stored encrypted, or write it as "
         "${FLOWDASH_CONNECTOR_...} to read it from the server's environment.",
))


# ---------------------------------------------------------------------------
# Databases and warehouses reached through SQLAlchemy


def _sqlalchemy_source(url: t.Any, values: Mapping[str, str], **params: t.Any) -> Source:
    from ..sources.sqlalchemy import SQLAlchemySource

    params = {key: value for key, value in params.items() if value}
    if tables := _split(values.get("tables", "")):
        params["tables"] = tables
    return SQLAlchemySource(url=url.render_as_string(hide_password=False), **params)


def _location(scheme: str, values: Mapping[str, str], default_port: str, *path: str) -> str:
    user = f"{values['user']}@" if values.get("user") else ""
    port = f":{values['port']}" if values.get("port") and values.get("port") != default_port else ""
    return f"{scheme}://{user}{values.get('host', '')}{port}/" + "/".join(values.get(name, "") for name in path if values.get(name))


def _tls_context(verify: bool) -> t.Any:
    import ssl

    context = ssl.create_default_context()
    if not verify:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    return context


def _mysql(values: dict[str, str]) -> Source:
    from sqlalchemy.engine import URL

    host, port = _server(values, 3306, "database")
    url = URL.create(
        "mysql+pymysql", username=values["user"], password=values.get("password") or None, host=host, port=port,
        database=values["database"], query={"charset": "utf8mb4"},
    )
    mode = values.get("sslmode") or "require"
    connect_args = (
        {"ssl_disabled": True} if mode == "disable" else {"ssl": _tls_context(verify=mode == "verify-full")}
    )
    # A MySQL database is what SQLAlchemy calls a schema, so only its tables are listed, not mysql's or sys's.
    return _sqlalchemy_source(url, values, schema=values["database"], connect_args=connect_args)


MYSQL = register_connector(Connector(
    name="mysql", label="MySQL or MariaDB",
    fields=(
        Field("host", "Host", required=True, placeholder="e.g. db.example.com"),
        Field("port", "Port", placeholder="3306"),
        Field("database", "Database", required=True, placeholder="e.g. analytics"),
        Field("user", "User", required=True, placeholder="e.g. lumen_reader"),
        Field("password", "Password", secret=True),
        Field("sslmode", "SSL", options={"Require": "require", "Verify the certificate": "verify-full", "Off": "disable"}),
        Field("tables", "Tables", placeholder="All tables of the database; or e.g. orders, customers"),
    ),
    build=_mysql, describe=lambda values: _location("mysql", values, "3306", "database"),
    requires=("sqlalchemy", "pymysql"), extra="mysql",
    location_fields=("host", "port", "database", "sslmode"), hosts=("host",),
    group="Databases", icon="mysql.svg",
    hint="The password is stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to read it from the "
         "server's environment.",
))


def _sqlserver(values: dict[str, str]) -> Source:
    from sqlalchemy.engine import URL

    host, port = _server(values, 1433, "database")
    url = URL.create(
        "mssql+pymssql", username=values["user"], password=values["password"], host=host, port=port,
        database=values["database"],
    )
    connect_args = {"encryption": values.get("encryption") or "require"}
    return _sqlalchemy_source(url, values, schema=values.get("schema"), connect_args=connect_args)


SQLSERVER = register_connector(Connector(
    name="sqlserver", label="SQL Server",
    fields=(
        Field("host", "Host", required=True, placeholder="e.g. sql.example.com"),
        Field("port", "Port", placeholder="1433"),
        Field("database", "Database", required=True, placeholder="e.g. Analytics"),
        Field("user", "User", required=True, placeholder="e.g. lumen_reader"),
        Field("password", "Password", secret=True, required=True),
        Field("schema", "Schema", placeholder="All schemas; or e.g. dbo"),
        Field("encryption", "Encryption", options={
            "Require": "require", "When the server offers it": "request", "Off": "off",
        }),
        Field("tables", "Tables", placeholder="All tables of the database; or e.g. dbo.orders, dbo.customers"),
    ),
    build=_sqlserver, describe=lambda values: _location("mssql", values, "1433", "database"),
    requires=("sqlalchemy", "pymssql"), extra="sqlserver",
    location_fields=("host", "port", "database", "encryption"), hosts=("host",),
    group="Databases",
    hint="Signs in with a SQL Server login. The connection is encrypted, but pymssql does not verify the "
         "server's certificate. The password is stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to "
         "read it from the server's environment.",
))


def _redshift(values: dict[str, str]) -> Source:
    from sqlalchemy.engine import URL

    host, port = _server(values, 5439, "database")
    url = URL.create(
        "redshift+redshift_connector", username=values["user"], password=values["password"], host=host, port=port,
        database=values["database"],
    )
    mode = values.get("sslmode") or "verify-full"
    connect_args: dict[str, t.Any] = {"ssl": False} if mode == "disable" else {"sslmode": mode}
    return _sqlalchemy_source(url, values, schema=values.get("schema"), connect_args=connect_args)


REDSHIFT = register_connector(Connector(
    name="redshift", label="Amazon Redshift",
    fields=(
        Field("host", "Host", required=True, placeholder="e.g. cluster.abc123.eu-central-1.redshift.amazonaws.com"),
        Field("port", "Port", placeholder="5439"),
        Field("database", "Database", required=True, placeholder="e.g. dev"),
        Field("user", "User", required=True, placeholder="e.g. lumen_reader"),
        Field("password", "Password", secret=True, required=True),
        Field("schema", "Schema", placeholder="All schemas; or e.g. public"),
        Field("sslmode", "SSL", options={
            "Verify the certificate": "verify-full", "Verify the certificate, not the host": "verify-ca", "Off": "disable",
        }),
        Field("tables", "Tables", placeholder="All tables of the schema; or e.g. orders, customers"),
    ),
    build=_redshift, describe=lambda values: _location("redshift", values, "5439", "database"),
    requires=("sqlalchemy", "sqlalchemy_redshift", "redshift_connector"), extra="redshift",
    location_fields=("host", "port", "database", "sslmode"), hosts=("host",),
    group="Warehouses",
    hint="Signs in with a database user and password, of a provisioned cluster or a Serverless workgroup. The "
         "password is stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to read it from the server's "
         "environment.",
))


def _clickhouse(values: dict[str, str]) -> Source:
    from sqlalchemy.engine import URL

    mode = values.get("secure") or "verify"
    host, port = _server(values, 8123 if mode == "off" else 8443, "database")
    database = values.get("database") or "default"
    url = URL.create(
        "clickhousedb", username=values.get("user") or "default", password=values.get("password") or None,
        host=host, port=port, database=database,
    )
    connect_args = {"secure": mode != "off", "verify": mode == "verify"}
    # A ClickHouse database is what SQLAlchemy calls a schema, so its system database is not listed.
    return _sqlalchemy_source(url, values, schema=database, connect_args=connect_args)


CLICKHOUSE = register_connector(Connector(
    name="clickhouse", label="ClickHouse",
    fields=(
        Field("host", "Host", required=True, placeholder="e.g. abc123.eu-central-1.aws.clickhouse.cloud"),
        Field("port", "Port", placeholder="8443, or 8123 without HTTPS"),
        Field("database", "Database", placeholder="default"),
        Field("user", "User", placeholder="default"),
        Field("password", "Password", secret=True),
        Field("secure", "HTTPS", options={
            "Verify the certificate": "verify", "Without verifying the certificate": "unverified", "Off": "off",
        }),
        Field("tables", "Tables", placeholder="All tables of the database; or e.g. orders, customers"),
    ),
    build=_clickhouse,
    describe=lambda values: _location(
        "clickhouse", {"user": "default", "database": "default", **values}, "8443", "database"
    ),
    requires=("sqlalchemy", "clickhouse_connect"), extra="clickhouse",
    location_fields=("host", "port", "database", "secure"), hosts=("host",),
    group="Warehouses", icon="clickhouse.svg",
    hint="Connects over ClickHouse's HTTP interface. The password is stored encrypted, or write it as "
         "${FLOWDASH_CONNECTOR_...} to read it from the server's environment.",
))


# The ODBC drivers that sign in with an Entra ID service principal, newest first.
_ODBC_DRIVERS = ("ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server")


def _odbc_driver() -> str | None:
    """The newest Microsoft ODBC driver for SQL Server pyodbc has here, if any."""
    if not _importable("pyodbc"):
        return None
    try:
        import pyodbc

        installed = set(pyodbc.drivers())
    except Exception:  # pyodbc loads the system's unixODBC, which may be missing or broken
        return None
    return next((driver for driver in _ODBC_DRIVERS if driver in installed), None)


def _azure_sql(values: dict[str, str]) -> Source:
    from sqlalchemy.engine import URL

    from ..sources.sqlalchemy import SQLAlchemySource

    host = _host(values["server"], "server", "myserver.database.windows.net")
    port = _port(values, 1433)
    # pymssql and the ODBC connection string take the database as written; these would start options there.
    if any(char in values["database"] for char in "/?#&;={}"):
        raise ConnectorError("The database is a name, without a path or options.")
    database = values["database"].strip()
    driver = _odbc_driver()
    if values.get("auth") == "service_principal":
        if driver is None:
            raise ConnectorError(
                "Signing in with an Entra ID service principal needs pyodbc and Microsoft's ODBC Driver 18 for "
                "SQL Server, which this server does not have. Sign in with a SQL login instead."
            )
        url = URL.create(
            "mssql+pyodbc", username=values["client_id"].strip(), password=values["client_secret"], host=host,
            port=port, database=database,
            query={"driver": driver, "Encrypt": "yes", "Authentication": "ActiveDirectoryServicePrincipal"},
        )
    elif driver is None:
        if not _importable("pymssql"):
            raise ConnectorError(
                "Signing in with a SQL login needs pymssql, or pyodbc with Microsoft's ODBC Driver 18 for SQL "
                "Server, and this server has neither."
            )
        # FreeTDS encrypts the connection but checks no server certificate without a CA file, so this
        # path is used only where the ODBC driver, which verifies it, is missing.
        url = URL.create(
            "mssql+pymssql", username=values["user"].strip(), password=values["password"], host=host, port=port,
            database=database, query={"encryption": "require"},
        )
    else:
        url = URL.create(
            "mssql+pyodbc", username=values["user"].strip(), password=values["password"], host=host, port=port,
            database=database, query={"driver": driver, "Encrypt": "yes"},
        )
    params: dict[str, t.Any] = {"url": url.render_as_string(hide_password=False)}
    if values.get("schema"):
        params["schema"] = values["schema"].strip()
    if tables := _split(values.get("tables", "")):
        params["tables"] = tables
    return SQLAlchemySource(**params)


def _azure_sql_location(values: dict[str, str]) -> str:
    port = f":{values['port']}" if values.get("port") and values.get("port") != "1433" else ""
    user = values.get("client_id") if values.get("auth") == "service_principal" else values.get("user")
    server = values.get("server", "").removeprefix("https://").strip("/")
    return f"mssql://{user or ''}@{server}{port}/{values.get('database', '')}"


def _azure_sql_connector(name: str, label: str, server: str, group: str) -> Connector:
    return Connector(
        name=name, label=label,
        fields=(
            Field("server", "Server", required=True, placeholder=f"e.g. {server}"),
            Field("port", "Port", placeholder="1433"),
            Field("database", "Database", required=True, placeholder="e.g. analytics"),
            Field("auth", "Sign in with", options={
                "SQL login": "sql", "Entra ID service principal": "service_principal",
            }),
            Field("user", "User", required=True, when=("auth", "sql"), placeholder="e.g. lumen_reader"),
            Field("password", "Password", secret=True, required=True, when=("auth", "sql")),
            Field("client_id", "Client ID", required=True, when=("auth", "service_principal"),
                  placeholder="The app registration's application ID"),
            Field("client_secret", "Client secret", secret=True, required=True, when=("auth", "service_principal")),
            Field("schema", "Schema", placeholder="dbo"),
            Field("tables", "Tables", placeholder="All tables of the schema; or e.g. orders, customers"),
        ),
        build=_azure_sql, describe=_azure_sql_location, requires=("sqlalchemy", "pymssql|pyodbc"),
        extra="azure-sql", location_fields=("server", "port", "database"), hosts=("server",),
        group=group,
        hint="The password or client secret is stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to read it "
             "from the server's environment. Both logins use Microsoft's ODBC Driver 18 for SQL Server, which verifies "
             "the server's certificate, and a service principal needs it. A SQL login falls back to pymssql "
             "without it, which encrypts the connection but does not verify the certificate.",
    )


AZURE_SQL = register_connector(_azure_sql_connector(
    "azure_sql", "Azure SQL Database", "myserver.database.windows.net", "Databases",
))

SYNAPSE = register_connector(_azure_sql_connector(
    "synapse", "Azure Synapse SQL", "myworkspace.sql.azuresynapse.net", "Warehouses",
))


# A storage account's name, which Azure makes its host, e.g. mystorage.blob.core.windows.net.
_AZURE_ACCOUNT = re.compile(r"[a-z0-9]{3,24}")
# A path in a container of that account; a path naming another account's or cloud's host is refused.
_AZURE_PATH = re.compile(r"(az|azure|abfss)://[a-z0-9](?:[a-z0-9]|-(?=[a-z0-9])){2,62}/\S+")
_AZURE_KEY = re.compile(r"[A-Za-z0-9+/]+={0,2}")
_AZURE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]*")


def _azure_storage(values: dict[str, str]) -> Source:
    from ..sources.duckdb import DuckDBSource

    account = values["account"].strip()
    if not _AZURE_ACCOUNT.fullmatch(account):
        raise ConnectorError("The storage account is its name, 3 to 24 lower-case letters and digits.")
    paths = _split(values.get("paths", ""))
    if not paths:
        raise ConnectorError("Give at least one az:// or abfss:// path.")
    tables = _file_tables(
        paths, _AZURE_PATH.fullmatch, "an az://container/path or abfss://container/path of the storage account",
        delta=True,
    )
    auth = values.get("auth") or "key"
    if auth == "key":
        key = values["account_key"].strip()
        # The key is written into a connection string, so anything but base64 could add another endpoint to it.
        if not _AZURE_KEY.fullmatch(key):
            raise ConnectorError("The account key is not a storage account key; copy key1 or key2 from Access keys.")
        connection = f"DefaultEndpointsProtocol=https;AccountName={account};AccountKey={key};EndpointSuffix=core.windows.net"
        secret = ["TYPE azure", f"CONNECTION_STRING {_sql_text(connection)}"]
    elif auth == "service_principal":
        for name, label in (("tenant_id", "tenant ID"), ("client_id", "client ID")):
            if not _AZURE_ID.fullmatch(values[name].strip()):
                raise ConnectorError(f"The {label} is an ID, e.g. 00000000-0000-0000-0000-000000000000.")
        secret = [
            "TYPE azure", "PROVIDER service_principal", f"TENANT_ID {_sql_text(values['tenant_id'].strip())}",
            f"CLIENT_ID {_sql_text(values['client_id'].strip())}",
            f"CLIENT_SECRET {_sql_text(values['client_secret'])}", f"ACCOUNT_NAME {_sql_text(account)}",
        ]
    else:
        secret = ["TYPE azure", "PROVIDER config", f"ACCOUNT_NAME {_sql_text(account)}"]
    initializers = ["INSTALL azure;", "LOAD azure;"]
    if any("delta_scan(" in table for table in tables.values()):
        initializers += ["INSTALL delta;", "LOAD delta;"]
    initializers.append(f"CREATE OR REPLACE SECRET ({', '.join(secret)});")
    return DuckDBSource(uri=":memory:", initializers=initializers, tables=tables)


AZURE_STORAGE = register_connector(Connector(
    name="azure_storage", label="Azure Blob Storage or ADLS Gen2",
    fields=(
        Field("account", "Storage account", required=True, placeholder="e.g. mystorage"),
        Field("paths", "Files", required=True, multiline=True,
              placeholder="az://container/sales/orders.parquet, one per line; a * matches many files, a folder is "
                          "a Delta table"),
        Field("auth", "Sign in with", options={
            "Account key": "key", "Service principal": "service_principal", "Public container": "none",
        }),
        Field("account_key", "Account key", secret=True, required=True, when=("auth", "key")),
        Field("tenant_id", "Tenant ID", required=True, when=("auth", "service_principal")),
        Field("client_id", "Client ID", required=True, when=("auth", "service_principal")),
        Field("client_secret", "Client secret", secret=True, required=True, when=("auth", "service_principal")),
    ),
    build=_azure_storage, describe=lambda values: _paths_location(values, "az://") + (
        f" in {values['account']}" if values.get("account") else ""
    ),
    requires=("duckdb",), location_fields=("account", "tenant_id"), group="Lakes and object storage",
    hint="Each Parquet or CSV file, or Delta table folder, is a table, read by DuckDB. The key or client secret is "
         "stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to read it from the server's environment.",
))


def _gcs(values: dict[str, str]) -> Source:
    from ..sources.duckdb import DuckDBSource

    paths = _split(values.get("paths", ""))
    if not paths:
        raise ConnectorError("Give at least one gs:// path.")
    tables = _file_tables(paths, lambda path: path.startswith(("gs://", "gcs://")), "a gs:// path")
    initializers = ["INSTALL httpfs;", "LOAD httpfs;"]
    if values.get("key_id") and values.get("secret"):
        secret = f"TYPE gcs, KEY_ID {_sql_text(values['key_id'].strip())}, SECRET {_sql_text(values['secret'])}"
        initializers.append(f"CREATE OR REPLACE SECRET ({secret});")
    return DuckDBSource(uri=":memory:", initializers=initializers, tables=tables)


GCS = register_connector(Connector(
    name="gcs", label="Google Cloud Storage (Parquet or CSV)",
    fields=(
        Field("paths", "Files", required=True, multiline=True,
              placeholder="gs://bucket/sales/orders.parquet, one per line; a * matches many files"),
        Field("key_id", "HMAC access key", placeholder="Empty for a public bucket"),
        Field("secret", "HMAC secret", secret=True),
    ),
    build=_gcs, describe=lambda values: _paths_location(values, "gs://"), requires=("duckdb",),
    together=(("key_id", "secret"),), group="Lakes and object storage", icon="googlecloudstorage.svg",
    hint="Each file is a table, read by DuckDB with an HMAC key of a service account (Cloud Storage, Settings, "
         "Interoperability). The secret is stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to read it from "
         "the server's environment.",
))


def _trino(values: dict[str, str]) -> Source:
    from sqlalchemy.engine import URL

    scheme = values.get("http_scheme") or "https"
    host, port = _server(values, 443 if scheme == "https" else 8080, "catalog", "schema")
    # The Trino dialect decodes the catalog and schema once more, so these would change the names.
    if any(char in values.get(name, "") for name in ("catalog", "schema") for char in "%+"):
        raise ConnectorError("The catalog and schema are names, without % or +.")
    auth = values.get("auth") or "password"
    if auth != "none" and scheme != "https":
        raise ConnectorError("Trino only accepts a password or token over HTTPS.")
    path = "/".join(values[name] for name in ("catalog", "schema") if values.get(name))
    url = URL.create(
        "trino", username=values["user"], password=values.get("password") if auth == "password" else None,
        host=host, port=port, database=path,
    )
    connect_args: dict[str, t.Any] = {"http_scheme": scheme}
    if auth == "jwt":
        from trino.auth import JWTAuthentication

        connect_args["auth"] = JWTAuthentication(values["token"])
    return _sqlalchemy_source(url, values, schema=values.get("schema"), connect_args=connect_args)


TRINO = register_connector(Connector(
    name="trino", label="Trino or Starburst",
    fields=(
        Field("host", "Host", required=True, placeholder="e.g. trino.example.com or acme.trino.galaxy.starburst.io"),
        Field("port", "Port", placeholder="443, or 8080 without HTTPS"),
        Field("catalog", "Catalog", required=True, placeholder="e.g. hive"),
        Field("schema", "Schema", placeholder="All schemas of the catalog; or e.g. sales"),
        Field("user", "User", required=True, placeholder="e.g. lumen or lumen@example.com/accountadmin"),
        Field("auth", "Sign in with", options={"Password": "password", "JWT token": "jwt", "User name only": "none"}),
        Field("password", "Password", secret=True, required=True, when=("auth", "password")),
        Field("token", "JWT token", secret=True, required=True, multiline=True, when=("auth", "jwt")),
        Field("http_scheme", "Connection", options={"HTTPS": "https", "HTTP, without signing in": "http"}),
        Field("tables", "Tables", placeholder="All tables of the schema; or e.g. orders, customers"),
    ),
    build=_trino, describe=lambda values: _location("trino", values, "443", "catalog", "schema"),
    requires=("sqlalchemy", "trino"), extra="trino",
    location_fields=("host", "port", "catalog", "http_scheme"), hosts=("host",),
    group="Warehouses", icon="trino.svg",
    hint="A password or token is stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to read it from the "
         "server's environment. Browser sign-in (OAuth 2.0) is not offered, as the server has no browser to "
         "sign in with.",
))


# ---------------------------------------------------------------------------
# MotherDuck

# A database name as MotherDuck takes one; anything else could add options to the md: connection string.
_MOTHERDUCK_DATABASE = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*$")


def _motherduck(values: dict[str, str]) -> Source:
    from ..sources.duckdb import DuckDBSource

    database = values["database"].strip()
    if not _MOTHERDUCK_DATABASE.match(database):
        raise ConnectorError("The database is a MotherDuck database name: letters, digits, _ and -.")
    config = {
        "motherduck_token": values["token"].strip(),
        # Only this database is attached, and the server's own files and extensions stay out of reach.
        "motherduck_attach_mode": "single",
        "motherduck_saas_mode": "true",
    }
    tables = _split(values.get("tables", ""))
    return DuckDBSource(uri=f"md:{database}", read_only=False, config=config, tables=tables or None)


MOTHERDUCK = register_connector(Connector(
    name="motherduck", label="MotherDuck",
    fields=(
        Field("database", "Database", required=True, placeholder="e.g. my_db"),
        Field("token", "Access token", secret=True, required=True),
        Field("tables", "Tables", placeholder="All tables of the database; or e.g. orders, customers"),
    ),
    build=_motherduck, describe=lambda values: f"md:{values.get('database', '')}", requires=("duckdb",),
    location_fields=("database",), group="Warehouses",
    hint="Use a read scaling token, which can only read. The token is stored encrypted, or write it as "
         "${FLOWDASH_CONNECTOR_...} to read it from the server's environment.",
))


def _dbt(values: dict[str, str]) -> Configured:
    from .dbt_metrics import check_connection

    return check_connection(values)


def _dbt_configure(project: Project, values: dict[str, str], signed_in: bool) -> None:
    from .dbt_metrics import write_connection

    write_connection(project, values, signed_in=signed_in)


def _dbt_location(values: dict[str, str]) -> str:
    from .dbt_metrics import DEFAULT_HOST

    host = (values.get("host") or "").strip() or DEFAULT_HOST
    return f"dbt://{host}/{values.get('environment_id', '')}"


DBT = register_connector(Connector(
    name="dbt", label="dbt Semantic Layer",
    fields=(
        Field("environment_id", "Environment ID", required=True, placeholder="e.g. 12345"),
        Field("auth_token", "Service token", secret=True, required=True,
              placeholder="A service token with Semantic Layer Only and Metadata Only permissions"),
        Field("host", "Host", placeholder="semantic-layer.cloud.getdbt.com"),
        Field("source", "Runs on the source", required=True, sources=True),
        Field("metrics", "Metrics", placeholder="All metrics; or e.g. revenue, order_count"),
    ),
    build=_dbt, describe=_dbt_location, configure=_dbt_configure, requires=("dbtsl",), extra="dbt",
    group="Semantic layers", icon="dbt.svg",
    hint="Inherits the metrics of a dbt Cloud Semantic Layer, run as the SQL dbt compiles on the source picked. "
         "The token is stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to read it from the server's "
         "environment. Connect the SQL source it runs on first.",
))


__all__ = [
    "AZURE_SQL", "AZURE_STORAGE", "BIGQUERY", "CLICKHOUSE", "DATABRICKS", "DBT", "DEFAULT_SECRET_ENV_VARS", "GCS",
    "LOCATION", "MOTHERDUCK", "MYSQL", "POSTGRES", "REDSHIFT", "S3", "SECRET_ENV_VARS_ENV", "SNOWFLAKE", "SQLSERVER",
    "SYNAPSE", "TRINO", "Configured", "Connector",
    "ConnectorError", "Field", "allowed_env_vars", "check_references", "connectors", "expand_references",
    "expanded_values", "get_connector", "masked", "register_connector", "resolved_values", "reuse_secrets",
    "stored_values", "value_of",
]
