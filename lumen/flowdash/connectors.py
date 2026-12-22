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
    build=_location_only, describe=lambda values: values.get("location", ""),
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
    extra="snowflake",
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
    location_fields=("project_id",),
    hint="The key is stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to read it from the server's "
         "environment.",
))


def _postgres(values: dict[str, str]) -> Source:
    from sqlalchemy.engine import URL

    from ..sources.sqlalchemy import SQLAlchemySource

    try:
        port = int(values.get("port") or 5432)
    except ValueError:
        raise ConnectorError("The port is not a number.") from None
    # SQLAlchemy renders the host and database unquoted, so these characters would start URL options.
    if any(char in values["host"] for char in "/?#@\\%&"):
        raise ConnectorError("The host is a host name or address, without a path or options.")
    if any(char in values["database"] for char in "/?#&"):
        raise ConnectorError("The database is a name, without a path or options.")
    driver = "postgresql+psycopg2" if _importable("psycopg2") else "postgresql+psycopg"
    query = {"sslmode": values["sslmode"]} if values.get("sslmode") else {}
    url = URL.create(
        driver, username=values["user"], password=values.get("password") or None, host=values["host"], port=port,
        database=values["database"], query=query,
    )
    params: dict[str, t.Any] = {"url": url.render_as_string(hide_password=False)}
    if values.get("schema"):
        params["schema"] = values["schema"]
    if tables := _split(values.get("tables", "")):
        params["tables"] = tables
    return SQLAlchemySource(**params)


def _postgres_location(values: dict[str, str]) -> str:
    port = f":{values['port']}" if values.get("port") and values.get("port") != "5432" else ""
    return f"postgresql://{values.get('user', '')}@{values.get('host', '')}{port}/{values.get('database', '')}"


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
    location_fields=("host", "port", "database", "sslmode"), hosts=("host",),
    hint="The password is stored encrypted, or write it as ${FLOWDASH_CONNECTOR_...} to read it from the "
         "server's environment.",
))


def _sql_text(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _s3_tables(paths: list[str]) -> dict[str, str]:
    tables: dict[str, str] = {}
    for path in paths:
        if not path.startswith("s3://"):
            raise ConnectorError(f"{path} is not an s3:// path.")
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
        else:
            raise ConnectorError(f"{path} is not a Parquet or CSV file; give a path ending in .parquet or .csv.")
        tables[name] = f"SELECT * FROM {reader}({_sql_text(path)})"
    return tables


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


def _s3_location(values: dict[str, str]) -> str:
    paths = _split(values.get("paths", ""))
    return paths[0] + (f" and {len(paths) - 1} more" if len(paths) > 1 else "") if paths else "s3://"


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
    hint="Each file is a table, read by DuckDB. The secret key is stored encrypted, or write it as "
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
    "BIGQUERY", "DBT", "DEFAULT_SECRET_ENV_VARS", "LOCATION", "POSTGRES", "S3", "SECRET_ENV_VARS_ENV", "SNOWFLAKE",
    "Configured", "Connector",
    "ConnectorError", "Field", "allowed_env_vars", "check_references", "connectors", "expand_references",
    "expanded_values", "get_connector", "masked", "register_connector", "resolved_values", "reuse_secrets",
    "stored_values", "value_of",
]
