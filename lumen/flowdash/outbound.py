"""
Where a connection an admin adds may reach on a server people sign in
to: a public host, or a host or folder the server's operator allows.

Signed in, an app admin is not the server's operator: without these
checks they could connect a database file of the app itself, another
file on the server, a service on its loopback or private network or a
cloud metadata address. A host that resolves to an address that is not
global (loopback, link-local, private, reserved) is refused unless the
operator lists it in ``FLOWDASH_CONNECTOR_ALLOWED_HOSTS`` (comma-separated
host names, glob patterns or networks, e.g. ``db.internal, *.corp,
10.0.0.0/8``), and a file or folder on the server is refused unless it is
inside a folder listed in ``FLOWDASH_CONNECTOR_PATHS`` (separated by the
platform's path separator). Without sign-in the person who runs the
server administers it, so nothing is refused.

The address is checked when the connection is read; a driver resolves
the host again when it connects, so a name whose DNS answer changes in
between is not caught here. Listing internal hosts by name or network,
rather than allowing private addresses at large, keeps that window small.
"""
from __future__ import annotations

import fnmatch
import ipaddress
import os
import re
import socket
import typing as t

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit

ALLOWED_HOSTS_ENV = "FLOWDASH_CONNECTOR_ALLOWED_HOSTS"

ALLOWED_PATHS_ENV = "FLOWDASH_CONNECTOR_PATHS"

# Locations whose host is public storage, read over HTTPS from their cloud.
_CLOUD_SCHEMES = ("s3", "gs", "gcs")

_WEB_SCHEMES = ("http", "https")

_DATABASE_SCHEMES = ("postgresql", "mysql", "mssql", "oracle")

# Characters no location needs, which parsers disagree on (``urlsplit`` drops a newline, SQLAlchemy keeps it).
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")

# A host name of DNS labels, with no room for a port, path, user or another URL part.
_HOSTNAME = re.compile(r"[\w-]+(\.[\w-]+)*")

# A bucket name as S3 and Google Cloud Storage give them; read as a host by an HTTPS address.
_BUCKET = re.compile(r"[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]")

# Query parameters of a database URL naming another host to connect to.
_HOST_QUERY = ("host", "hostaddr")

# Query parameters of a database URL reading a file or socket on the server, or a whole other connection.
_LOCAL_QUERY = frozenset({
    "unix_socket", "passfile", "pgpassfile", "service", "servicefile", "sslcert", "sslkey", "sslrootcert",
    "sslcrl", "sslcrldir", "local_infile", "read_default_file", "read_default_group", "odbc_connect",
})

Resolver = Callable[[str], Sequence[str]]


class OutboundError(ValueError):
    """Why a connection may not reach where it points, to show the admin."""


def _environ(environ: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def allowed_hosts(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The host names, patterns and networks the operator allows besides public hosts."""
    value = _environ(environ).get(ALLOWED_HOSTS_ENV, "")
    return tuple(item.strip().lower().rstrip(".") for item in value.split(",") if item.strip())


def allowed_paths(environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """The folders on the server whose files the operator allows connecting."""
    value = _environ(environ).get(ALLOWED_PATHS_ENV, "")
    return tuple(Path(item.strip()).expanduser().resolve() for item in value.split(os.pathsep) if item.strip())


def _resolve(host: str) -> list[str]:
    return list(dict.fromkeys(info[4][0] for info in socket.getaddrinfo(host, None)))


def _address(text: str, *, scoped: bool = False) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    # Only an address a resolver returned may carry an IPv6 zone (``fe80::1%eth0``); in a host
    # someone typed, a ``%`` could hide the rest of a URL behind an address that looks bare.
    if "%" in text:
        if not scoped or ":" not in text:
            return None
        text = text.split("%", 1)[0]
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _listed(host: str, addresses: Sequence[str], patterns: Sequence[str]) -> bool:
    for pattern in patterns:
        try:
            network = ipaddress.ip_network(pattern, strict=False)
        except ValueError:
            if fnmatch.fnmatchcase(host, pattern):
                return True
            continue
        found = [_address(a, scoped=True) for a in addresses]
        if found and all(a is not None and a in network for a in found):
            return True
    return False


def host_name(host: str) -> str:
    """
    ``host`` as a bare, lower-case host name or address; raises
    ``OutboundError`` if it is none or carries another part of a URL.
    """
    name = (host or "").strip().lower()
    if name.startswith("[") and name.endswith("]"):
        if not isinstance(_address(name[1:-1]), ipaddress.IPv6Address):
            raise OutboundError(f"{host!r} is not a host name.")
        return name[1:-1]
    name = name.rstrip(".")
    if not name:
        raise OutboundError("The connection names no host.")
    if _address(name) is None and not _HOSTNAME.fullmatch(name):
        raise OutboundError(f"{host!r} is not a host name.")
    return name


def endpoint_host(value: str) -> str:
    """
    The host of ``value``, a host name, ``host:port`` or an http(s) URL with
    nothing past its host and port; raises ``OutboundError`` otherwise.
    """
    text = value.strip()
    if "://" in text:
        scheme, text = text.split("://", 1)
        if scheme.lower() not in ("http", "https"):
            raise OutboundError(f"{value!r} is not a host or an http(s) URL.")
        text = text.rstrip("/")
    if not text or any(char in text for char in "/?#@\\%"):
        raise OutboundError(f"{value!r} is not a host or an http(s) URL.")
    if text.startswith("["):
        host, _, port = text.partition("]")
        host += "]"
        if port and not port.startswith(":"):
            raise OutboundError(f"{value!r} is not a host or an http(s) URL.")
        port = port[1:]
    elif text.count(":") == 1:
        host, port = text.split(":")
    else:
        host, port = text, ""
    if port and not re.fullmatch(r"[0-9]{1,5}", port):
        raise OutboundError(f"{value!r} is not a host and port number.")
    return host_name(host)


def operator_allows(host: str, environ: Mapping[str, str] | None = None, resolve: Resolver | None = None) -> bool:
    """
    Whether the operator lists ``host`` in ``FLOWDASH_CONNECTOR_ALLOWED_HOSTS``,
    by name, pattern or a network its addresses are all in. Raises
    ``OutboundError`` if it is not a host name.
    """
    host = host_name(host)
    patterns = allowed_hosts(environ)
    if _listed(host, [host] if _address(host) else [], patterns):
        return True
    networks = any(_network(pattern) for pattern in patterns)
    if not networks or _address(host) is not None:
        return False
    try:
        addresses = list((resolve or _resolve)(host))
    except (OSError, UnicodeError):
        return False
    return _listed(host, addresses, patterns)


def _network(pattern: str) -> bool:
    try:
        ipaddress.ip_network(pattern, strict=False)
    except ValueError:
        return False
    return True


def check_host(host: str, environ: Mapping[str, str] | None = None, resolve: Resolver | None = None) -> None:
    """Raise ``OutboundError`` unless ``host`` is public or the operator allows it."""
    host = host_name(host)
    patterns = allowed_hosts(environ)
    if _listed(host, [host] if _address(host) else [], patterns):
        return
    if (literal := _address(host)) is not None:
        addresses = [str(literal)]
    else:
        try:
            addresses = list((resolve or _resolve)(host))
        except (OSError, UnicodeError):
            raise OutboundError(f"The host {host} can't be resolved here.") from None
    if not addresses:
        raise OutboundError(f"The host {host} can't be resolved here.")
    if _listed(host, addresses, patterns):
        return
    for text in addresses:
        address = _address(text, scoped=True)
        if address is None or not address.is_global or address.is_multicast:
            raise OutboundError(
                f"{host} is an address on this server or its private network, which connections may not reach. "
                f"The server's operator allows hosts in {ALLOWED_HOSTS_ENV}."
            )


def check_path(path: str | os.PathLike, environ: Mapping[str, str] | None = None) -> None:
    """Raise ``OutboundError`` unless ``path`` is inside a folder the operator allows."""
    try:
        resolved = Path(path).expanduser().resolve()
    except (OSError, ValueError, RuntimeError):
        raise OutboundError("That is not a path a file can be read from.") from None
    roots = allowed_paths(environ)
    if any(resolved.is_relative_to(root) for root in roots):
        return
    if not roots:
        raise OutboundError(
            "Files on this server can't be connected; upload the file, or the server's operator allows a "
            f"folder in {ALLOWED_PATHS_ENV}."
        )
    raise OutboundError(
        f"{Path(path).name or path} is not in a folder the server's operator allows in {ALLOWED_PATHS_ENV}."
    )


def check_url(url: str, environ: Mapping[str, str] | None = None, resolve: Resolver | None = None) -> None:
    """Raise ``OutboundError`` unless the host of ``url`` is public or allowed."""
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
    except ValueError:
        raise OutboundError("That is not a URL.") from None
    # Browsers and urllib3 read a backslash as the end of the host, ``urlsplit`` does not.
    if "\\" in parsed.netloc:
        raise OutboundError("A URL's host may not contain a backslash.")
    check_host(host or "", environ, resolve)


def check_location(location: str, environ: Mapping[str, str] | None = None, resolve: Resolver | None = None) -> None:
    """
    Raise ``OutboundError`` unless the path, URL or connection string
    ``location`` reaches only public hosts and allowed folders.
    """
    location = location.strip()
    if _CONTROL.search(location):
        raise OutboundError("A location may not contain a newline or another control character.")
    if "://" not in location:
        check_path(location, environ)
        return
    scheme, rest = location.split("://", 1)
    scheme = scheme.lower()
    if "\\" in rest.split("/", 1)[0]:
        raise OutboundError("A URL's host may not contain a backslash.")
    if scheme in _CLOUD_SCHEMES:
        if not _BUCKET.fullmatch(rest.split("/", 1)[0]):
            raise OutboundError(f"{scheme}:// locations name a bucket, e.g. {scheme}://bucket/data.parquet.")
        return
    if scheme == "duckdb":
        _check_duckdb(location, environ)
        return
    if scheme == "sqlite":
        _check_sqlite(location, environ)
        return
    if scheme in _WEB_SCHEMES:
        check_url(location, environ, resolve)
        return
    if scheme.split("+", 1)[0] in _DATABASE_SCHEMES:
        _check_database(location, environ, resolve)
        return
    raise OutboundError(f"{scheme}:// locations can't be connected here.")


def _check_duckdb(location: str, environ: Mapping[str, str] | None) -> None:
    # ``resolve_data`` opens what follows duckdb:/// as the file, or an in-memory database when nothing does.
    path = location.removeprefix("duckdb:///")
    if not path or path == location or "://" in path:
        raise OutboundError("A DuckDB location names its file, e.g. duckdb:///data/warehouse.duckdb.")
    check_path(path, environ)


def _sqlalchemy_url(location: str, problem: str) -> t.Any:
    # Parsed as ``SQLAlchemySource`` parses it to connect, so what is checked is what is opened:
    # unlike ``urlsplit``, SQLAlchemy reads no fragment, so options after a ``#`` still reach the driver.
    try:
        from sqlalchemy.engine import make_url
    except ImportError:
        raise OutboundError("Database locations need SQLAlchemy.") from None
    try:
        return make_url(location)
    except Exception:
        raise OutboundError(problem) from None


def _check_sqlite(location: str, environ: Mapping[str, str] | None) -> None:
    url = _sqlalchemy_url(location, "That is not a SQLite location, e.g. sqlite:///data/app.db.")
    if any(key.lower() == "uri" for key in url.query) or (url.database or "").lower().startswith("file:"):
        raise OutboundError("A SQLite location names its file, not a file: URI.")
    if url.database and url.database != ":memory:":
        check_path(url.database, environ)


def _check_database(location: str, environ: Mapping[str, str] | None, resolve: Resolver | None) -> None:
    url = _sqlalchemy_url(location, "That is not a database URL, e.g. postgresql://user@db.example.com/sales.")
    host = url.host or ""
    if any(char.isspace() or char in "@\\" for char in host):
        raise OutboundError(f"{host!r} is not a host name.")
    check_host(host, environ, resolve)
    for key, values in url.query.items():
        key = key.lower()
        for value in values if isinstance(values, tuple) else (values,):
            if key in _LOCAL_QUERY:
                raise OutboundError(f"The {key} option reads from this server, which connections may not.")
            if key in _HOST_QUERY:
                for name in value.split(","):
                    if name.strip().startswith("/"):
                        raise OutboundError("Connections may not reach a socket on this server.")
                    check_host(name, environ, resolve)


__all__ = [
    "ALLOWED_HOSTS_ENV", "ALLOWED_PATHS_ENV", "OutboundError", "allowed_hosts", "allowed_paths", "check_host",
    "check_location", "check_path", "check_url", "endpoint_host", "host_name", "operator_allows",
]
