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
import socket

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit

ALLOWED_HOSTS_ENV = "FLOWDASH_CONNECTOR_ALLOWED_HOSTS"

ALLOWED_PATHS_ENV = "FLOWDASH_CONNECTOR_PATHS"

# Locations whose host is public storage, read over HTTPS from their cloud.
_CLOUD_SCHEMES = ("s3", "gs", "gcs")

_HOST_SCHEMES = ("http", "https", "postgresql", "mysql", "mssql", "oracle")

_FILE_SCHEMES = ("duckdb", "sqlite")

Resolver = Callable[[str], Sequence[str]]


class OutboundError(ValueError):
    """Why a connection may not reach where it points, to show the admin."""


def _environ(environ: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if environ is None else environ


def allowed_hosts(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The host names, patterns and networks the operator allows besides public hosts."""
    value = _environ(environ).get(ALLOWED_HOSTS_ENV, "")
    return tuple(item.strip().lower() for item in value.split(",") if item.strip())


def allowed_paths(environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """The folders on the server whose files the operator allows connecting."""
    value = _environ(environ).get(ALLOWED_PATHS_ENV, "")
    return tuple(Path(item.strip()).expanduser().resolve() for item in value.split(os.pathsep) if item.strip())


def _resolve(host: str) -> list[str]:
    return list(dict.fromkeys(info[4][0] for info in socket.getaddrinfo(host, None)))


def _address(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        address = ipaddress.ip_address(text.split("%", 1)[0])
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
        found = [_address(a) for a in addresses]
        if found and all(a is not None and a in network for a in found):
            return True
    return False


def check_host(host: str, environ: Mapping[str, str] | None = None, resolve: Resolver | None = None) -> None:
    """Raise ``OutboundError`` unless ``host`` is public or the operator allows it."""
    host = (host or "").strip().strip("[]").lower().rstrip(".")
    if not host:
        raise OutboundError("The connection names no host.")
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
        address = _address(text)
        if address is None or not address.is_global or address.is_multicast:
            raise OutboundError(
                f"{host} is an address on this server or its private network, which connections may not reach. "
                f"The server's operator allows hosts in {ALLOWED_HOSTS_ENV}."
            )


def check_path(path: str | os.PathLike, environ: Mapping[str, str] | None = None) -> None:
    """Raise ``OutboundError`` unless ``path`` is inside a folder the operator allows."""
    resolved = Path(path).expanduser().resolve()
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
        host = urlsplit(url).hostname
    except ValueError:
        raise OutboundError("That is not a URL.") from None
    check_host(host or "", environ, resolve)


def check_location(location: str, environ: Mapping[str, str] | None = None, resolve: Resolver | None = None) -> None:
    """
    Raise ``OutboundError`` unless the path, URL or connection string
    ``location`` reaches only public hosts and allowed folders.
    """
    location = location.strip()
    if "://" not in location:
        check_path(location, environ)
        return
    scheme, rest = location.split("://", 1)
    scheme = scheme.lower()
    if scheme in _CLOUD_SCHEMES:
        return
    if scheme in _FILE_SCHEMES:
        path = rest[1:] if rest.startswith("/") else rest
        if path and path != ":memory:":
            check_path(path.split("?", 1)[0], environ)
        return
    if scheme.split("+", 1)[0] in _HOST_SCHEMES:
        check_url(location, environ, resolve)
        return
    raise OutboundError(f"{scheme}:// locations can't be connected here.")


__all__ = [
    "ALLOWED_HOSTS_ENV", "ALLOWED_PATHS_ENV", "OutboundError", "allowed_hosts", "allowed_paths", "check_host",
    "check_location", "check_path", "check_url",
]
