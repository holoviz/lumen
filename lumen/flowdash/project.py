"""
The project file, ``flowdash.yaml``: one YAML file of named sections that
configure an app, e.g. ``metrics:``, with every value's line and column kept
so a problem is reported where it is written.

panel-flowdash's ``panel_flowdash.project`` reads it, and Lumen registers
its ``metrics:`` section there (see ``lumen.flowdash.metrics``). This module
re-exports that loader.
"""
from __future__ import annotations

import copy
import hashlib
import os
import re
import stat
import threading

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from panel_flowdash.auth import Permission
from panel_flowdash.project import (
    FILE_LOCK, KEY, PROJECT_FILE, Problem, Project, ProjectError,
    ProjectSection, Section, SectionError, parse_project_data,
    register_section,
)

if TYPE_CHECKING:
    from panel_flowdash.project import load_project, parse_project, sections

    from ..documents.connectors.upload import UploadPolicy
    from ..documents.isolation import PodmanLauncher

DOCUMENT_SECTIONS = frozenset({"documents", "general", "permissions", "theme", "users"})
DOCUMENT_SERVICE = "lumen.document_service"
DOCUMENT_SESSION = "lumen.document_session"
_RAW_YAML_CACHE: dict[str, tuple[bytes, dict[str, Any]]] = {}
_RAW_YAML_LOCK = threading.Lock()
_RAW_YAML_LIMIT = 64


def register_sections() -> None:
    # The section modules themselves import the project types above.
    from . import (  # noqa: F401
        analysis, catalog, decisions, metrics, uploads,
    )


def __getattr__(name: str):
    if name in ("load_project", "parse_project", "sections"):
        from panel_flowdash import project

        register_sections()
        value = getattr(project, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True, repr=False)
class DocumentSettings:
    project_id: str
    storage: Path
    launcher: PodmanLauncher
    roots: dict[str, Path]
    schedule: dict[str, tuple[str, int]]
    access: Permission
    collections: dict[str, Permission]
    documents: dict[str, Permission]
    uploads: UploadPolicy | None
    models: frozenset[str]
    retention_days: int = 30


def load_document_project(project: Project) -> None:
    from panel_flowdash.project import sections

    # load_all only warns for unknown sections. Older hosts without the
    # users loader must not silently ignore sign-in restrictions.
    supported = DOCUMENT_SECTIONS.intersection(sections())
    if set(project.data) - supported:
        message = "Hosted documents require a documents-only project with supported sections."
        raise ProjectError([project.problem(("documents",), message)])
    project.load_all()


def load_documents(section: Section) -> DocumentSettings:
    """Validate operator settings without opening storage or starting workers."""
    from ..documents import DocumentError
    from ..documents.connectors.upload import MAX_FILE, UploadPolicy
    from ..documents.isolation import PodmanLauncher
    from ..documents.worker import Limits
    # access imports the project loader to register resource sections.
    from .access import parse_access_spec

    def invalid(path=()):
        raise SectionError("Invalid documents setting.", path)

    def mapping(value, path, keys=None):
        if not isinstance(value, dict):
            invalid(path)
        if keys is not None:
            for key in value:
                if key not in keys:
                    raise SectionError("Unknown documents setting.", (*path, key), key=True)
        return value

    def name(value):
        return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value)

    def directory(value, path):
        if not isinstance(value, str) or not value.startswith("/") or value.startswith("//") or "\0" in value:
            invalid(path)
        folder = Path(value)
        if ".." in folder.parts or folder == Path("/"):
            invalid(path)
        return folder

    def permission(value, path):
        rule = mapping(value, path)
        if any(v is None for v in rule.values()):
            invalid(path)
        try:
            return parse_access_spec(rule)
        except (ValueError, TypeError):
            raise SectionError("Invalid documents access rule.", path) from None

    def by_id(key):
        rules = mapping(data.get(key, {}), (key,))
        if not all(isinstance(k, str) and re.fullmatch("[0-9a-f]{32}", k) for k in rules):
            invalid((key,))
        return rules

    data = mapping(section.value, (), {
        "project_id", "storage", "image", "limits", "roots", "schedule", "access",
        "collections", "documents", "uploads", "assistant_models", "retention_days",
    })
    if not name(data.get("project_id")):
        invalid(("project_id",))
    storage = directory(data.get("storage"), ("storage",))
    limits = mapping(data.get("limits", {}), ("limits",), Limits.__dataclass_fields__)
    try:
        limits = Limits(**limits)
    except (TypeError, ValueError, OverflowError):
        raise SectionError("Invalid documents parser limits.", ("limits",)) from None
    try:
        launcher = PodmanLauncher(data.get("image"), limits=limits)
    except DocumentError:
        raise SectionError("Documents require a pinned Podman image ID.", ("image",)) from None
    roots = {}
    for alias, value in mapping(data.get("roots", {}), ("roots",)).items():
        if not name(alias):
            invalid(("roots",))
        roots[alias] = directory(value, ("roots", alias))
    schedule = {}
    for collection, spec in by_id("schedule").items():
        path = ("schedule", collection)
        mapping(spec, path, {"root", "seconds"})
        root, seconds = spec.get("root"), spec.get("seconds")
        if not isinstance(root, str) or root not in roots or type(seconds) is not int or not 1 <= seconds <= 31536000:
            invalid(path)
        schedule[collection] = (root, seconds)
    access = permission(data.get("access"), ("access",))
    if not (access.allow_users or access.allow_groups):
        raise SectionError("Documents require an explicit allowlist.", ("access",))
    uploads = None
    setting = data.get("uploads", False)
    if setting is True:
        uploads = UploadPolicy()
    elif setting is not False:
        options = mapping(setting, ("uploads",), UploadPolicy.__dataclass_fields__)
        if not options:
            invalid(("uploads",))
        groups = options.get("groups", [])
        if "groups" in options and (not isinstance(groups, list) or not groups or not all(name(g) for g in groups)):
            invalid(("uploads", "groups"))
        for key in ("max_bytes", "quota_bytes"):
            if key in options and (type(options[key]) is not int or options[key] <= 0):
                invalid(("uploads", key))
        if options.get("max_bytes", MAX_FILE) > MAX_FILE:
            invalid(("uploads", "max_bytes"))
        uploads = UploadPolicy(**{**options, "groups": frozenset(groups)})
    retention = data.get("retention_days", 30)
    if type(retention) is not int or not 0 <= retention <= 36500:
        invalid(("retention_days",))
    models = data.get("assistant_models", [])
    if not isinstance(models, list) or not all(isinstance(m, str) and m.strip() and m.strip() == m for m in models):
        invalid(("assistant_models",))
    return DocumentSettings(
        data["project_id"], storage, launcher, roots, schedule, access,
        {k: permission(v, ("collections", k)) for k, v in by_id("collections").items()},
        {k: permission(v, ("documents", k)) for k, v in by_id("documents").items()},
        uploads, frozenset(models), retention,
    )


register_section(ProjectSection("documents", load_documents))


def existing_project_file(path: Path) -> Path | None:
    """
    ``path`` if it is a project file that exists, ``None`` if nothing is there.

    A path that can't be examined (e.g. a parent directory that can't be searched),
    a dangling symlink or anything but a regular file raises ``ValueError``, so
    that a project file we can't read stops the server rather than being treated
    as absent, which would serve the app without the access rules it sets.
    """
    try:
        os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"The project file {path} cannot be examined: {exc.strerror or exc}.") from exc
    try:
        mode = os.stat(path).st_mode
    except OSError as exc:
        raise ValueError(f"The project file {path} cannot be read: {exc.strerror or exc}.") from exc
    if not stat.S_ISREG(mode):
        raise ValueError(f"The project file {path} is not a regular file.")
    return path


def project_beside(data: Iterable[Any]) -> Path | None:
    """
    The project file an app serving ``data`` reads when none is given:
    ``PROJECT_FILE`` in the directory of the first local data file or
    folder that has one. The working directory is not searched.
    """
    for item in data:
        if not isinstance(item, (str, os.PathLike)) or "://" in str(item):
            continue
        path = Path(item)
        if path.exists():
            candidate = existing_project_file((path if path.is_dir() else path.parent).resolve() / PROJECT_FILE)
            if candidate is not None:
                return candidate
    return None


def reject_classic_spec(path: str | os.PathLike) -> None:
    """
    Raise ``ValueError`` when ``path`` is a Lumen 1.x dashboard specification
    (``sources:`` with ``layouts:`` or ``targets:``) rather than a project file.
    A file that can't be read or parsed is left to the project loader to report.
    """
    import yaml

    try:
        spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return
    reject_classic_data(spec, path)


def reject_classic_data(spec: Any, path: str | os.PathLike | None) -> None:
    """Raise ``ValueError`` when the parsed ``spec`` is a Lumen 1.x dashboard specification."""
    if isinstance(spec, dict) and "sources" in spec and ("layouts" in spec or "targets" in spec):
        raise ValueError(
            f"{path} is a Lumen 1.x dashboard specification, which Lumen 2 no longer serves. "
            "Serve the data with 'lumen serve' and build its dashboards in the app."
        )


def cached_raw_section(project: Project, name: str, default: Any = None) -> Any:
    """
    ``panel_flowdash.project.current_raw_section``, without parsing the file again while its text is unchanged.

    The file is still read under ``FILE_LOCK`` on every call, so every write counts at once;
    only the ruamel.yaml parse is cached, by the text's digest. Drop it once
    ``panel_flowdash.project`` caches the parse itself.
    """
    from panel_flowdash import project as fd_project

    retry_sharing = getattr(fd_project, "_retry_sharing", lambda read: read())
    path = Path(project.path).resolve() if project.path else None
    if path is not None and path.is_file():
        with FILE_LOCK:
            try:
                text = retry_sharing(lambda: path.read_text(encoding="utf-8"))
            except OSError as exc:
                raise ProjectError(
                    [Problem(f"Cannot read the project file: {exc.strerror or exc}", str(path))]
                ) from None
            except UnicodeDecodeError as exc:
                raise ProjectError(
                    [Problem(f"The project file is not UTF-8 text: {exc.reason}", str(path))]
                ) from None
        key = str(path)
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
        with _RAW_YAML_LOCK:
            cached = _RAW_YAML_CACHE.get(key)
        if cached is not None and cached[0] == digest:
            data = cached[1]
        else:
            data, _ = parse_project_data(text, project.path)
            with _RAW_YAML_LOCK:
                if len(_RAW_YAML_CACHE) >= _RAW_YAML_LIMIT and key not in _RAW_YAML_CACHE:
                    _RAW_YAML_CACHE.pop(next(iter(_RAW_YAML_CACHE)))
                _RAW_YAML_CACHE[key] = (digest, data)
    else:
        data = project.data
    return copy.deepcopy(data[name]) if name in data else default


__all__ = [
    "DOCUMENT_SECTIONS", "DOCUMENT_SERVICE", "DOCUMENT_SESSION", "KEY", "PROJECT_FILE",
    "DocumentSettings", "Problem", "Project", "ProjectError", "ProjectSection", "Section",
    "SectionError", "cached_raw_section", "existing_project_file", "load_document_project",
    "load_project", "parse_project", "project_beside", "register_section", "reject_classic_data",
    "reject_classic_spec", "sections",
]
