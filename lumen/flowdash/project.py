"""
The project file, ``flowdash.yaml``: one YAML file of named sections that
configure an app, e.g. ``metrics:``, with every value's line and column kept
so a problem is reported where it is written.

panel-flowdash's ``panel_flowdash.project`` reads it, and Lumen registers
its ``metrics:`` section there (see ``lumen.flowdash.metrics``). This module
re-exports that loader.
"""
from __future__ import annotations

import os
import stat

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from panel_flowdash.project import (
    KEY, PROJECT_FILE, Problem, Project, ProjectError, ProjectSection, Section,
    SectionError, load_project, parse_project, register_section, sections,
)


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


__all__ = [
    "KEY", "PROJECT_FILE", "Problem", "Project", "ProjectError", "ProjectSection", "Section",
    "SectionError", "existing_project_file", "load_project", "parse_project", "project_beside", "register_section", "reject_classic_data", "reject_classic_spec", "sections",
]
