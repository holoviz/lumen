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

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from panel_flowdash.project import (
    KEY, PROJECT_FILE, Problem, Project, ProjectError, ProjectSection, Section,
    SectionError, load_project, parse_project, register_section, sections,
)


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
            candidate = (path if path.is_dir() else path.parent).resolve() / PROJECT_FILE
            if candidate.is_file():
                return candidate
    return None


__all__ = [
    "KEY", "PROJECT_FILE", "Problem", "Project", "ProjectError", "ProjectSection", "Section",
    "SectionError", "load_project", "parse_project", "project_beside", "register_section", "sections",
]
