"""
The Uploads section of panel-flowdash's admin view: whether people may
upload data files, who, which file types and how large. It edits the
project file's ``uploads:`` section (see ``lumen.flowdash.uploads``) with
the admin page's Save and Discard.
"""
from __future__ import annotations

import typing as t

from panel_flowdash.admin import SettingsForm, current_app, known_principals
from panel_flowdash.project import Project

from .uploads import (
    DEFAULT_MAX_MB, SECTION, UPLOADS_KEY, _settings_groups, extension_of,
    upload_formats,
)

_DEFAULTS = {"enabled": False, "groups": [], "formats": None, "max_mb": DEFAULT_MAX_MB}


def _clean(value: dict[str, t.Any]) -> dict[str, t.Any]:
    """Drop the settings left at their default, so the file says only what was set."""
    return {key: v for key, v in value.items() if not (key in _DEFAULTS and v == _DEFAULTS[key])}


def uploads_settings(project: Project, editable: bool = True) -> SettingsForm:
    """
    Build the admin view's Uploads section. Who may upload is a choice of
    the groups the app knows, empty for everyone, as Permissions picks who
    gets the assistant; the file types are the registered ones, all of them
    when the file lists none, so a type registered later is offered without
    a change here.
    """
    uploads = (project.context or {}).get(UPLOADS_KEY)
    formats = dict(uploads.formats if uploads is not None else upload_formats())

    def groups() -> dict[str, str]:
        return {group: group for group in known_principals(current_app(), project)[1]}

    def to_form(value: t.Any) -> dict[str, t.Any]:
        value = dict(value or {})
        chosen = value.get("formats")
        if chosen is None:
            value["formats"] = list(formats)
        elif isinstance(chosen, list):
            value["formats"] = [extension_of(f) for f in chosen if isinstance(f, str)]
        return value

    def from_form(value: dict[str, t.Any]) -> dict[str, t.Any]:
        value = dict(value)
        chosen = value.get("formats")
        if chosen is not None and set(chosen) >= set(formats):
            value["formats"] = None
        return _clean(value)

    return SettingsForm(
        project, SECTION,
        _settings_groups(groups, {f"{f.label} (.{ext})": ext for ext, f in formats.items()}),
        editable=editable, to_form=to_form, from_form=from_form,
    )
