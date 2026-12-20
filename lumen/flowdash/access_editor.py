"""
Admin-only access rule summary rendering and adapters for panel-flowdash's
reusable ``PermissionEditor`` and ``PermissionDialog`` in Lumen's Data section.

Shows each resource's effective access rule including inheritance (source to
table, source and tables to metric), previews changes live, warns and refuses
rules that would lock out the saving admin, and hides interactive editors when
running against a ``panel-flowdash`` release without ``permission_editor``.
"""
from __future__ import annotations

import typing as t

from collections.abc import Callable, Sequence

import panel as pn

from panel_flowdash.admin import chip
from panel_flowdash.auth import Permission
from panel_flowdash.project import Problem

from ..documents.policy import Policy
from .access import (
    EffectiveAccess, access_badge, describe_permission, lockout_reason,
    session_identity,
)
from .doc_viewer_pane import plain_text
from .markup import esc

ACCESS_CSS = """
.k .access-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.k .access-rules { margin: 8px 0 4px 0; padding-left: 16px; font-size: 0.8125rem;
  color: var(--mui-palette-text-primary); }
.k .access-rules li { margin: 2px 0; }
.k .access-rules b { font-weight: 500; }
.k .access-note { margin-top: 4px; }
"""


def document_access_editor(sharing, rules, *, document, on_save, on_cancel):
    """Preview exact sign-in IDs. The general permission editor also accepts groups and public grants."""
    parent = sharing.collection
    current = (sharing.restriction or parent) if document else parent
    inherit = pn.ui.Checkbox(label="Use collection settings", value=document and sharing.restriction is None,
                             visible=document, margin=0)
    if document:
        readers = pn.ui.MultiChoice(label="Collection readers", options=sorted(parent.readers),
                                    value=sorted(current.readers & parent.readers), sizing_mode="stretch_width")
        field = "value"
    else:
        readers = pn.ui.TextAreaInput(label="Reader IDs", value="\n".join(sorted(current.readers)), rows=2,
                                       helper_text="One sign-in ID per line. Leave empty for owner only.",
                                       sizing_mode="stretch_width")
        field = "value_input"
    readers.margin = 0
    assistant = pn.ui.Switch(label="Allow assistant access", margin=0,
                             value=current.assistant and (not document or parent.assistant))
    summary = plain_text()
    warning = pn.ui.Typography("", color="warning", variant="body2", margin=0)
    save = pn.ui.Button(label="Save access", variant="contained", color="primary", margin=0)
    cancel = pn.ui.Button(label="Cancel", variant="text", margin=0)

    def draft():
        if inherit.value and document:
            return None
        if sharing.delegated:
            ids = frozenset()
        elif document:
            ids = parent.readers.intersection(readers.value)
        else:
            ids = frozenset(s.strip() for s in readers.value_input.split("\n") if s.strip()) - {sharing.owner}
        return Policy(ids, assistant.value and (not document or parent.assistant))

    def preview(*events):
        policy = draft() or parent
        names = ", ".join(sorted(policy.readers)) or "Owner only"
        reason = ""
        if not document and any(r != r.strip() or "\n" in r or "\r" in r for r in current.readers):
            reason = "An existing ID cannot be edited one per line. Ask the administrator to update the policy."
        elif sharing.principal != sharing.owner and sharing.principal not in policy.readers:
            reason = "This change would remove your access. Keep your sign-in ID in the list."
        with pn.io.hold():
            readers.visible = not sharing.delegated and not inherit.value
            assistant.visible = not inherit.value
            assistant.disabled = document and not parent.assistant
            save.disabled = bool(reason)
            warning.object = reason
            summary.object = f"Readers: {names} · Assistant: {'On' if policy.assistant else 'Off'}"

    async def submit(event):
        if not save.disabled:
            save.disabled = True
            try:
                await on_save(draft())
            finally:
                preview()

    readers.param.watch(preview, field)
    assistant.param.watch(preview, "value")
    inherit.param.watch(preview, "value")
    save.on_click(submit)
    cancel.on_click(on_cancel)
    preview()
    inherited = [f"{name}: {describe_permission(rule)}" for name, rule in rules.items()
                 if rule and not rule.is_empty and (document or name != "Document")]
    if document:
        inherited.append(f"Collection assistant: {'On' if parent.assistant else 'Off'}")
    if sharing.delegated:
        inherited.append("Delegated collection: only the owner can read these files.")
    return pn.ui.Paper(
        pn.ui.Typography("Document access" if document else "Collection access", variant="h6", margin=0),
        plain_text(f"Owner: {sharing.owner}"), inherit, readers, assistant,
        pn.ui.Typography("Effective access", variant="subtitle2", margin=0), summary,
        plain_text("\n".join(inherited)),
        pn.ui.Typography("Readers must also pass every applicable project rule. Assistant use requires model consent.",
                         variant="body2", margin=0), warning,
        pn.ui.Row(save, cancel, sx={"gap": 1}), variant="outlined", sizing_mode="stretch_width", sx={"p": 2, "gap": 1.5},
    )


def _permission_editor_classes() -> tuple[t.Any, t.Any] | None:
    try:
        from panel_flowdash.admin import PermissionDialog, PermissionEditor
    except ImportError:
        return None
    return PermissionEditor, PermissionDialog


def permission_editor_supported() -> bool:
    """Whether ``panel_flowdash`` provides the reusable ``PermissionEditor`` and ``PermissionDialog``."""
    return _permission_editor_classes() is not None


def effective_access_html(effective: EffectiveAccess, *, compact: bool = False) -> str:
    """Render an ``EffectiveAccess`` summary as escaped HTML using admin kit styling."""
    label, tone = access_badge(effective)
    badge = chip(label, tone)
    if effective.is_empty:
        text = "Open to everyone" if compact else "Open to everyone with app access."
        return f'<div class="k"><div class="access-head">{badge}<span class="muted">{esc(text)}</span></div></div>'
    items: list[str] = []
    if effective.blocked_reason:
        items.append(f"<li><b>Blocked:</b> {esc(effective.blocked_reason)}</li>")
    for rule in effective.inherited:
        if not rule.permission.is_empty:
            items.append(f"<li><b>Inherited from {esc(rule.label)}:</b> {esc(describe_permission(rule.permission))}</li>")
    if effective.has_own:
        items.append(f"<li><b>This resource:</b> {esc(describe_permission(effective.own))}</li>")
    elif effective.has_inherited:
        items.append('<li><b>This resource:</b> <span class="muted">No own rule (inherits above)</span></li>')
    if compact:
        if effective.has_own and not effective.has_inherited and not effective.blocked_reason:
            return (
                f'<div class="k"><div class="access-head">{badge}'
                f'<span>{esc(describe_permission(effective.own))}</span></div></div>'
            )
        return f'<div class="k"><div class="access-head">{badge}</div><ul class="access-rules">{"".join(items)}</ul></div>'
    n_rules = sum(1 for r in effective.inherited if not r.permission.is_empty) + int(effective.has_own)
    note = (
        "Effective access requires passing every rule above. Admins pass allowlists unless explicitly denied."
        if n_rules > 1
        else "Admins pass allowlists unless explicitly denied."
    )
    return (
        f'<div class="k"><div class="access-head">{badge}</div>'
        f'<ul class="access-rules">{"".join(items)}</ul>'
        f'<div class="muted small access-note">{esc(note)}</div></div>'
    )


def make_effective_display(effective: EffectiveAccess) -> Callable[[Permission], str]:
    """Build an ``effective_display`` callback combining ``effective``'s inheritance with the live draft."""
    inherited = effective.inherited
    blocked_reason = effective.blocked_reason

    def _display(perm: Permission) -> str:
        return effective_access_html(
            EffectiveAccess(own=perm, inherited=inherited, blocked_reason=blocked_reason),
        )

    return _display


def make_lockout_check(app: t.Any, project: t.Any) -> Callable[[Permission], str | None]:
    """Build a ``lockout_check`` callback evaluating ``lockout_reason`` against the session identity."""

    def _check(perm: Permission) -> str | None:
        if app is None:
            return None
        context = getattr(project, "context", None) if project is not None else None
        identity = session_identity(context, app=app)
        return lockout_reason(perm, identity)

    return _check


def build_access_editor(
    *,
    title: str = "Edit access rules",
    save_label: str = "Save access",
    framed: bool = True,
    app: t.Any = None,
    project: t.Any = None,
    on_save: Callable[[Permission], Sequence[Problem]] | None = None,
    on_cancel: Callable[[], t.Any] | None = None,
) -> t.Any:
    """Create a ``PermissionEditor`` configured for Lumen's Data pages, or None if unavailable."""
    classes = _permission_editor_classes()
    if classes is None:
        return None
    PermissionEditor, _ = classes
    return PermissionEditor(
        title=title,
        caption_text="Comma-separated user or group names. Leave all fields empty to clear this resource's own rule.",
        save_label=save_label,
        framed=framed,
        app=app,
        project=project,
        lockout_check=make_lockout_check(app, project),
        effective_stylesheets=(ACCESS_CSS,),
        on_save=on_save,
        on_cancel=on_cancel,
        css_classes=("lumen-access-editor",),
    )


def build_access_dialog(*, app: t.Any = None, project: t.Any = None) -> t.Any:
    """Create a ``PermissionDialog`` configured for Lumen's source cards, or None if unavailable."""
    classes = _permission_editor_classes()
    if classes is None:
        return None
    _, PermissionDialog = classes
    return PermissionDialog(
        app=app,
        project=project,
        lockout_check=make_lockout_check(app, project),
        effective_stylesheets=(ACCESS_CSS,),
        css_classes=("lumen-access-dialog", "lumen-access-editor"),
    )


def load_access_editor(
    editor: t.Any,
    effective: EffectiveAccess,
    *,
    title: str | None = None,
    app: t.Any = None,
    project: t.Any = None,
) -> None:
    """Populate a ``PermissionEditor`` with ``effective`` and Lumen's preview/lockout hooks."""
    editor.load(
        effective.own,
        title=title,
        app=app,
        project=project,
        effective_display=make_effective_display(effective),
        lockout_check=make_lockout_check(app, project),
    )


def open_access_dialog(
    dialog: t.Any,
    title: str,
    effective: EffectiveAccess,
    on_save: Callable[[Permission], Sequence[Problem]],
    *,
    app: t.Any = None,
    project: t.Any = None,
) -> None:
    """Open a ``PermissionDialog`` with ``effective`` and Lumen's preview/lockout hooks."""
    dialog.open(
        title,
        effective.own,
        on_save,
        app=app,
        project=project,
        effective_display=make_effective_display(effective),
        lockout_check=make_lockout_check(app, project),
    )
