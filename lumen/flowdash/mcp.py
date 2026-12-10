"""
MCP server integrations in Lumen's FlowDash app: wiring to
``panel_flowdash.mcp`` and ``panel_flowdash.admin.mcp``.
"""
from __future__ import annotations

import typing as t

from collections.abc import Callable

from .access import session_identity


def visible_mcp_servers(
    project: t.Any,
    app: t.Any = None,
    *,
    admin: bool = False,
) -> list[t.Any]:
    """
    MCP servers visible in the Data section for the current session: admins see
    every configured server (including disabled servers and servers whose
    ``access:`` rule denies them, so they can manage and fix rules); everyone
    else sees only enabled servers allowed by ``mcp_server_authorized``.
    """
    from panel_flowdash.mcp import configured_servers, mcp_server_authorized

    servers = list(configured_servers(project, app).values())
    if admin:
        return servers
    context = getattr(project, "context", None) or {}
    identity = session_identity(context, app=app)
    return [
        server
        for server in servers
        if server.enabled and mcp_server_authorized(server, identity, is_admin=False)
    ]


def integrations_view(
    project: t.Any,
    *,
    app: t.Any = None,
    editable: bool = False,
    on_change: Callable[[], t.Any] | None = None,
) -> t.Any:
    """Build panel-flowdash's ``MCPSettings`` view configured for Lumen's Data section."""
    from panel_flowdash.admin import MCPSettings

    return MCPSettings(
        project,
        editable=editable,
        app=app,
        show_access=True,
        show_add=False,
        on_change=on_change,
    )


__all__ = [
    "integrations_view",
    "visible_mcp_servers",
]
