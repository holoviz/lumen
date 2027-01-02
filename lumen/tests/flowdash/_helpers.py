from types import SimpleNamespace

import panel as pn

from panel_flowdash import MemoryAssetStore
from panel_flowdash.auth import Identity

from lumen.flowdash import SOURCES_KEY
from lumen.flowdash.project import PROJECT_FILE, load_project
from lumen.flowdash.uploads import UPLOADS_KEY, Uploads


def stop_ui_servers():
    """
    Stop the servers a UI test started and forget every session they served.

    A server skips destroying a session while one of its callbacks is still
    running, which leaves the session's pages registered. Panel syncs every
    registered page with its global busy state, so a later test would patch
    the document of a session whose server is gone.
    """
    pn.state.reset()


def make_project(tmp_path, yaml_text, source, context=None):
    sources = {source.name: source}
    path = tmp_path / PROJECT_FILE
    path.write_text(yaml_text, encoding="utf-8")
    project = load_project(path, {SOURCES_KEY: sources, **(context or {})})
    project.context[UPLOADS_KEY] = Uploads(tmp_path / "uploads", sources, project=project)
    return project


class Admin:
    identity = Identity("ana")

    def __init__(self, admin=True):
        self.admin = admin

    def still_admin(self):
        return self.admin


class FakeSession:
    """The parts of a FlowDash app's session the Data section's pages use."""

    def __init__(self, project, admin=False, user="bo", store=None, groups=()):
        self.project = project
        self.is_admin = self.admin = admin
        self.store = store or MemoryAssetStore()
        self.identity = Identity(user, groups=frozenset(groups)) if user is not None else None
        self.notified = []

    def still_admin(self):
        return self.admin

    def settings_project(self):
        return self.project

    @property
    def default_allow(self):
        return False

    def notify(self, severity, message, duration=3000):
        self.notified.append((severity, message))


class AccessSession(FakeSession):
    def __init__(
        self,
        project,
        *,
        user: str = "ana",
        groups: tuple[str, ...] = ("admins",),
        admin: bool = True,
        oauth_user: str | None = None,
        system_user: str | None = None,
        identity: Identity | None = ...,
    ):
        super().__init__(project, admin, user, groups=groups)
        if identity is not ...:
            self.identity = identity
        elif oauth_user is not None or system_user is not None:
            self.identity = Identity(user=user, oauth_user=oauth_user, system_user=system_user, groups=frozenset(groups))

    def _authorize_admin(self, *, fresh: bool = False) -> bool:
        return self.admin

    def _known_users(self):
        return ["alice", "ana", "bob"]

    def _known_groups(self):
        return ["admins", "finance", "hr"]


class FakeAgentSession:
    """The parts of panel-flowdash's AgentSession that model resolution reads, without a model policy."""

    def __init__(self, model):
        self.runner = SimpleNamespace(model=model, agent=None, run_kwargs={})
        self.ledger = None

    def plan_request(self, target):
        return None, {}, None


class MetadataSession(FakeSession):
    def __init__(self, project, *, admin=True, user="ana", agent_model=None):
        super().__init__(project, admin, user)
        self.agent_session = FakeAgentSession(agent_model) if agent_model is not None else None
