"""Hosted document policy. Use real stores and jobs, never a cloud model."""

import argparse
import asyncio
import os
import threading

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import yaml

from bokeh.document import Document
from panel.command import Serve
from panel.io.document import set_curdoc
from panel_flowdash.audit import AUDIT_FILE
from panel_flowdash.auth import Identity
from tornado.ioloop import IOLoop

from lumen.command.serve import LumenServe
from lumen.documents import DocumentError
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.models import Version
from lumen.documents.policy import Access, Policy
from lumen.flowdash.access import IDENTITY_KEY
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents import ProjectDocuments
from lumen.flowdash.project import (
    DOCUMENT_SERVICE, DOCUMENT_SESSION, ProjectError, load_project,
    parse_project,
)
from lumen.flowdash.redact import redact_spec
from lumen.tests.documents.test_index import page
from lumen.tests.flowdash.test_serve import parse

posix = pytest.mark.skipif(os.name != "posix", reason="Document storage requires POSIX")
CANARY = "privatecanary"


def app(user="alice", admin=True, groups=()):
    return SimpleNamespace(
        identity=Identity(user, oauth_user=user, groups=frozenset(groups)),
        still_admin=lambda: admin,
    )


@pytest.fixture
def spec(tmp_path):
    root = tmp_path / CANARY
    root.mkdir()
    return {
        "general": {"admins": ["auth:alice"]},
        "documents": {
            "project_id": "reports", "storage": str(tmp_path / "private"), "image": "a" * 64,
            "roots": {"annual": str(root)}, "limits": {"pages": 10},
            "access": {"allow_users": ["alice"], "allow_groups": ["staff"], "deny_users": ["eve"]},
            "assistant_models": ["approved"],
        },
    }


@pytest.fixture
def project(tmp_path, spec):
    path = tmp_path / "flowdash.yaml"
    path.write_text(yaml.safe_dump(spec))
    return load_project(path)


@pytest.fixture
def service(project):
    return ProjectDocuments(project)


def publish(service, collection, title):
    store = service._store.with_access(lambda *_: Access("alice", write=True))
    return store.publish(
        store.prepare(collection, title), BytesIO(b"test"), title=title, parser_profile=service._config.launcher.profile,
    ).document_id


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("invalid", [
    {"image": CANARY}, {"storage": CANARY}, {"project_id": ""}, {"access": {}},
    {"access": {CANARY: True}}, {"access": {"allow_users": [None]}}, {"trusted": True},
    {"roots": {CANARY: "../private"}}, {"limits": {"pages": True}}, {"limits": {"seconds": float("nan")}},
    {"uploads": CANARY}, {"assistant_models": CANARY}, {"schedule": {CANARY: {}}},
    {"schedule": {"a" * 32: {"root": CANARY, "seconds": 10}}}, {"collections": {"a" * 32: {CANARY: 1}}},
])
def test_invalid_section_reports_position_without_values(spec, lazy, invalid, caplog):
    spec["documents"].update(invalid)
    with pytest.raises(ProjectError) as error:
        parse_project(yaml.safe_dump(spec), "config.yaml", lazy=lazy).get("documents")
    problem, = error.value.problems
    assert problem.section == "documents" and problem.line and problem.column
    assert "config.yaml:" in str(error.value)
    assert CANARY not in str(error.value) + caplog.text + repr(redact_spec(spec))


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("broken", ["  image: [", f"  {CANARY}: x\n  {CANARY}: y", "  access: {}"])
def test_never_fall_back_to_an_ordinary_project(tmp_path, monkeypatch, caplog, strict, broken):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "flowdash.yaml").write_text(f"documents:\n{broken}\n")
    with pytest.raises(ProjectError) as error:
        build_project_routes(strict_project=strict)
    assert error.value.problems[0].line
    assert CANARY not in caplog.text + str(error.value)


def test_registration_does_not_open_storage(spec, tmp_path):
    config = parse_project(yaml.safe_dump(spec)).get("documents")
    assert config.launcher.limits.pages == 10
    assert not config.uploads and not (tmp_path / "private").exists()
    assert "documents" not in parse_project("")


@posix
def test_documents_only_before_source_or_upload_restore(project, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for options in (
        {"data": ["missing.csv"]}, {"source_registry": object()}, {"component_libraries": ["other"]},
        {"agent_model": "test"}, {"static_roots": [tmp_path]}, {"static_roots": [tmp_path / "private" / "nested"]},
    ):
        with pytest.raises(ProjectError, match=r"flowdash.yaml:") as error:
            build_project_routes(**options)
        assert CANARY not in str(error.value)
    assert not (tmp_path / "private").exists()
    project.data["metrics"] = {}
    with pytest.raises(ProjectError, match="documents-only"):
        build_project_routes(project=project)


@posix
def test_two_routes_attach_separate_handles_after_access(project, tmp_path, monkeypatch):
    from panel_flowdash import app as host

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("panel.config.authorize_callback", None)
    with patch.object(host.FlowDashApp, "build_routes", wraps=host.FlowDashApp.build_routes) as build:
        routes, loaded = build_project_routes(project=project, url_prefix="/reports")
    if hasattr(host.FlowDashApp, "_access_gate"):
        assert build.call_args.kwargs["url_prefix"] == "/reports"
    service = loaded.context[DOCUMENT_SERVICE]
    _, again = build_project_routes(project=project, url_prefix="/reports")
    assert again.context[DOCUMENT_SERVICE] is service
    sessions = []
    try:
        for user in ("alice", "bob"):
            identity = app(user, groups=("staff",)).identity
            with patch.object(host, "resolve_identity", return_value=identity), set_curdoc(Document()):
                session = routes["/"]()
                sessions.append(session)
                assert not session.include_builtin_components and not session.agent_session
                assert session.editor.context[IDENTITY_KEY] == identity
                assert session.editor.context[DOCUMENT_SESSION].list() == ()
        assert sessions[0].editor.context[DOCUMENT_SESSION] is not sessions[1].editor.context[DOCUMENT_SESSION]
        assert DOCUMENT_SESSION not in loaded.context and IDENTITY_KEY not in loaded.context
        sessions[0].editor.context[DOCUMENT_SESSION].close()
        assert sessions[1].editor.context[DOCUMENT_SESSION].list() == ()
    finally:
        for session in sessions:
            session.editor.dispose()


@posix
@pytest.mark.parametrize("identity", [
    None, Identity("anonymous"), Identity("alice", system_user="alice"),
    Identity("guest", oauth_user="guest"), Identity(" ", oauth_user=" "), Identity("eve", oauth_user="eve"),
])
def test_missing_or_denied_identity_never_gets_a_handle(service, identity):
    session = app()
    session.identity = identity
    with pytest.raises(DocumentError, match="unavailable"):
        service.session(session)


@posix
def test_live_membership_and_admin_check(service):
    reader = app("bob", False, ("staff",))
    handle = service.session(reader)
    assert handle.list() == ()
    reader.identity = replace(reader.identity, groups=frozenset())
    with pytest.raises(DocumentError):
        handle.list()
    admin = app()
    handle = service.session(admin)
    admin.still_admin = lambda: False
    with pytest.raises(DocumentError):
        handle.create_collection()
    handle = service.session(admin)
    admin.identity = None
    with pytest.raises(DocumentError):
        handle.list()
    admin.identity = app().identity
    with pytest.raises(DocumentError):
        handle.list()


@posix
def test_concurrent_reads_private_sharing_and_assistant_consent(service, caplog, tmp_path):
    owner = service.session(app())
    reader = service.session(app("bob", True))
    collection = owner.create_collection()
    restricted = publish(service, collection, CANARY)
    visible = publish(service, collection, "shared.pdf")
    assert not reader.list()
    with pytest.raises(DocumentError):
        reader.set_policy(collection, Policy(assistant=True))
    owner.set_policy(collection, Policy(frozenset({"bob"})))
    owner.set_policy(collection, Policy(), document_id=restricted)
    with ThreadPoolExecutor(2) as pool:
        mine, theirs = pool.map(lambda s: s.list(), (owner, reader))
    assert len(mine) == 2 and [doc.document_id for doc in theirs] == [visible]
    assert reader.for_assistant("approved", consent=True) == ()
    owner.set_policy(collection, Policy(frozenset({"bob"}), assistant=True))
    assert reader.for_assistant("approved", consent=True) == theirs
    assert owner.for_assistant("approved", consent=True) == theirs
    with pytest.raises(DocumentError):
        reader.for_assistant("approved")
    with pytest.raises(DocumentError):
        reader.for_assistant("other", consent=True)
    owner.set_policy(collection, Policy())
    assert not reader.list()
    audit = tmp_path / AUDIT_FILE
    assert collection in audit.read_text() and CANARY not in caplog.text + audit.read_text()


@posix
def test_reload_intersects_host_rules_and_stored_grants(service, project, tmp_path):
    owner = service.session(app())
    collection = owner.create_collection()
    doc = publish(service, collection, CANARY)
    owner.set_policy(collection, Policy(frozenset({"bob"})))
    bob = app("bob")
    reader = service.session(bob)
    assert len(reader.list()) == 1
    for key, target in (("collections", collection), ("documents", doc)):
        config = {**project.raw("documents"), key: {target: {"deny_users": ["bob"]}}}
        project.set("documents", config)
        with pytest.raises(DocumentError):
            reader.list()
        reader = service.session(bob)
        assert reader.list() == ()
        config.pop(key)
        project.set("documents", config)
        reader = service.session(bob)
        assert len(reader.list()) == 1
    (tmp_path / "flowdash.yaml").unlink()
    with pytest.raises(DocumentError):
        reader.list()


@pytest.fixture
def scheduled(service, project, tmp_path, monkeypatch):
    collection = service.session(app()).create_collection()
    project.set("documents", {
        **project.raw("documents"), "schedule": {collection: {"root": "annual", "seconds": 600}}, "uploads": True,
    })
    (tmp_path / CANARY / "report.pdf").write_bytes(b"report")
    monkeypatch.setattr(PodmanLauncher, "check", AsyncMock())
    return collection


@posix
async def test_progress_and_controls_recheck_current_access(service, scheduled, project):
    admin = app()
    owner = service.session(admin)
    assert owner.uploads_enabled
    reader = service.session(app("bob"))
    for operation in (reader.progress, reader.cancel, reader.sync):
        with pytest.raises(DocumentError):
            operation(scheduled)
    updates = owner.subscribe(scheduled)
    assert (await anext(updates)).discovered == 0
    project.set("documents", {**project.raw("documents"), "access": {"allow_users": ["bob"], "deny_users": ["alice"]}})
    with pytest.raises(DocumentError):
        await anext(updates)
    for operation in (owner.progress, owner.cancel, owner.sync):
        with pytest.raises(DocumentError):
            operation(scheduled)


@posix
@pytest.mark.parametrize("change", ["close_tab", "revoke", "revision", "remove_admin", "identity_loss", "group_change"])
async def test_job_publication_requires_live_grants(service, scheduled, project, monkeypatch, change, caplog):
    started = asyncio.Event()
    resume = threading.Event()
    loop = asyncio.get_running_loop()

    async def validate(self, data):
        loop.call_soon_threadsafe(started.set)
        await asyncio.to_thread(resume.wait, 10)
        return 1

    async def read_page(self, data, doc, version, extraction, number):
        return page(Version(doc, version, extraction, self.profile), "report")

    monkeypatch.setattr(PodmanLauncher, "validate", validate)
    monkeypatch.setattr(PodmanLauncher, "read_page", read_page)
    actor = app()
    owner = service.session(actor)
    automatic = change in ("revoke", "remove_admin")
    if not automatic:
        monkeypatch.setattr(service, "_due", lambda: (None, ()))
    await service.start()
    try:
        if not automatic:
            owner.sync(scheduled)
        await asyncio.wait_for(started.wait(), 10)
        task = service._tasks[scheduled]
        if change == "close_tab":
            owner.close()
        elif change == "identity_loss":
            actor.identity = None
        elif change == "group_change":
            actor.identity = replace(actor.identity, groups=frozenset({"changed"}))
        elif change == "revision":
            owner.set_policy(scheduled, Policy(assistant=True))
        elif change == "remove_admin":
            project.set("general", {"admins": []})
        else:
            project.set("documents", {**project.raw("documents"), "access": {"allow_users": ["bob"], "deny_users": ["alice"]}})
        resume.set()
        await task
        with service._store.transaction() as db:
            count = db.execute("SELECT count(*) FROM versions").fetchone()[0]
        assert count == int(change == "close_tab")
        if count:
            assert service.session(app()).progress(scheduled).ready == 1
        assert CANARY not in caplog.text
    finally:
        resume.set()
        await service.close()
    assert not service._tasks and service._scheduler.done()
    with pytest.raises(DocumentError):
        service.session(app())


@posix
def test_cli_starts_after_server_setup_and_stops_on_shutdown(tmp_path, project, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("panel.config.authorize_callback", None)
    command = LumenServe(argparse.ArgumentParser())
    probe = AsyncMock()
    monkeypatch.setattr(PodmanLauncher, "check", probe)
    args = parse(project.path, "--prefix", "reports")
    loop = IOLoop.current()

    def serve(_args):
        probe.assert_not_awaited()
        command.customize_server(SimpleNamespace(io_loop=loop))
        probe.assert_awaited_once()
        assert not command._documents._scheduler.done()

    with patch.object(Serve, "invoke", side_effect=serve), patch.object(Serve, "customize_server", lambda self, server: server):
        command.invoke(args)
    assert command._documents._scheduler.done()


@posix
@pytest.mark.parametrize("mode", ["static", "reuse"])
def test_cli_rejects_shared_document_state(tmp_path, project, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("panel.config.authorize_callback", None)
    options = ["--static-dirs", f"assets={tmp_path}"] if mode == "static" else ["--reuse-sessions"]
    command = LumenServe(argparse.ArgumentParser())
    with patch.object(Serve, "invoke") as start, pytest.raises(ValueError):
        command.invoke(parse(project.path, *options))
    start.assert_not_called()


@posix
def test_rollback_on_revocation_between_authorization_and_commit(service):
    actor = app()
    owner = service.session(actor)
    calls = iter([True, False])
    actor.still_admin = lambda: next(calls)
    with pytest.raises(DocumentError):
        owner.create_collection()
    with service._store.transaction() as db:
        assert not db.execute("SELECT 1 FROM collections").fetchall()


@posix
async def test_failed_probe_never_starts_workers(service, monkeypatch):
    monkeypatch.setattr(PodmanLauncher, "check", AsyncMock(side_effect=DocumentError("containment_required", "offline")))
    with pytest.raises(DocumentError, match="offline"):
        await service.start()
    assert not service._tasks and service._scheduler is None
    await service.close()
