"""Hosted document policy. Use real stores and jobs, never a cloud model."""

import argparse
import asyncio
import os
import re
import threading
import time

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import panel as pn
import param
import pytest
import yaml

from bokeh.document import Document
from panel.command import Serve
from panel.io.document import set_curdoc
from panel_flowdash.audit import AUDIT_FILE
from panel_flowdash.auth import Identity
from tornado.ioloop import IOLoop

# lumen.flowdash.access imports duckdb, which the minimal test-core environment omits.
pytest.importorskip("duckdb")

from lumen.command.serve import LumenServe
from lumen.documents import DocumentError
from lumen.documents.connectors.local import LocalConnector
from lumen.documents.index import PassageIndex
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.models import Version
from lumen.documents.policy import Policy
from lumen.documents.sync import SyncJob
from lumen.documents.text import TextEvidence
from lumen.flowdash.access import IDENTITY_KEY
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents import (
    PAGE_SIZE, Folder, ProjectDocuments, _answer,
)
from lumen.flowdash.documents_ui import DocumentsView, _bytes
from lumen.flowdash.project import (
    DOCUMENT_SERVICE, DOCUMENT_SESSION, ProjectError, parse_project,
)
from lumen.flowdash.redact import redact_spec
from lumen.tests.documents._helpers import page, publish as publish_pages
from lumen.tests.flowdash._documents import (  # noqa: F401 (pytest fixtures)
    CANARY, app, document_project, document_service, document_spec, publish,
)
from lumen.tests.flowdash._serve import parse

posix = pytest.mark.skipif(os.name != "posix", reason="Document storage requires POSIX")


@pytest.fixture
def signed_in(project, service, tmp_path, monkeypatch):
    monkeypatch.setattr(pn.config, "authorize_callback", None)
    monkeypatch.setattr(pn.config, "oauth_provider", "google")
    users = {}
    monkeypatch.setattr(type(pn.state), "user", property(lambda state: users.get(state.curdoc)))
    monkeypatch.setattr(type(pn.state), "user_info", property(lambda state: {
        "email": f"{state.user}@example.com", "email_verified": True,
    }))
    project.context[DOCUMENT_SERVICE] = service
    sessions = []

    def open_session(user):
        routes, _ = build_project_routes(project=project, project_dir=tmp_path)
        doc = Document()
        users[doc] = user
        with set_curdoc(doc):
            session = routes["/"]()
        sessions.append(session)
        # A bare Bokeh document has no server session to start the periodic access check.
        session._access_watched = True
        return doc, session

    yield open_session
    for session in sessions:
        session.editor.dispose()
        session.store.close()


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


@posix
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
def test_static_roots_are_checked_on_every_route_build(project, tmp_path, monkeypatch):
    monkeypatch.setattr(pn.config, "authorize_callback", None)
    for cached in (False, True):
        if cached:
            build_project_routes(project=project, project_dir=tmp_path)
        for roots in ([tmp_path], "public", b"public", tmp_path):
            with pytest.raises(ProjectError, match="Check private document storage") as error:
                build_project_routes(project=project, project_dir=tmp_path, static_roots=roots)
            assert CANARY not in str(error.value)


@posix
def test_two_routes_attach_separate_handles_after_access(project, tmp_path, monkeypatch):
    from panel_flowdash import app as host

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("panel.config.authorize_callback", None)
    with patch.object(host.FlowDashApp, "build_routes", wraps=host.FlowDashApp.build_routes) as build:
        routes, loaded = build_project_routes(project=project, url_prefix="/reports")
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
def test_invited_access_uses_the_handle_not_the_current_document(signed_in, service, project):
    from panel_flowdash import users

    project.set("users", {"access": "invited"})
    project.set("permissions", {"people": {"bob": {"groups": ["staff"]}}})
    alice_doc, alice = signed_in("alice")
    _, bob = signed_in("bob")
    with set_curdoc(alice_doc):
        assert pn.state.user == "alice" and alice.still_admin()
        assert "staff" in bob.identity.groups
        with pytest.raises(DocumentError):
            service.session(bob)
        assert service.session(alice).list() == ()
        users.installed_gate().conflict = True
        with pytest.raises(DocumentError):
            service.session(alice)


@posix
@pytest.mark.parametrize("condition", ["_access_ended", "_admin_by_token", "shared_password", "unverified"])
def test_sign_in_must_remain_valid(signed_in, service, condition, monkeypatch):
    _, alice = signed_in("alice")
    handle = service.session(alice)
    if condition == "shared_password":
        monkeypatch.setattr(pn.config, "oauth_provider", None)
        monkeypatch.setattr(pn.config, "basic_auth", "shared")
    elif condition == "unverified":
        alice.identity.user_info["email_verified"] = False
    else:
        setattr(alice, condition, True)
    with pytest.raises(DocumentError):
        handle.list()


@posix
@pytest.mark.parametrize("permissions", [
    {"people": {"bob": {"groups": []}}},
    {"people": {"bob": {"groups": ["staff"], "assistant": False}}},
    {"people": {"bob": {"groups": ["staff"]}}, "assistant_groups": ["other"]},
])
def test_permissions_reload_revokes_open_handle(signed_in, service, project, permissions):
    project.set("permissions", {"people": {"bob": {"groups": ["staff"]}}})
    _, bob = signed_in("bob")
    handle = service.session(bob)
    assert handle.for_assistant("approved", consent=True) == ()
    project.set("permissions", permissions)
    with pytest.raises(DocumentError):
        handle.for_assistant("approved", consent=True)


@posix
@pytest.mark.parametrize("rule", [{"deny_users": ["alice"]}, {"deny_groups": ["staff"]}])
def test_explicit_denials_apply_to_the_admin_owner(signed_in, service, project, rule):
    project.set("permissions", {"people": {"alice": {"groups": ["staff"]}}})
    _, alice = signed_in("alice")
    owner = service.session(alice)
    collection = owner.create_collection()
    document = publish(service, collection, CANARY)
    config = project.raw("documents")
    for section, key in (("collections", collection), ("documents", document)):
        project.set("documents", {**config, section: {key: rule}})
        assert service.session(alice).list() == ()
    project.set("documents", {**config, "access": {**config["access"], **rule}})
    with pytest.raises(DocumentError):
        service.session(alice)


@posix
@pytest.mark.parametrize("change", [
    {"storage": "/other"}, {"project_id": "other"}, {"roots": {}}, {"image": "b" * 64}, {"limits": {"pages": 1}},
    {"catalog": {}}, {"metrics": {}}, {"users": {"access": "invalid"}}, {"theme": "invalid"},
])
def test_reload_rejects_invalid_or_incompatible_projects(service, tmp_path, spec, change):
    handle = service.session(app())
    assert handle.list() == ()
    target = spec if change.keys() & {"catalog", "metrics", "users", "theme"} else spec["documents"]
    target.update(change)
    (tmp_path / "flowdash.yaml").write_text(yaml.safe_dump(spec))
    with pytest.raises(DocumentError, match="unavailable"):
        handle.list()
    with pytest.raises(DocumentError):
        service.session(app())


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
@pytest.mark.parametrize("reason", ["deny_groups", "group_admin", "confirm", "no_loop"])
async def test_refused_sync_does_not_create_or_audit_a_job(service, scheduled, project, signed_in, monkeypatch, reason):
    if reason == "group_admin":
        project.set("general", {"admins": []})
        project.set("permissions", {"admin_groups": ["staff"], "people": {"alice": {"groups": ["staff"]}}})
    elif reason == "deny_groups":
        config = project.raw("documents")
        project.set("documents", {**config, "access": {**config["access"], "deny_groups": ["other"]}})
    _, alice = signed_in("alice")
    assert alice.still_admin()
    owner = service.session(alice)
    monkeypatch.setattr(service, "_due", lambda: (None, ()))
    await service.start()
    try:
        with patch("lumen.flowdash.documents.record_document") as audit, pytest.raises(DocumentError):
            if reason == "no_loop":
                await asyncio.to_thread(owner.sync, scheduled)
            else:
                owner.sync(scheduled, confirm=1 if reason == "confirm" else False)
        audit.assert_not_called()
        assert not service._tasks
        with service._store.transaction() as db:
            assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='sync_jobs'").fetchone()
    finally:
        await service.close()


@posix
async def test_manual_ocr_requires_active_service_and_audits_only_publication(service, project, monkeypatch):
    owner = service.session(app())
    item = SimpleNamespace(key="report", version="v1")
    monkeypatch.setattr(PodmanLauncher, "check", AsyncMock())
    await service.start()
    try:
        with patch("lumen.flowdash.documents.run_ocr") as run, patch("lumen.flowdash.documents.record_document") as audit:
            with pytest.raises(DocumentError):
                await asyncio.to_thread(asyncio.run, owner.recognize(item, "eng", None))
            with patch.object(service, "_closing", True), pytest.raises(DocumentError):
                await owner.recognize(item, "eng", None)
            run.assert_not_awaited()
            run.side_effect = DocumentError("timeout", "Timed out")
            with pytest.raises(DocumentError, match="Timed out"):
                await owner.recognize(item, "eng", None)
            audit.assert_not_called()
            run.side_effect = None
            await owner.recognize(item, "eng", None)
            audit.assert_called_once_with(project, "ocr", item.key)
    finally:
        await service.close()


@posix
def test_recent_completion_does_not_delay_interrupted_sync(service, scheduled):
    service.session(app()).progress(scheduled)
    for state in ("complete", "discovering", "indexing", "paused"):
        with service._store.transaction(write=True) as db:
            db.execute("UPDATE sync_jobs SET state=?, finished=?", (state, time.time()))
        assert (scheduled in service._due()[1]) == (state in ("discovering", "indexing"))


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
async def test_invited_admin_can_sync_without_a_current_document(service, scheduled, project, signed_in, monkeypatch):
    project.set("users", {"access": "invited"})
    doc, alice = signed_in("alice")

    async def read_page(self, data, doc, version, extraction, number):
        return page(Version(doc, version, extraction, self.profile), "report")

    monkeypatch.setattr(PodmanLauncher, "validate", AsyncMock(return_value=1))
    monkeypatch.setattr(PodmanLauncher, "read_page", read_page)
    monkeypatch.setattr(service, "_due", lambda: (None, ()))
    await service.start()
    try:
        with set_curdoc(doc):
            owner = service.session(alice)
            owner.sync(scheduled)
        await service._tasks[scheduled]
        assert owner.progress(scheduled).ready == 1
        assert len(owner.list()) == 1
    finally:
        await service.close()


@posix
async def test_cancel_stops_the_running_parser(service, scheduled, monkeypatch):
    started = asyncio.Event()
    stopped = threading.Event()
    loop = asyncio.get_running_loop()

    async def validate(self, data):
        loop.call_soon_threadsafe(started.set)
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    monkeypatch.setattr(PodmanLauncher, "validate", validate)
    monkeypatch.setattr(service, "_due", lambda: (None, ()))
    owner = service.session(app())
    await service.start()
    try:
        owner.sync(scheduled)
        await asyncio.wait_for(started.wait(), 10)
        task = service._tasks[scheduled]
        owner.cancel(scheduled)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), 2)
        assert stopped.is_set()
        assert owner.progress(scheduled).state == "cancelled"
        assert scheduled not in service._tasks
    finally:
        await service.close()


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
@pytest.mark.parametrize(("prefix", "expected"), [("reports", "/reports"), ("/", "")])
def test_cli_starts_after_server_setup_and_stops_on_shutdown(tmp_path, project, monkeypatch, prefix, expected):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("panel.config.authorize_callback", None)
    command = LumenServe(argparse.ArgumentParser())
    probe = AsyncMock()
    monkeypatch.setattr(PodmanLauncher, "check", probe)
    args = parse(project.path, "--prefix", prefix)
    loop = IOLoop.current()

    def serve(_args):
        probe.assert_not_awaited()
        # Hosted libraries are part of the full app, unlike the local --documents chat.
        route, = command.customize_applications(_args, {})
        assert re.fullmatch(route, "/data/metrics")
        command.customize_server(SimpleNamespace(io_loop=loop))
        probe.assert_awaited_once()
        assert not command._documents._scheduler.done()

    with (
        patch.object(Serve, "invoke", side_effect=serve),
        patch.object(Serve, "customize_server", lambda self, server: server),
        patch("lumen.flowdash.app.build_project_routes", wraps=build_project_routes) as build,
    ):
        command.invoke(args)
    assert build.call_args.kwargs["url_prefix"] == expected
    assert command._documents._scheduler.done()


@posix
@pytest.mark.parametrize("options", [
    ("--static-dirs", "assets=."), ("--reuse-sessions",), ("--warm",), ("--admin",), ("--session-history", "5"),
    ("--num-procs", "2"), ("--dev",), ("--num-threads", "2"), ("--rest-provider", "param"), ("--rest-session-info",),
    {"reuse_sessions": True}, {"admin": True}, {"session_history": 5}, {"autoreload": True},
    {"session_key_func": lambda request: "shared"}, {"nthreads": 2},
])
def test_cli_rejects_shared_document_state(tmp_path, project, monkeypatch, options):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("panel.config.authorize_callback", None)
    if isinstance(options, dict):
        for name, value in options.items():
            monkeypatch.setattr(pn.config, name, value)
        options = ()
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
async def test_failed_document_backfill_does_not_break_shutdown(service):
    async def fail():
        raise RuntimeError("Worker failed")

    service._backfill = asyncio.create_task(fail())
    await service.close()
    assert service._backfill.done()


@posix
async def test_failed_probe_never_starts_workers(service, monkeypatch):
    monkeypatch.setattr(PodmanLauncher, "check", AsyncMock(side_effect=DocumentError("containment_required", "offline")))
    with pytest.raises(DocumentError, match="offline"):
        await service.start()
    assert not service._tasks and service._scheduler is None
    await service.close()


def test_text_source_key_without_interactive_controls():
    source = TextEvidence('doc', 'version', 'extraction', 'text:2', 0, 9, 'Total: 42', 'Survey.txt')
    key = _answer('Summary [1]', Mock(citations=[source]))
    assert 'Sources' in key and r'section text\:2' in key and 'page' not in key


@posix
def test_library_filters_page_only_permitted_files(service):
    owner = service.session(app())
    key = owner.create_collection()
    private = publish(service, key, "private.pdf")
    for i in range(PAGE_SIZE + 1):
        publish(service, key, f"report-{i:02}.pdf")
    publish(service, key, "notes.txt")
    owner.set_policy(key, Policy(readers=frozenset({"bob"})))
    owner.set_policy(key, Policy(), document_id=private)
    reader = service.session(app("bob", False, ("staff",)))
    first = reader.library(selected=private)
    assert len(first.files) == PAGE_SIZE and first.matches == PAGE_SIZE + 2
    assert first.counts == {"Direct": PAGE_SIZE + 2}
    assert not first.roots and not first.scans and first.selected is None
    last = reader.library(collection=key, kind="pdf", name="REPORT", status="Direct", offset=PAGE_SIZE)
    assert [f.title for f in last.files] == [f"report-{PAGE_SIZE}.pdf"]
    assert not reader.library(status="Ready").matches
    assert not reader.library(name="private").matches
    owner.set_policy(key, Policy())
    assert not reader.library().collections


@posix
def test_folder_estimate_stays_within_the_root(service, tmp_path):
    root = tmp_path / CANARY
    (root / "results").mkdir()
    (root / "results/report.pdf").write_bytes(b"abc")
    (root / "results/other.pdf").write_bytes(b"other")
    (root / "report.pdf").write_bytes(b"not in results")
    (root / "outside").symlink_to(tmp_path)
    owner = service.session(app())
    assert owner.estimate(Folder("annual", "results", "r*.pdf, *.PDF")) == (1, 3, False)
    for choice in (Folder("unknown"), Folder("annual", "outside"), Folder("annual", "../"),
                   Folder("annual", str(tmp_path)), Folder("annual", patterns="../*")):
        with pytest.raises(DocumentError):
            owner.add_folder(choice)


@posix
def test_estimate_does_not_expose_a_mount_error(service, monkeypatch):
    owner = service.session(app())
    monkeypatch.setattr(LocalConnector, "_page", Mock(side_effect=OSError(CANARY)))
    with pytest.raises(DocumentError) as error:
        owner.estimate(Folder("annual"))
    assert error.value.code == "unavailable" and CANARY not in str(error.value)


@posix
@pytest.mark.parametrize("reason", ["deny_groups", "group_admin"])
def test_folder_requires_detached_sync_rights(service, project, reason):
    if reason == "deny_groups":
        config = project.raw("documents")
        project.set("documents", {**config, "access": {**config["access"], "deny_groups": ["other"]}})
    else:
        project.set("general", {"admins": []})
    owner = service.session(app())
    with pytest.raises(DocumentError):
        owner.add_folder(Folder("annual"))
    assert not owner.library().roots
    with service._store.transaction() as db:
        assert not db.execute("SELECT 1 FROM collections").fetchone()


@posix
async def test_double_click_connects_one_folder(service, monkeypatch):
    owner = service.session(app())
    monkeypatch.setattr(owner, "control", AsyncMock())
    view = DocumentsView(owner, None)
    view.root.options = ["annual"]
    view.root.value = "annual"
    await asyncio.gather(view._start(None), view._start(None))
    assert len(owner.library().scans) == 1
    owner.control.assert_awaited_once()


@posix
async def test_refresh_preserves_sync_errors_but_clears_unavailable_on_recovery(service, monkeypatch):
    owner = service.session(app())
    key = owner.add_folder(Folder("annual"))
    monkeypatch.setattr(owner, "control", AsyncMock(side_effect=OSError(CANARY)))
    doc = Document()
    ticks = asyncio.Queue()
    monkeypatch.setattr(doc, "add_next_tick_callback", ticks.put_nowait)
    view = DocumentsView(owner, None)
    with set_curdoc(doc):
        view.show()
        try:
            initial = await asyncio.wait_for(ticks.get(), 5)
            initial()
            await view._control(key, "sync", None)
            refresh = await asyncio.wait_for(ticks.get(), 5)
            refresh()
            assert view.message.object == "Cannot change this sync. Check the mount and your access."
            view._apply(view._generation, None)
            assert "Documents unavailable" in view.message.object
            view._apply(view._generation, owner.library())
            assert not view.message.object
        finally:
            view.stop()


@posix
async def test_library_page_follows_the_published_version(service):
    owner = service.session(app())
    key = owner.create_collection()
    index = PassageIndex(owner._store)
    doc = publish_pages(index, key, "First|Second").document_id
    assert owner.library(selected=doc, number=2).page.text == "Second"
    publish_pages(index, key, "Replacement")
    snapshot = owner.library(selected=doc, number=2)
    assert snapshot.page.text == "Replacement"
    assert owner.library(selected=doc, number=2**63).page.page == 1
    for number in (True, 0, -1, 1.5, "1"):
        with pytest.raises(DocumentError, match="positive"):
            owner.library(selected=doc, number=number)
    view = DocumentsView(owner, None)
    view.show(doc)
    try:
        view._turn(1)
        view._apply(view._generation, snapshot)
        assert view._number == 1
        assert view.detail.text.object == "Replacement"
    finally:
        view.stop()


@posix
@pytest.mark.parametrize("change", ["none", "policy", "version", "denied"])
def test_data_rechecks_the_publication_on_a_viewer_error(service, change):
    class Reader(pn.ui.Str):
        page = param.Integer(default=1)

        # A subclass takes part in pn.panel's dispatch until it is collected, where it
        # would render other tests' objects; None still lets the test construct it
        @classmethod
        def applies(cls, obj):
            return None

        def on_load_error(self, callback):
            self.report_error = callback

    owner = service.session(app())
    key = owner.create_collection()
    index = PassageIndex(owner._store)
    doc = publish_pages(index, key, "First|Second").document_id
    snapshot = owner.library(selected=doc)
    view = DocumentsView(owner, None)
    view.detail.update(snapshot.selected, snapshot.page, ("/content", Reader, None))
    reader = view.detail.preview.layout[-1]
    if change == "policy":
        owner.set_policy(key, Policy(assistant=True))
    elif change == "version":
        publish_pages(index, key, "Replacement")
    reader.report_error(403 if change == "denied" else None)
    assert reader.object is None
    if change == "none":
        assert view.detail.text.object == "First"
        assert not view.message.object
    else:
        assert view.detail.item is None
        assert "Documents unavailable" in view.message.object


@posix
async def test_manual_sync_controls_and_restart(service, project, tmp_path, monkeypatch):
    from lumen.documents.strategy import ReadPolicy

    monkeypatch.setattr(PodmanLauncher, "check", AsyncMock())
    monkeypatch.setattr("lumen.documents.sync.ReadPolicy", lambda: ReadPolicy(confirm_files=1))
    monkeypatch.setattr("lumen.flowdash.documents.ReadPolicy", lambda: ReadPolicy(confirm_files=1))
    started = asyncio.Event()
    order = []
    stream = LocalConnector.stream

    async def slow(self, item, limit):
        order.append(item.label)
        if len(order) == 1:
            started.set()
            await asyncio.Future()
        async for part in stream(self, item, limit):
            yield part

    async def validate(self, data):
        if data == b"B" and order.count("B.pdf") == 1:
            raise DocumentError("corrupt", CANARY)
        return 1

    async def read_page(self, data, doc, version, extraction, number):
        return page(Version(doc, version, extraction, self.profile), data.decode())

    monkeypatch.setattr(LocalConnector, "stream", slow)
    monkeypatch.setattr(PodmanLauncher, "validate", validate)
    monkeypatch.setattr(PodmanLauncher, "read_page", read_page)
    for label in "ABC":
        (tmp_path / CANARY / f"{label}.pdf").write_bytes(label.encode())
    owner = service.session(app())
    await service.start()
    try:
        folder = Folder("annual")
        assert owner.estimate(folder) == (3, 3, True)
        key = owner.add_folder(folder)
        await owner.control(key, "sync")
        await service._tasks[key]
        assert owner.library().scans[0].state == "paused" and not order
        reader = service.session(app("bob", False, ("staff",)))
        other_admin = service.session(app("carol"))
        for other in (reader, other_admin):
            snapshot = other.library(selected=owner.library().files[0].key)
            assert not snapshot.counts and not snapshot.scans and snapshot.selected is None
            for action in ("sync", "confirm", "pause", "resume", "cancel", "retry"):
                with pytest.raises(DocumentError):
                    await other.control(key, action)
        with pytest.raises(DocumentError):
            reader.estimate(folder)
        await owner.control(key, "confirm")
        await asyncio.wait_for(started.wait(), 5)
        selected = owner.library().files[2].key
        owner.library(selected=selected, boost=True)
        await owner.control(key, "pause")
        assert not service._due()[1]
        await owner.control(key, "resume")
        await service._tasks[key]
        assert order == ["A.pdf", "C.pdf", "A.pdf", "B.pdf"]
        snapshot = owner.library(selected=selected)
        assert snapshot.page.text == "C"
        assert snapshot.scans[0].errors == {"corrupt": 1}
        failed = other_admin.library(selected=owner.library(status="Failed").files[0].key)
        assert not failed.counts and not failed.scans and failed.selected is None
        assert snapshot.counts == {"Ready": 2, "Failed": 1}
        assert CANARY not in repr(snapshot)
    finally:
        await service.close()
    restarted = ProjectDocuments(project)
    await restarted.start()
    try:
        owner = restarted.session(app())
        await owner.control(key, "retry")
        await restarted._tasks[key]
        assert order[4:] == ["B.pdf"]
        assert owner.library().counts == {"Ready": 3}
    finally:
        await restarted.close()


@posix
async def test_resume_reserves_the_collection_before_mutating(service, scheduled, monkeypatch):
    monkeypatch.setattr(service, "_tick", asyncio.Event().wait)
    owner = service.session(app())
    job, _ = owner._job(scheduled)
    job._claim(None, False)
    job.pause()
    entered, release = threading.Event(), threading.Event()
    resume = SyncJob.resume

    def blocked(job):
        entered.set()
        assert release.wait(5)
        resume(job)

    monkeypatch.setattr(SyncJob, "resume", blocked)
    await service.start()
    service._slots = asyncio.Semaphore(0)
    try:
        pending = asyncio.create_task(owner.control(scheduled, "resume"))
        assert await asyncio.to_thread(entered.wait, 5)
        service._start_sync(scheduled, owner._rights.settings)
        release.set()
        await pending
        assert scheduled in service._tasks
        await service.session(app()).control(scheduled, "cancel")
        assert job.progress().state == "cancelled" and scheduled not in service._tasks
    finally:
        release.set()
        await service.close()


@posix
async def test_scheduled_folder_cancel_keeps_the_next_run(service, monkeypatch):
    monkeypatch.setattr(PodmanLauncher, "check", AsyncMock())
    monkeypatch.setattr(service, "_tick", asyncio.Event().wait)
    owner = service.session(app())
    await service.start()
    try:
        key = owner.add_folder(Folder("annual", seconds=3600))
        assert key in service._due()[1]
        await owner.control(key, "cancel")
        assert key not in service._due()[1]
        later = time.time() + 3601
        with patch("lumen.flowdash.documents.time", time=Mock(return_value=later)):
            assert key in service._due()[1]
        assert owner.library().scans[0].state == "cancelled"
    finally:
        await service.close()


@posix
async def test_progress_clock_only_runs_while_visible_and_busy(service, scheduled, monkeypatch):
    owner = service.session(app())
    doc = Document()
    view = DocumentsView(owner, lambda url: None)
    thread = threading.get_ident()
    observed = []
    library = owner.library

    def read(**query):
        assert threading.get_ident() != thread
        observed.append(query)
        return library(**query)

    monkeypatch.setattr(owner, "library", read)
    clock = Mock(wraps=asyncio.get_running_loop())
    clock.time.return_value = 10
    clock.call_at.side_effect = lambda when, callback: Mock(when=when, run=callback)
    ticks = []
    monkeypatch.setattr(doc, "add_next_tick_callback", ticks.append)

    async def advance(when):
        assert view._timer.when == when
        clock.time.return_value = when
        view._timer.run()
        await view._task
        ticks.pop()()

    with set_curdoc(doc), patch("lumen.flowdash.documents_ui.asyncio", wraps=asyncio) as api:
        api.get_running_loop.return_value = clock
        view.show()
        await advance(10)
        assert view._timer is None and len(observed) == 1
        service._tasks[scheduled] = asyncio.current_task()
        service._notify()
        await asyncio.sleep(0)
        await advance(10.5)
        card = view._cards[scheduled]
        assert "Starting" in card.heading.object
        assert [k for k, button in card.buttons.items() if button.visible] == ["cancel"]
        assert not card.buttons["cancel"].disabled
        service._tasks.clear()
        await advance(11)
        assert view._timer is None and view._cards[scheduled] is card
        view.stop()
        assert not owner.on_change and not view._watcher
        view.show()
        await advance(11.5)
        assert len(observed) == 4
        owner.close()
        assert not owner.on_change and not view._active and not view._watcher


@pytest.mark.parametrize(("size", "label"), [(10, "10 bytes"), (1024, "1.0 KiB"), (25 * 1024**3, "25.0 GiB")])
def test_folder_size(size, label):
    assert _bytes(size) == label


@posix
async def test_view_survives_read_errors_and_a_removed_callback(service, monkeypatch):
    owner = service.session(app())
    doc = Document()
    view = DocumentsView(owner, None)
    with set_curdoc(doc):
        view.show()
        view._leave(SimpleNamespace(old="/data/documents", new="/data/documents/"))
        assert view._active
        view._timer.cancel()
        monkeypatch.setattr(owner, "library", Mock(side_effect=RuntimeError("reader")))
        view._begin()
        with pytest.raises(RuntimeError, match="reader"):
            await view._task
        assert view._task is None
        view._tick = doc.add_next_tick_callback(lambda: None)
        doc.remove_next_tick_callback(view._tick)
        owner.close()
        assert not view._active and view._tick is None


@posix
@pytest.mark.parametrize("hidden", [False, True])
async def test_queued_replacement_does_not_need_the_mount(service, scheduled, tmp_path, monkeypatch, hidden):
    async def read_page(self, data, doc, version, extraction, number):
        return page(Version(doc, version, extraction, self.profile), "Previous report")

    owner = service.session(app())
    job, _ = owner._job(scheduled)
    monkeypatch.setattr(PodmanLauncher, "validate", AsyncMock(return_value=1))
    monkeypatch.setattr(PodmanLauncher, "read_page", read_page)
    assert (await job.run()).ready == 1
    original = owner.library().files[0]
    if hidden:
        with patch.object(job.connector, "stat", side_effect=PermissionError()):
            await job.run()
        assert not owner.list()
    (tmp_path / CANARY / "report.pdf").write_bytes(b"corrupt")
    monkeypatch.setattr(PodmanLauncher, "validate", AsyncMock(side_effect=DocumentError("corrupt", CANARY)))
    assert (await job.run()).failed == 1
    failed = owner.library()
    assert failed.counts == {"Failed": 1} and failed.files[0].title == "report.pdf"
    job.retry_failed()
    (tmp_path / CANARY).rename(tmp_path / "unmounted")
    queued = owner.library(selected=failed.files[0].key, boost=True)
    assert queued.counts == {"Indexing": 1}
    if hidden:
        assert queued.selected.version is queued.page is None
        assert owner.library(selected=original.key).selected is None
    else:
        assert queued.page.text == "Previous report" and queued.selected.version == original.version
    with service._store.transaction() as db:
        assert db.execute("SELECT priority FROM sync_work").fetchone()[0] == 1


@posix
async def test_failed_update_keeps_text_but_lost_access_hides_it(service, scheduled, tmp_path, monkeypatch):
    async def read_page(self, data, doc, version, extraction, number):
        return page(Version(doc, version, extraction, self.profile), "Previous report")

    monkeypatch.setattr(PodmanLauncher, "validate", AsyncMock(return_value=1))
    monkeypatch.setattr(PodmanLauncher, "read_page", read_page)
    monkeypatch.setattr(service, "_due", lambda: (None, ()))
    actor = app()
    owner = service.session(actor)
    await service.start()
    try:
        await owner.control(scheduled, "sync")
        await service._tasks[scheduled]
        original = owner.library().files[0]
        (tmp_path / CANARY / "report.pdf").write_bytes(b"not a PDF")
        monkeypatch.setattr(PodmanLauncher, "validate", AsyncMock(side_effect=DocumentError("bad", CANARY)))
        await owner.control(scheduled, "sync")
        await service._tasks[scheduled]
        snapshot = owner.library(selected=original.key)
        assert snapshot.selected.status == "Failed" and snapshot.selected.version == original.version
        assert snapshot.page.text == "Previous report"
        assert snapshot.scans[0].errors == {"failed": 1}
        actor.still_admin = lambda: False
        with pytest.raises(DocumentError):
            await owner.control(scheduled, "retry")
        with pytest.raises(DocumentError):
            owner.library(selected=original.key)
    finally:
        await service.close()


def test_closing_the_monitor_waits_for_a_query_in_flight():
    from lumen.flowdash.documents import _DocumentChat

    inside, release, events = threading.Event(), threading.Event(), []

    class Monitor:
        def execute(self, sql):
            inside.set()
            release.wait(5)
            events.append("query done")
            return SimpleNamespace(fetchone=lambda: (1,))

        def close(self):
            events.append("closed")

    chat = object.__new__(_DocumentChat)
    chat._monitor, chat._monitor_lock = Monitor(), threading.Lock()
    reader = threading.Thread(target=chat._data_version)
    reader.start()
    assert inside.wait(5)
    closer = threading.Thread(target=chat._close_monitor)
    closer.start()
    closer.join(0.2)
    assert closer.is_alive() and events == []
    release.set()
    reader.join(5)
    closer.join(5)
    assert events == ["query done", "closed"]


@pytest.fixture
def chat_page(tmp_path, monkeypatch, require_document_chat):
    """A signed-in page of a documents project with the private chat, in a Bokeh server session."""
    from bokeh.server.contexts import BokehSessionContext
    from bokeh.server.session import ServerSession
    from bokeh.util.token import generate_jwt_token
    from pydantic_ai.models.test import TestModel

    from lumen.flowdash.project import load_project

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pn.config, "authorize_callback", None)
    monkeypatch.setattr("panel_flowdash.app.resolve_identity", lambda *a, **kw: Identity("bob", oauth_user="bob"))
    monkeypatch.setattr("lumen.agent.local.resolve_model", lambda key: TestModel())
    path = tmp_path / "flowdash.yaml"
    path.write_text(yaml.safe_dump({
        "general": {"admins": ["auth:alice"]},
        "documents": {
            "project_id": "reports", "storage": str(tmp_path / "private"), "image": "a" * 64,
            "access": {"allow_users": ["alice", "bob"]}, "assistant_models": ["local:reports"],
        },
    }))
    routes, _ = build_project_routes(
        project=load_project(path), project_dir=tmp_path, agent_model="local:reports", db_path=tmp_path / "chat.db",
    )
    doc = Document()
    server_session = ServerSession("doc-session", doc, IOLoop.current(), generate_jwt_token("doc-session"))
    context = BokehSessionContext("doc-session", None, doc)
    context._set_session(server_session)
    context._request = SimpleNamespace(path="/", app_path="/", headers={}, cookies={}, arguments={})
    doc._session_context = lambda: context
    with set_curdoc(doc):
        app = routes["/"]()
    session = app.editor.context[DOCUMENT_SESSION]
    assert session.chat is app.document_chat
    assert doc.session_callbacks
    try:
        yield server_session, context, doc, app, session
    finally:
        app.editor.dispose()
        app.store.close()


@posix
@pytest.mark.parametrize("chat_fails", [False, True])
def test_a_destroyed_session_closes_its_document_chat_and_page(chat_page, chat_fails):
    server_session, context, doc, app, session = chat_page
    chat = session.chat
    turns = chat.turns
    closed = []
    session.on_close = lambda: closed.append(True)
    if chat_fails:
        chat._cleanup.callback(Mock(side_effect=RuntimeError("chat cleanup failed")))

    with patch.object(turns, "clear", wraps=turns.clear) as clear, \
            patch.object(session.tables, "close", wraps=session.tables.close) as close_tables:
        # Bokeh's order: destroy the session and its document, then run the document's destroy hooks.
        server_session.destroy()
        errors = []
        for hook in doc.session_destroyed_callbacks:
            try:
                hook(context)
            except RuntimeError as error:
                errors.append(str(error))

    assert errors == (["chat cleanup failed"] if chat_fails else [])

    close_tables.assert_called_once_with()
    clear.assert_called_with()
    assert closed == [True]
    assert session._closed and chat.session is None
    assert session.chat is session.on_close is session.on_change is session._app is None


@posix
def test_closing_a_live_document_chat_stops_its_refresh(chat_page):
    _, _, doc, app, session = chat_page
    def refreshes():
        return [cb for cb in doc.session_callbacks if getattr(cb, "period", None) == 2000]

    assert len(refreshes()) == 1
    session.close()
    assert refreshes() == []
    assert session.chat is None and app.document_chat.session is None
