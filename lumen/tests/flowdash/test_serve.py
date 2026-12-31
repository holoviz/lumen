import argparse
import gc
import json
import os
import re
import sqlite3
import sys
import traceback

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import bokeh.command.subcommands.serve as bokeh_serve
import panel as pn
import pytest

duckdb = pytest.importorskip("duckdb")

from bokeh.document import Document
from panel.command import Serve
from panel.io.resources import DEFAULT_TITLE
from panel.io.state import set_curdoc
from panel_agents import events as ev
from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps
from panel_flowdash.routing import trailing_slash_redirect
from panel_flowdash.ui.text import escape_markdown

from lumen.command.serve import LumenServe
from lumen.config import config
from lumen.flowdash import (
    DATA_ID, SOURCE_ALIASES_KEY, SOURCE_ID, TABLE_ID, bound_sources, documents,
    listed_tables,
)
from lumen.flowdash.app import (
    Project, build_project_routes, build_routes, data_path, resolve_sources,
    source_aliases, source_refs,
)
from lumen.flowdash.uploads import UPLOADS_KEY, Uploads, stored_name
from lumen.sources.base import FileSource
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.flowdash._serve import parse
from lumen.tests.flowdash.util import read_output

FIXTURES = Path(__file__).parent / "fixtures"


def output(ops, name, port):
    return read_output(ops, name, port)


@pytest.fixture(autouse=True)
def close_sources(monkeypatch):
    """
    Close the sources a test makes: DuckDB keeps ~90 threads per source until closed,
    and a dropped SQLAlchemy pool raises ResourceWarning from whichever test triggers gc.
    """
    made = []
    classes = [DuckDBSource]
    if find_spec("sqlalchemy"):
        from lumen.sources.sqlalchemy import SQLAlchemySource

        classes.append(SQLAlchemySource)

    for cls in classes:
        def tracked(self, *args, _init=cls.__init__, **kwargs):
            _init(self, *args, **kwargs)
            made.append(self)

        monkeypatch.setattr(cls, "__init__", tracked)
    yield
    monkeypatch.undo()
    for source in made:
        source.close()


@pytest.fixture
def csv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "sales.csv"
    path.write_text("category,amount\nA,10\nB,20\nA,5\n")
    return path


def assistant(app):
    """The agent the drawer's assistant runs."""
    return app.agent_session.runner.agent


def explorer(app):
    """The agent the Explore view asks."""
    return app.agent_session.explore_runner.agent


def lumen_tools(agent):
    return {tool for toolset in agent.toolsets for tool in getattr(toolset, "tools", {})}


def test_serve_gives_flowdash_routes_without_an_llm(csv):
    args = parse(str(csv), "--db-path", str(csv.parent / "dash.db"))
    command = LumenServe(argparse.ArgumentParser())
    original = bokeh_serve.build_single_handler_applications
    with patch.object(Serve, "invoke", return_value=True) as base_invoke:
        assert command.invoke(args) is True

    assert base_invoke.called
    assert args.files == []
    assert bokeh_serve.build_single_handler_applications is original
    assert "/" in command._flowdash_apps


def test_serve_serves_the_app_on_every_path_below_the_root(csv):
    # FlowDash reads the page from the URL: /asset/<id>, /data, /no-access, /invite/<id>.
    args = parse(str(csv), "--db-path", str(csv.parent / "dash.db"))
    command = LumenServe(argparse.ArgumentParser())
    with patch.object(Serve, "invoke", return_value=True):
        command.invoke(args)

    (route, app), = command.customize_applications(args, {}).items()
    assert app is command._flowdash_apps["/"]
    assert all(re.fullmatch(route, path) for path in ("", "/asset/abc", "/data/metrics", "/no-access"))
    patterns = [pattern[0] for pattern in command.customize_kwargs(args, {})["extra_patterns"]]
    assert trailing_slash_redirect()[0] in patterns
    tornado_app = object()
    with patch("panel_flowdash.routing.claim_components_endpoints") as claim:
        command.customize_server(SimpleNamespace(_tornado=tornado_app, address=None, port=None, show=None))
    claim.assert_called_once_with(tornado_app)


def test_project_directories_keep_data_and_state_separate(tmp_path, monkeypatch):
    """Two apps can serve the same relative file name without sharing files or session roots."""
    cwd = tmp_path / "host"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    original_root = config.root
    sessions = {}
    for name in ("east", "west"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "sales.csv").write_text(f"region\n{name}\n")
        routes, project = build_project_routes(["sales.csv"], project_dir=directory)
        project.set("uploads", {"enabled": True})
        assert (directory / "flowdash.yaml").is_file()
        sessions[directory] = Document()
        with set_curdoc(sessions[directory]):
            app = routes["/"]()
            assert Path(app.project_dir) == directory
            assert (directory / "dashboards.db").is_file()
            source = bound_sources(app.editor)["sales"]
            assert set(source.get_tables()) == {"sales", "sales_csv"}
            source.cache_dir = "cache"
            assert source.get("sales")["region"].tolist() == [name]
            assert source.root == directory
            assert not (directory / "cache").exists()
            files = FileSource(tables={"sales": "sales.csv"}, cache_dir="cache", use_dask=False)
            assert files.get("sales")["region"].tolist() == [name]
            assert any((directory / "cache").iterdir())
            uploads = project.context[UPLOADS_KEY]
            upload = uploads.add(b"x\n1\n", "extra.csv", app=app)
            assert (directory / "uploads" / upload.id / stored_name(upload)).is_file()

    for directory, doc in sessions.items():
        with set_curdoc(doc):
            assert config.root == str(directory)
    assert config.root == original_root
    assert not list(cwd.iterdir())


def test_relative_project_paths_survive_a_restart(csv):
    """Connected files and restored uploads use the app root even without a current document."""
    directory = csv.parent / "project"
    directory.mkdir()
    (directory / "sales.csv").write_text("amount\n42\n")
    (directory / "settings.yaml").write_text("uploads: {enabled: true}\n")
    options = dict(project_dir=str(directory), project="settings.yaml", db_path="custom.db", upload_dir="files")
    _, project = build_project_routes(**options)
    uploads = project.context[UPLOADS_KEY]
    admin = SimpleNamespace(still_admin=lambda: True)
    uploads.connect("sales.csv", app=admin, tables=["sales"])
    uploads.add(b"x\n1\n", "extra.csv", app=admin)
    assert (directory / "custom.db").is_file()
    assert (directory / "files" / "manifest.json").is_file()

    _, restored = build_project_routes(**options)
    sources = restored.context[UPLOADS_KEY].sources
    assert sources["sales"].get("sales")["amount"].tolist() == [42]
    assert sources["sales"].root == sources["extra"].root == directory


@pytest.mark.parametrize("db_path", [":memory:", Path(":memory:")])
def test_memory_dashboard_store_creates_no_file(tmp_path, db_path):
    build_project_routes(project_dir=tmp_path, db_path=db_path)
    assert not (tmp_path / ":memory:").exists()
    assert not (tmp_path / "dashboards.db").exists()


def test_relative_project_file_keeps_its_save_location(csv, monkeypatch):
    directory = csv.parent / "project"
    directory.mkdir()
    settings = directory / "flowdash.yaml"
    settings.write_text("uploads: {enabled: false}\n")
    _, project = build_project_routes(project="project/flowdash.yaml")
    monkeypatch.chdir(directory)
    project.set("uploads", {"enabled": True})
    assert "true" in settings.read_text()


@pytest.mark.parametrize("root", ["project", Path("project")])
def test_relative_source_and_upload_roots_survive_chdir(csv, monkeypatch, root):
    directory = csv.parent / "project"
    directory.mkdir()
    csv.rename(directory / csv.name)
    (source,) = resolve_sources([csv.name], project_dir=root)
    uploads = Uploads("uploads", {}, project_dir=root)
    monkeypatch.chdir(directory)
    assert uploads.directory == directory / "uploads"
    assert uploads.project_dir == source.root == directory
    assert source.get("sales")["amount"].sum() == 35


@pytest.mark.parametrize("custom_root", [False, True])
def test_restored_handlers_default_to_the_project_root(csv, custom_root):
    """A handler can choose its own root even when uploads are restored outside a session."""
    directory = csv.parent / "project"
    directory.mkdir()
    (directory / "flowdash.yaml").write_text("uploads: {enabled: true}\n")

    def read_notes(context, file, alias, filename):
        params = {"root": csv.parent / "custom"} if custom_root else {}
        return DuckDBSource(uri=":memory:", tables={alias: "SELECT 1 AS x"}, **params)

    options = dict(project_dir=directory, upload_handlers={"notes": read_notes})
    _, project = build_project_routes(**options)
    uploads = project.context[UPLOADS_KEY]
    uploads.add(b"x", "data.notes", app=SimpleNamespace(still_admin=lambda: True))
    _, restored = build_project_routes(**options)
    source = restored.context[UPLOADS_KEY].sources["data"]
    assert source.root == (csv.parent / "custom" if custom_root else directory)
    # The handler's default must not leak into unrelated sources.
    assert DuckDBSource(uri=":memory:", root=None).root == Path(config.root)


def test_resolving_data_preserves_host_sources_and_skips_the_default_root(csv):
    host = DuckDBSource(uri=":memory:", root=csv.parent / "host")
    with patch.object(type(config), "root", new_callable=PropertyMock, side_effect=AssertionError):
        existing, built = resolve_sources([host, Path(csv.name)], project_dir=csv.parent)
    assert existing is host and existing.root == csv.parent / "host"
    assert built.root == csv.parent


@pytest.mark.parametrize("scheme", ["duckdb", "sqlite"])
def test_relative_database_paths_are_project_local(tmp_path, monkeypatch, scheme):
    if scheme == "sqlite":
        pytest.importorskip("sqlalchemy")
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "project"
    directory.mkdir()
    connect = sqlite3.connect if scheme == "sqlite" else duckdb.connect
    connection = connect(str(directory / "sales.db"))
    connection.execute("CREATE TABLE orders (amount INTEGER)")
    connection.close()
    db, memory = resolve_sources([f"{scheme}:///sales.db", f"{scheme}:///:memory:"], project_dir=directory)
    assert db.get_tables() == ["orders"]
    assert memory.get_tables() == []
    assert not (tmp_path / "sales.db").exists()


@pytest.mark.filterwarnings("ignore:Selection of the SingletonThreadPool pool class based on.*:DeprecationWarning")
@pytest.mark.parametrize("url", [
    "sqlite:///file:memdb?mode=memory&cache=shared&uri=true",
    "sqlite:///file::memory:?cache=shared&uri=true",
])
def test_sqlite_memory_uris_never_create_files(tmp_path, url):
    pytest.importorskip("sqlalchemy")
    (source,) = resolve_sources([url], project_dir=tmp_path)
    assert source.get_tables() == []
    assert not list(tmp_path.iterdir())
    assert source.url == url


def test_sqlite_file_uri_opens_the_project_database_read_only(tmp_path):
    pytest.importorskip("sqlalchemy")
    path = tmp_path / "sales.db"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE orders (amount INTEGER)")
    connection.close()
    url = "sqlite:///file:sales.db?mode=ro&uri=true"
    (source,) = resolve_sources([url], project_dir=tmp_path)
    assert source.get_tables() == ["orders"]
    assert source.url == f"sqlite:///file:{path.as_posix()}?mode=ro&uri=true"
    assert data_path(source.url, tmp_path) == source.url


def test_empty_duckdb_url_does_not_open_the_project_directory(tmp_path):
    (source,) = resolve_sources(["duckdb:///"], project_dir=tmp_path)
    assert source.get_tables() == []


@pytest.mark.parametrize(("filename", "aliases"), [
    ("sales.csv", {"sales_csv"}),
    ("data/2026/sales.csv", {"sales_csv", "2026_sales_csv", "data_2026_sales_csv"}),
])
def test_serve_keeps_data_and_dashboard_paths_relative_to_the_caller(csv, filename, aliases):
    """An explicit project elsewhere does not move the CLI's data or dashboards.db."""
    directory = csv.parent / "project"
    directory.mkdir()
    (directory / "flowdash.yaml").write_text(METRICS)
    data = Path(filename)
    if data.parent != Path("."):
        data.parent.mkdir(parents=True)
        csv.rename(data)
    routes, calls = recording_routes()
    with (
        config.param.update(_root=str(directory)),
        patch.object(Serve, "invoke", return_value=True),
        patch("lumen.flowdash.app.build_project_routes", side_effect=routes),
    ):
        LumenServe(argparse.ArgumentParser()).invoke(parse(str(data), "--project", "project/flowdash.yaml"))
    ((args, _, served),) = calls
    assert args[0] == [str(csv.parent / data)]
    with set_curdoc(Document()):
        app = served["/"]()
        assert config.root == str(directory)
        source = bound_sources(app.editor)["sales"]
        assert source.get("sales")["amount"].sum() == 35
        assert set(source.get_tables()) == {"sales", *aliases}
    assert (csv.parent / "dashboards.db").is_file()
    assert not (directory / "dashboards.db").exists()


def test_the_flowdash_flag_is_still_accepted(csv):
    args = parse(str(csv), "--flowdash", "--db-path", str(csv.parent / "dash.db"))
    command = LumenServe(argparse.ArgumentParser())
    # pytest.warns re-raises unrelated warnings, including those for other tests' garbage.
    gc.collect()
    with patch.object(Serve, "invoke", return_value=True), pytest.warns(FutureWarning, match="--flowdash is no longer needed"):
        assert command.invoke(args) is True
    assert "/" in command._flowdash_apps


def recording_routes():
    """A ``build_routes`` that keeps the calls and routes it built, to patch into the command."""
    calls = []

    def routes(*args, **kwargs):
        result = build_project_routes(*args, **kwargs)
        calls.append((args, kwargs, result[0]))
        return result

    return routes, calls


@pytest.mark.parametrize("with_data", [True, False])
def test_a_yaml_path_is_served_as_the_project_file(csv, with_data):
    project = csv.parent / "flowdash.yaml"
    project.write_text("theme:\n  title: Sales\n")
    argv = [str(project), *([str(csv)] if with_data else [])]
    routes, calls = recording_routes()
    with patch.object(Serve, "invoke", return_value=True), \
         patch("lumen.flowdash.app.build_project_routes", side_effect=routes):
        LumenServe(argparse.ArgumentParser()).invoke(parse(*argv, "--db-path", str(csv.parent / "dash.db")))
    ((args, kwargs, served),) = calls
    assert args[0] == ([str(csv)] if with_data else [])
    assert Path(kwargs["project"]) == project
    assert served_title(served["/"]()) == "Sales"


def test_a_yaml_path_naming_an_admin_shows_no_admin_link(csv, capsys, admin_link_shown):
    project = csv.parent / "flowdash.yaml"
    project.write_text("general:\n  admins: [alice]\n")
    invoke_serve(str(project), "--port", "5123")
    assert "admin#token=" not in capsys.readouterr().out


@pytest.mark.parametrize("argv, error", [
    (["a.yaml", "b.yml"], "Serve one project file"),
    (["a.yaml", "--project", "b.yaml"], "Serve one project file"),
    (["--project", "a.yaml", "--project", "b.yaml"], "Serve one project file"),
    (["--project=a.yaml", "--project=b.yaml"], "Serve one project file"),
    (["missing.yaml"], "The project file missing.yaml does not exist"),
])
def test_project_files_are_checked(csv, argv, error):
    for name in ("a.yaml", "b.yaml", "b.yml"):
        (csv.parent / name).write_text("theme:\n  title: Sales\n")
    with patch("lumen.flowdash.app.build_project_routes") as routes, pytest.raises(ValueError, match=error):
        LumenServe(argparse.ArgumentParser()).invoke(parse(*argv))
    assert not routes.called


CLASSIC_SPEC = """\
sources:
  penguins:
    type: file
    tables: {penguins: penguins.csv}
layouts:
  - title: Penguins
    source: penguins
    views: []
"""


@pytest.mark.parametrize("given", [True, False])
def test_a_classic_dashboard_spec_is_refused(csv, admin_link_shown, given):
    from panel_flowdash.admin import access

    spec = csv.parent / ("penguins.yaml" if given else "flowdash.yaml")
    spec.write_text(CLASSIC_SPEC)
    argv = [str(spec)] if given else [str(csv)]
    with patch.object(Serve, "invoke", return_value=True) as base_invoke, \
         pytest.raises(ValueError, match="Lumen 1.x dashboard specification"):
        LumenServe(argparse.ArgumentParser()).invoke(parse(*argv))
    assert not base_invoke.called
    assert access._TOKEN is None


def test_the_working_directorys_project_file_is_read_strictly(csv, admin_link_shown):
    from panel_flowdash.admin import access

    (csv.parent / "data").mkdir()
    data = csv.rename(csv.parent / "data" / "sales.csv")
    (csv.parent / "flowdash.yaml").write_text("general:\n  admins: [alice\n")
    for argv in ([str(data)], []):
        with patch.object(Serve, "invoke", return_value=True) as base_invoke, pytest.raises(ValueError):
            LumenServe(argparse.ArgumentParser()).invoke(parse(*argv))
        assert not base_invoke.called
        assert access._TOKEN is None


def test_build_project_routes_refuses_a_project_file_it_cannot_read_by_default(csv):
    from lumen.flowdash.app import build_project_routes

    (csv.parent / "flowdash.yaml").write_text("general:\n  admins: [alice\n")
    with pytest.raises(ValueError):
        build_project_routes([str(csv)])


def _no_token_or_server(csv, admin_link_shown, *argv):
    from panel_flowdash.admin import access

    with patch.object(Serve, "invoke", return_value=True) as base_invoke, \
         patch("lumen.flowdash.app.build_project_routes") as routes, pytest.raises(ValueError):
        LumenServe(argparse.ArgumentParser()).invoke(parse(*argv))
    assert not base_invoke.called
    assert not routes.called
    assert access._TOKEN is None


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs permissions")
def test_an_inaccessible_working_project_file_stops_the_server(csv, admin_link_shown, tmp_path):
    (tmp_path / "data").mkdir()
    data = csv.rename(tmp_path / "data" / "sales.csv")
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / "real.yaml").write_text("general:\n  admins: [alice]\n")
    (tmp_path / "flowdash.yaml").symlink_to(hidden / "real.yaml")
    hidden.chmod(0)
    try:
        _no_token_or_server(csv, admin_link_shown, str(data))
    finally:
        hidden.chmod(0o700)


def test_a_dangling_project_file_stops_the_server(csv, admin_link_shown, tmp_path):
    (tmp_path / "data").mkdir()
    data = csv.rename(tmp_path / "data" / "sales.csv")
    (tmp_path / "flowdash.yaml").symlink_to(tmp_path / "missing.yaml")
    _no_token_or_server(csv, admin_link_shown, str(data))
    (tmp_path / "data" / "flowdash.yaml").symlink_to(tmp_path / "missing.yaml")
    _no_token_or_server(csv, admin_link_shown, str(data))


def test_a_project_file_that_is_not_a_regular_file_stops_the_server(csv, admin_link_shown, tmp_path):
    (tmp_path / "flowdash.yaml").mkdir()
    _no_token_or_server(csv, admin_link_shown, str(csv))


def _late_project_stops_the_server(*argv):
    from panel_flowdash.admin import access

    with patch.object(Serve, "invoke", return_value=True) as base_invoke, \
         patch("panel_flowdash.admin.admin_token") as token, pytest.raises(ValueError):
        LumenServe(argparse.ArgumentParser()).invoke(parse(*argv))
    assert not base_invoke.called
    assert not token.called
    assert access._TOKEN is None


def test_a_project_file_written_by_an_analysis_import_stops_the_server(csv, admin_link_shown):
    module = csv.parent / "writes_project.py"
    module.write_text(
        "from pathlib import Path\n\n"
        "from lumen.analysis import Analysis\n\n"
        "Path('flowdash.yaml').write_text('general:\\n  admins: [alice\\n')\n\n\n"
        "class Late(Analysis):\n    pass\n"
    )
    try:
        _late_project_stops_the_server(str(csv), "--analysis", str(module))
    finally:
        sys.modules.pop("writes_project", None)


def test_a_project_file_written_while_sources_resolve_stops_the_server(csv, admin_link_shown):
    from lumen.flowdash import app

    def resolve(data, **kwargs):
        (csv.parent / "flowdash.yaml").write_text("general:\n  admins: [alice\n")
        return resolve_sources(data, **kwargs)

    with patch.object(app, "resolve_sources", side_effect=resolve):
        _late_project_stops_the_server(str(csv))


def test_a_broken_working_project_file_is_served_empty_when_not_strict(csv, caplog):
    (csv.parent / "flowdash.yaml").write_text("general:\n  admins: [alice\n")
    _, project = build_project_routes([str(csv)], strict_project=False)
    assert project.get("general") is None
    assert "Not reading the project file" in caplog.text


def test_the_admin_decision_reads_the_project_the_routes_were_built_from(csv, capsys, admin_link_shown):
    project = csv.parent / "flowdash.yaml"
    project.write_text("general:\n  admins: [alice]\n")

    def routes(*args, **kwargs):
        result = build_project_routes(*args, **kwargs)
        project.write_text("theme:\n  title: Sales\n")
        return result

    with patch("lumen.flowdash.app.build_project_routes", side_effect=routes):
        invoke_serve(str(csv), "--port", "5123")
    assert "admin#token=" not in capsys.readouterr().out


def test_the_working_directorys_project_file_applies(csv, capsys, admin_link_shown):
    (csv.parent / "data").mkdir()
    data = csv.rename(csv.parent / "data" / "sales.csv")
    (csv.parent / "flowdash.yaml").write_text("general:\n  admins: [alice]\ntheme:\n  title: Sales\n")
    routes, calls = recording_routes()
    with patch("lumen.flowdash.app.build_project_routes", side_effect=routes):
        invoke_serve(str(data), "--port", "5123")
    assert "admin#token=" not in capsys.readouterr().out
    ((_, _, served),) = calls
    assert served_title(served["/"]()) == "Sales"


def test_without_a_project_file_the_app_starts_with_an_admin_link(csv, capsys, admin_link_shown):
    invoke_serve("--port", "5123")
    assert "    http://localhost:5123/admin#token=" in capsys.readouterr().out


SECRET = "sk-secret-sentinel"


@pytest.mark.parametrize("argv", [
    ["--api-key", SECRET],
    [f"--api-key={SECRET}"],
    ["--provider", "openai", "--api-key", SECRET],
    ["--provider-endpoint", f"https://{SECRET}.example.com", "--model-kwargs", f'{{"key": "{SECRET}"}}'],
    ["--flowdash", "--api-key", SECRET],
])
def test_retired_explorer_options_are_refused_without_their_values(csv, monkeypatch, capsys, argv):
    from lumen import command

    monkeypatch.setattr(sys, "argv", ["lumen", "serve", str(csv), *argv])
    with patch.object(Serve, "invoke", return_value=True) as base_invoke, pytest.raises(SystemExit) as exit:
        command.main()
    assert exit.value.code == 2
    assert not base_invoke.called
    out, err = capsys.readouterr()
    assert SECRET not in out and SECRET not in err
    assert "--agent-model" in err
    assert "--api-key" in err or "--provider-endpoint" in err


@pytest.mark.parametrize("argv", [["--apikey", SECRET], [f"--apikey={SECRET}"]])
def test_unrecognized_options_are_reported_without_their_values(csv, monkeypatch, capsys, argv):
    from lumen import command

    monkeypatch.setattr(sys, "argv", ["lumen", "serve", str(csv), *argv])
    with patch.object(Serve, "invoke", return_value=True), pytest.raises(SystemExit) as exit:
        command.main()
    assert exit.value.code == 2
    err = capsys.readouterr().err
    assert SECRET not in err
    assert "unrecognized arguments: --apikey" in err


def test_serve_help_describes_data_and_project_files(capsys):
    from lumen import command

    with pytest.raises(SystemExit):
        command.main(["lumen", "serve", "--help"])
    out = capsys.readouterr().out
    assert "DATA-OR-PROJECT" in out
    assert "DIRECTORY-OR-SCRIPT" not in out
    assert "--flowdash" not in out
    assert "--subpaths" not in out
    assert "--documents DIR" in out


@pytest.fixture
def document_dir(tmp_path, monkeypatch):
    # Project routes can install a process-wide authorization callback.
    monkeypatch.setattr(pn.config, "authorize_callback", None)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("options", [
    ["--address", "0.0.0.0"], ["--address", "::"], ["--num-procs", "2"], ["--num-procs", "0"],
    ["--use-xheaders"], ["--allow-websocket-origin", "*"], ["--basic-auth", "users.json"],
    ["--oauth-provider", "github"], ["--auth-module", "proxy.py"], ["--reuse-sessions"],
    ["--static-dirs", "public=reports"], ["--admin"], ["--session-history", "1"], ["--dev"],
    ["--db-path", "shared.db"], ["--upload-dir", "uploads"], ["--analysis", "analytics"],
    ["--project", "shared.yaml"], ["sales.csv"],
])
def test_documents_requires_a_dedicated_loopback_server(document_dir, options):
    with patch.object(Serve, "invoke") as serve, pytest.raises(ValueError, match="dedicated single-user loopback"):
        LumenServe(argparse.ArgumentParser()).invoke(parse("--documents", ".", "--agent-model", "test", *options))
    serve.assert_not_called()


@pytest.mark.parametrize("options", [
    [], ["--agent-model", "first,second"], ["--agent-model", "first", "--agent-model", "second"],
    ["--agent-model", "test", "--documents", "second"],
])
def test_documents_needs_one_folder_and_model(document_dir, options):
    with pytest.raises(ValueError, match="Give one --documents folder and one --agent-model"):
        invoke_serve("--documents", ".", *options)


def test_documents_rejects_project(document_dir):
    (document_dir / "flowdash.yaml").write_text("ai: {}")
    with pytest.raises(ValueError, match="outside a FlowDash project"):
        invoke_serve("--documents", ".", "--agent-model", "test")


def test_documents_stops_if_project_cannot_be_checked(document_dir, monkeypatch):
    lstat = os.lstat

    def check(path, *args, **kwargs):
        if path == Path("flowdash.yaml"):
            raise PermissionError
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", check)
    with pytest.raises(ValueError, match="cannot be examined"):
        invoke_serve("--documents", ".", "--agent-model", "test")


@pytest.mark.parametrize("setting", [
    "BOKEH_ALLOW_WS_ORIGIN", "PANEL_OAUTH_PROVIDER", "BOKEH_AUTH_MODULE", "BOKEH_SSL_CERTFILE",
    "BOKEH_SSL_KEYFILE", "BOKEH_SIGN_SESSIONS", "PANEL_NUM_THREADS",
])
def test_documents_rejects_shared_server_environment(document_dir, setting, monkeypatch):
    monkeypatch.setenv(setting, "1")
    with pytest.raises(ValueError, match="loopback"):
        invoke_serve("--documents", ".", "--agent-model", "test")


@pytest.mark.parametrize("setting", ["authorize_callback", "autoreload", "session_key_func"])
def test_documents_rejects_shared_panel_config(document_dir, setting, monkeypatch):
    monkeypatch.setattr(pn.config, setting, True if setting == "autoreload" else lambda request: True)
    with pytest.raises(ValueError, match="loopback"):
        invoke_serve("--documents", ".", "--agent-model", "test")


def test_documents_missing_extra_before_server_start(document_dir):
    with patch("lumen.flowdash.documents.find_spec", return_value=None), pytest.raises(ValueError, match=r"lumen\[docs\]"):
        invoke_serve("--documents", ".", "--agent-model", "test")


@pytest.mark.skipif(os.name != "posix", reason="Local PDF folders require POSIX")
def test_documents_does_not_open_a_project_or_print_a_link(document_dir, capsys, admin_link_shown):
    pytest.importorskip("pypdfium2")
    pytest.importorskip("pypdf")
    command = invoke_serve("--documents", ".", "--agent-model", "test", "--port", "5123")
    assert list(command._flowdash_apps) == ["/"]
    assert "/admin" not in capsys.readouterr().out
    assert not list(document_dir.iterdir())
    missing = "private-path"
    with pytest.raises(ValueError, match="readable local directory") as error:
        invoke_serve("--documents", missing, "--agent-model", "test")
    assert missing not in "".join(traceback.format_exception(error.value))


@pytest.mark.skipif(os.name != "posix", reason="Local PDF folders require POSIX")
def test_documents_serves_only_the_root(document_dir):
    pytest.importorskip("pypdfium2")
    pytest.importorskip("pypdf")
    command = LumenServe(argparse.ArgumentParser())
    args = parse("--documents", ".", "--agent-model", "test")
    with patch.object(Serve, "invoke", return_value=True):
        command.invoke(args)

    assert list(command.customize_applications(args, {})) == ["/"]
    assert args.subpaths is None
    with patch.object(Serve, "customize_kwargs", lambda self, args, kwargs: {**kwargs, "extra_patterns": []}):
        assert command.customize_kwargs(args, {})["extra_patterns"] == []
    with patch("panel_flowdash.routing.claim_components_endpoints") as claim:
        command.customize_server(SimpleNamespace(_tornado=object(), address=args.address, port=args.port, show=None))
    claim.assert_not_called()


@pytest.mark.parametrize("headers", [
    {}, {"Host": "example.org"}, {"Host": "localhost:evil"}, {"Host": "127.0.0.1:65536"},
    {"Host": "localhost:5006", "Via": "1.1 proxy"},
])
def test_document_page_requires_direct_loopback_host(monkeypatch, headers):
    monkeypatch.setattr(type(pn.state), "headers", headers)
    page = documents._document_page(".", "test")
    assert isinstance(page, pn.ui.Alert)
    assert page.severity == "error"


def test_document_setup_failure_closes_folder(monkeypatch):
    monkeypatch.setattr(type(pn.state), "headers", {"Host": "localhost"})
    monkeypatch.setattr(pn.state, "on_session_destroyed", lambda callback: None)
    with (
        patch.object(documents, "lumen_explore_agent"),
        patch.object(documents.DocumentLibrary, "from_folder") as open_folder,
        patch("lumen.agent.documents.DocumentAccess", side_effect=RuntimeError("setup failed")),
    ):
        page = documents._document_page(".", "test")
        enable, = page.main[0].select(pn.ui.Button)
        with pytest.raises(RuntimeError, match="setup failed"):
            enable.clicks += 1
        open_folder.return_value.close.assert_called_once_with()


def test_document_source_key_keeps_each_title_and_quote_on_one_line():
    citation = SimpleNamespace(
        title="Results\n    [final].pdf", page=8, quote="  Net growth\r\n\r\n    was *28* percent.", ocr_confidence=None,
    )
    answer = documents._answer("Growth [1]", SimpleNamespace(citations=[citation]))
    assert answer.split("\n\n") == [
        r"Growth \[1\]", "**Sources**", r"\[1\] Results \[final\]\.pdf, page 8", r"“Net growth was \*28\* percent\.”",
    ]


async def test_local_document_chat_sends_no_request_on_a_closed_library():
    from panel_flowdash import MemoryAssetStore
    from panel_flowdash.asset_store import CHAT_KIND
    from panel_flowdash.home import set_chat_scope
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    from lumen.agent.documents import STALE, DocumentAccess
    from lumen.documents import DocumentLibrary
    from lumen.documents.library import Repository
    from lumen.flowdash.app import lumen_explore_agent

    requests = []

    def respond(messages, info):
        requests.append(messages)
        return ModelResponse([TextPart("Answer")])

    async def stream(messages, info):
        requests.append(messages)
        yield "Answer"

    agent = lumen_explore_agent(FunctionModel(respond, stream_function=stream), documents=True)
    # A repository rather than a folder, which needs POSIX.
    repository = Mock(spec=Repository)
    library = DocumentLibrary(repository)
    store = MemoryAssetStore()
    chat = store.create_asset("local", "Ask about local PDFs", kind=CHAT_KIND)
    set_chat_scope(chat, [documents._FOLDER])
    editor = FlowDash(user="local", store=store, dashboard=chat, history=False)
    runner = documents._DocumentRunner(editor, agent, DocumentAccess(library, agent.model, allowed=True))
    finish = runner.state.finish = Mock(wraps=runner.state.finish)
    try:
        library.close()
        await runner.run("What is the final value?")
    finally:
        runner.close()
    assert requests == []
    assert repository.method_calls == []
    finish.assert_called_once_with(STALE)


def test_document_steps_remain_distinct_when_provider_reuses_ids():
    state = documents._DocumentState()
    state.start(SimpleNamespace(run_id="run", outcomes={}, outcome_reasons={}), "Question")
    for tool in ("list_documents", "read_passage", "quote_passage"):
        state.apply(ev.ToolCallStart(run_id="run", tool_call_id="call_0", tool_name=tool))
        state.apply(ev.ToolCallResult(run_id="run", tool_call_id="call_0"))
    assert len(state.tool_calls) == 3
    assert "call_0" not in state.tool_calls


def test_failed_document_step_shows_readable_reason_never_none():
    from panel_flowdash.agent.steps import mark_refusals
    from panel_flowdash.ui.chat_steps import step_data

    state = documents._DocumentState()
    mark_refusals(state)
    turn = SimpleNamespace(
        run_id="run",
        outcomes={"c1": "error", "c2": "ok", "c3": "error"},
        outcome_reasons={"c1": "The quote was outside the passage that was read."},
    )
    state.start(turn, "Question")

    # Failed quote check with a known fixed reason, then a successful retry.
    state.apply(ev.ToolCallStart(run_id="run", tool_call_id="c1", tool_name="quote_passage"))
    state.apply(ev.ToolCallResult(run_id="run", tool_call_id="c1", content={"secret": "CANARY"}))
    state.apply(ev.ToolCallStart(run_id="run", tool_call_id="c2", tool_name="quote_passage"))
    state.apply(ev.ToolCallResult(run_id="run", tool_call_id="c2"))

    # Failed quote check from an exception / unknown error (no allowlisted reason).
    state.apply(ev.ToolCallStart(run_id="run", tool_call_id="c3", tool_name="quote_passage"))
    state.apply(ev.ToolCallResult(run_id="run", tool_call_id="c3", content="CANARY raw error", is_error=True))

    first, second, third = state.tool_calls.values()
    assert first.status == "failed"
    assert "The quote was outside the passage that was read." in first.error
    assert "Retried in a later step, which succeeded." in first.error
    assert "None" not in first.error and "CANARY" not in first.error
    assert second.status == "success"
    assert third.status == "failed"
    assert third.error == ""
    assert "error" not in step_data(third)
    assert "None" not in repr(step_data(third)) and "CANARY" not in repr(step_data(third))


def test_served_app_offers_lumen_nodes_over_the_data(csv):
    routes = build_routes([csv.name], db_path=csv.parent / "dash.db")
    app = routes["/"]()
    editor = app.editor

    assert type(editor) is FlowDash
    assert app.agent_session is None
    assert SOURCE_ID not in app.agent_sensitive_components
    (source,) = bound_sources(editor).values()
    assert list(bound_sources(editor)) == ["sales"]
    (table,) = listed_tables(source)

    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "sales"}, name="data")
    ops.add_node(TABLE_ID, {"table": table, "limit": 2}, name="sales")
    ops.connect("data.source", "sales.source")
    ops.add_node(DATA_ID, {}, name="rows")
    ops.connect("sales.pipeline", "rows.pipeline")
    assert len(editor.graph.get_state(ops.instance_id("rows")).data) == 2


def test_agent_model_gives_the_app_lumens_agent(csv):
    pytest.importorskip("pydantic_ai")
    routes = build_routes([str(csv)], db_path=csv.parent / "dash.db", agent_model="test")
    agent = assistant(routes["/"]())

    tools = {tool for toolset in agent.toolsets for tool in getattr(toolset, "tools", {})}
    assert {"list_tables", "add_sql", "add_chart"} <= tools


def _tool_names(toolset) -> set[str]:
    # FlowDash may wrap the toolset it runs (to guard what its tools place), so look through wrappers.
    names = set(getattr(toolset, "tools", None) or {})
    for child in getattr(toolset, "toolsets", None) or ():
        names |= _tool_names(child)
    if (wrapped := getattr(toolset, "wrapped", None)) is not None:
        names |= _tool_names(wrapped)
    return names


def test_agent_toolsets_reach_lumens_assistant_and_explore_agent(csv):
    pytest.importorskip("pydantic_ai")
    from panel_flowdash.agent import AgentTools
    from pydantic_ai import FunctionToolset

    def count_cells() -> str:
        """Count the cells."""
        return "42"

    tools = AgentTools(FunctionToolset([count_cells]), instructions="Cells are rows.")
    routes = build_routes(
        [str(csv)], db_path=csv.parent / "dash.db", agent_model="test", agent_toolsets=[tools],
    )
    session = routes["/"]().agent_session
    for runner in session.runners:
        (toolset,) = session.extensions.for_run(runner.deps.profile, runner.agent)
        assert _tool_names(toolset) == {"count_cells"}


def test_agent_model_gives_get_report_lumens_context(csv):
    pytest.importorskip("pydantic_ai")
    from lumen.agent.report import report_context

    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", agent_model="test")["/"]()

    ops = DashboardOps(app.editor)
    assert app.agent_report_context(ops) == report_context(ops)


def test_repeated_agent_model_flags_reach_the_app(csv):
    args = parse(
        str(csv), "--db-path", str(csv.parent / "dash.db"),
        "--agent-model", "test=Test", "--agent-model", "openai:gpt-6-luna=Luna",
    )
    with patch.object(Serve, "invoke", return_value=True), \
         patch("lumen.flowdash.app.build_project_routes", return_value=({}, Project())) as routes:
        LumenServe(argparse.ArgumentParser()).invoke(args)

    assert routes.call_args.kwargs["agent_model"] == ["test=Test", "openai:gpt-6-luna=Luna"]


def test_one_agent_model_is_named_without_a_picker(csv):
    pytest.importorskip("pydantic_ai")
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", agent_model=["test=Test"])["/"]()
    drawer = app.agent_session.drawer
    menu = drawer.chat.model_picker._menu

    assert assistant(app).model.model_name == "test"
    assert app.agent_model == "test"
    assert [(m["id"], m["label"]) for m in app.agent_models] == [("test", "Test")]
    assert [(option["id"], option["label"]) for option in menu.options] == [("test", "Test")]
    assert "remember_model" not in drawer.chat_params


def test_several_agent_models_offer_a_picker(csv):
    pytest.importorskip("pydantic_ai")
    routes = build_routes(
        [str(csv)], db_path=csv.parent / "dash.db", agent_model=["test=Test", "openai:gpt-6-luna=Luna"],
    )
    app = routes["/"]()
    chat_params = app.agent_session.drawer.chat_params

    assert app.agent_model == "test"
    assert [(m.id, m.label) for m in chat_params["models"]] == [("test", "Test"), ("openai:gpt-6-luna", "Luna")]
    assert chat_params["model_id"] == "test"


def test_ollama_models_beside_others_are_offered_without_ollama_base_url(csv, monkeypatch):
    pytest.importorskip("pydantic_ai.providers.ollama")
    for name in ("OLLAMA_BASE_URL", "OLLAMA_HOST"):
        monkeypatch.delenv(name, raising=False)
    routes = build_routes(
        [str(csv)], db_path=csv.parent / "dash.db",
        agent_model=["ollama:gpt-oss:20b=Local", "ollama:qwen3.6:35b-a3b", "test=Test"],
    )
    app = routes["/"]()
    picker = app.agent_session.drawer.chat._model_picker

    assert [m.id for m in app.agent_session.drawer.chat_params["models"]] == [
        "ollama:gpt-oss:20b", "ollama:qwen3.6:35b-a3b", "test",
    ]
    assert not set(picker.unavailable) & {"ollama:gpt-oss:20b", "ollama:qwen3.6:35b-a3b"}
    model = app.agent_models[0]["model"]
    assert (model.system, str(model.base_url)) == ("ollama", "http://127.0.0.1:11434/v1/")


def test_agent_model_without_an_id_is_refused(csv):
    with pytest.raises(ValueError, match="names no model"):
        build_routes([str(csv)], db_path=csv.parent / "dash.db", agent_model=["test", "=Luna"])


def configure_models(path, *models, default=None):
    """Writes a project file whose ``ai:`` section lists ``models``, with an OpenAI key read from the environment."""
    entries = "".join(
        f"    - id: {m['id']}\n" + "".join(f"      {k}: {json.dumps(v)}\n" for k, v in m.items() if k != "id")
        for m in models
    )
    path.write_text(
        "ai:\n  providers:\n    openai:\n      api_key: ${FLOWDASH_AI_TEST_OPENAI_KEY}\n"
        f"  models:\n{entries}" + (f"  default: {default}\n" if default else "")
    )
    return path


@pytest.fixture
def project_models(csv, monkeypatch):
    """A project file beside ``csv`` configuring two OpenAI models, the second the default."""
    pytest.importorskip("pydantic_ai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    for name in ("FLOWDASH_AGENT_MODEL", "FLOWDASH_AGENT_MODELS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FLOWDASH_AI_TEST_OPENAI_KEY", "sk-from-the-project")
    return configure_models(
        csv.parent / "flowdash.yaml",
        {"id": "openai:gpt-6-luna", "label": "Luna"},
        {"id": "openai:gpt-6-sol", "label": "Sol"},
        default="openai:gpt-6-sol",
    )


def test_the_projects_configured_models_give_the_app_lumens_agents(csv, project_models):
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project_models)["/"]()
    chat_params = app.agent_session.drawer.chat_params

    assert {"list_tables", "add_sql", "place_tile"} <= lumen_tools(assistant(app))
    assert explorer(app).name == "Explore" and "add_sql" in lumen_tools(explorer(app))
    assert assistant(app).model.model_name == "gpt-6-sol"
    # The key the project file sets, not one from the environment.
    assert assistant(app).model.client.api_key == "sk-from-the-project"
    assert [(m.id, m.label) for m in chat_params["models"]] == [
        ("openai:gpt-6-luna", "Luna"), ("openai:gpt-6-sol", "Sol"),
    ]
    assert chat_params["model_id"] == "openai:gpt-6-sol"
    assert app._can_ask()


def test_one_configured_model_is_named_by_its_label(csv, project_models):
    configure_models(project_models, {"id": "openai:gpt-6-luna", "label": "Luna"})
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project_models)["/"]()
    drawer_menu = app.agent_session.drawer.chat.model_picker._menu
    # Home's Ask pill offers the Explore view's models.
    explore_models, _, _ = app.editor.explore_feed.model_options()

    assert [(o["id"], o["label"]) for o in drawer_menu.options] == [("openai:gpt-6-luna", "Luna")]
    assert [(m.id, m.label) for m in explore_models] == [("openai:gpt-6-luna", "Luna")]


def test_a_projects_configured_model_gives_get_report_lumens_context(csv, project_models):
    from lumen.agent.report import report_context

    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project_models)["/"]()

    ops = DashboardOps(app.editor)
    assert app.agent_report_context(ops) == report_context(ops)


def test_a_model_offered_only_to_explore_is_left_out_of_the_assistant(csv, project_models):
    configure_models(
        project_models,
        {"id": "openai:gpt-6-luna", "label": "Luna", "offered_to": ["explore"]},
        {"id": "openai:gpt-6-sol", "label": "Sol"},
        default="openai:gpt-6-luna",
    )
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project_models)["/"]()
    session = app.agent_session
    explore_picker = app.editor.explore_feed.chat.model_picker

    # The default is not the assistant's to offer, so it runs on the first model it is offered.
    assert assistant(app).model.model_name == "gpt-6-sol"
    assert [m.id for m in session.drawer.chat_params["models"]] == ["openai:gpt-6-sol"]
    assert [c.id for c in explore_picker.choices] == ["openai:gpt-6-luna", "openai:gpt-6-sol"]


def test_models_offered_to_neither_surface_leave_the_app_without_an_agent(csv, project_models):
    configure_models(project_models, {"id": "openai:gpt-6-luna", "offered_to": []})
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project_models)["/"]()

    assert app.agent_session is None
    assert not app._can_ask()


def test_a_model_restricted_to_another_group_leaves_the_app_without_an_agent(csv, project_models):
    configure_models(project_models, {"id": "openai:gpt-6-luna", "groups": ["analysts"]})
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project_models)["/"]()

    assert app.agent_session is None
    assert not app._can_ask()


def test_a_person_the_project_denies_the_assistant_gets_no_agent(csv, project_models, monkeypatch):
    import lumen.flowdash.app as lumen_app

    with project_models.open("a") as f:
        f.write("permissions:\n  assistant_groups: [analysts]\n")
    # A denied session must not build Lumen's agents only for FlowDash to drop them.
    monkeypatch.setattr(lumen_app, "lumen_agent", lambda *args, **kwargs: pytest.fail("built agents"))
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project_models)["/"]()

    assert app.agent_session is None
    assert not app._can_ask()


def test_models_changed_in_the_project_file_apply_from_the_next_session(csv, project_models):
    routes = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project_models)
    first = routes["/"]()
    assert assistant(first).model.model_name == "gpt-6-sol"

    # As Admin > AI saves it.
    first.project.set("ai", {
        "providers": {"openai": {"api_key": "${FLOWDASH_AI_TEST_OPENAI_KEY}"}},
        "models": [{"id": "openai:gpt-6-terra", "label": "Terra"}],
    })
    app = routes["/"]()

    assert assistant(app).model.model_name == "gpt-6-terra"
    assert [(m.id, m.label) for m in app.agent_session.drawer.chat_params["models"]] == [
        ("openai:gpt-6-terra", "Terra"),
    ]


def test_agent_model_comes_before_the_projects_configured_models(csv, project_models):
    app = build_routes(
        [str(csv)], db_path=csv.parent / "dash.db", agent_model="test=Test", project=project_models,
    )["/"]()
    chat_params = app.agent_session.drawer.chat_params

    assert assistant(app).model.model_name == "test"
    assert [m.id for m in chat_params["models"]] == ["test", "openai:gpt-6-luna", "openai:gpt-6-sol"]
    assert chat_params["model_id"] == "test"


def test_without_agent_model_or_configured_models_the_app_has_no_agent(csv, monkeypatch):
    for name in ("FLOWDASH_AGENT_MODEL", "FLOWDASH_AGENT_MODELS"):
        monkeypatch.delenv(name, raising=False)
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db")["/"]()

    assert app.agent_session is None
    assert not app._can_ask()


def test_a_model_in_the_environment_gives_lumens_agents_as_in_flowdash(csv, monkeypatch):
    pytest.importorskip("pydantic_ai")
    monkeypatch.delenv("FLOWDASH_AGENT_MODELS", raising=False)
    monkeypatch.setenv("FLOWDASH_AGENT_MODEL", "test")
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db")["/"]()

    assert assistant(app).model.model_name == "test"
    assert {"list_tables", "add_sql", "place_tile"} <= lumen_tools(assistant(app))


@pytest.fixture
def served(tmp_path, monkeypatch):
    """A DuckDB file with an orders table and two CSV files, as ``lumen serve`` gets them."""
    monkeypatch.chdir(tmp_path)
    with duckdb.connect(str(tmp_path / "shop.db")) as conn:
        conn.execute("CREATE TABLE orders AS SELECT * FROM (VALUES ('A', 10), ('B', 20)) t(category, amount)")
    (tmp_path / "plants.csv").write_text("plant,mw\nx,1\ny,2\nz,3\n")
    (tmp_path / "turbines.csv").write_text("turbine,mw\na,1\n")
    return tmp_path


def refs(*data):
    return source_refs(resolve_sources(list(data)))


def aliases(*data):
    return source_aliases(refs(*data))


def tables(source):
    return listed_tables(source)


def sql_node(ops, source, sql, name="n"):
    ops.add_node("Lumen/sql", {"sql": sql, "table": name}, name=name)
    ops.connect(f"{source}.source", f"{name}.source")
    return output(ops, name, "data")


def test_the_data_files_source_is_named_after_the_data(served):
    (served / "folder").mkdir()
    (served / "folder" / "wind.csv").write_text("x\n1\n")
    (served / "folder" / "notes.txt").write_text("not data")
    assert list(refs("plants.csv")) == ["plants"]
    assert list(refs("folder")) == ["folder"]
    assert list(refs("plants.csv", "turbines.csv")) == ["local"]
    assert list(refs("shop.db", "plants.csv")) == ["shop", "plants"]
    assert refs("plants.csv")["plants"].name == "plants"
    assert tables(refs("folder")["folder"]) == ["wind"]


def test_tables_drop_the_file_extension(served):
    (served / "x").mkdir()
    (served / "x" / "turbines.csv").write_text("turbine,mw\nb,2\n")
    assert tables(refs("plants.csv", "turbines.csv")["local"]) == ["plants", "turbines"]
    assert tables(refs("x/turbines.csv")["turbines"]) == ["turbines"]
    assert tables(refs(str(served / "x" / "turbines.csv"))["turbines"]) == ["turbines"]
    assert tables(refs("plants.csv", "./plants.csv", str(served / "plants.csv"))["plants"]) == ["plants"]


def test_files_of_one_name_are_numbered_in_command_line_order(served):
    for year in ("2025", "2026"):
        (served / year).mkdir()
        (served / year / "sales.csv").write_text(f"year\n{year}\n")
    first = refs("2025/sales.csv", "2026/sales.csv")["local"]
    assert tables(first) == ["sales", "sales_2"]
    assert first.execute("SELECT * FROM sales_2")["year"].tolist() == [2026]
    second = refs("2026/sales.csv", "2025/sales.csv")["local"]
    assert second.execute("SELECT * FROM sales")["year"].tolist() == [2026]


def test_a_file_added_later_never_takes_a_saved_table(served):
    (served / "x").mkdir()
    (served / "x" / "plants.csv").write_text("plant,mw\nq,9\n")
    (served / "plants_2.csv").write_text("plant,mw\nr,7\n")
    source = refs("plants.csv", "x/plants.csv", "plants_2.csv")["local"]
    assert tables(source) == ["plants", "plants_3", "plants_2"]
    assert source.execute("SELECT plant FROM plants")["plant"].tolist() == ["x", "y", "z"]
    assert source.execute("SELECT plant FROM plants_2")["plant"].tolist() == ["r"]


def test_sources_of_one_name_are_numbered_in_command_line_order(served):
    (served / "shop.csv").write_text("x\n1\n")
    assert list(refs("shop.db", "shop.csv")) == ["shop", "shop_2"]
    assert list(refs("shop.csv", "shop.db")) == ["shop", "shop_2"]
    assert refs("shop.csv", "shop.db")["shop"].get_tables()[0] == "shop"


def test_source_refs_name_sources_by_their_name():
    named = DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS x"}, name="Sales Data")
    counted = DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS x"}, name="Sales12345")
    table = DuckDBSource(uri=":memory:", tables={"b": "SELECT 1 AS x"})
    several = DuckDBSource(uri=":memory:", tables={"a": "SELECT 1 AS x", "b": "SELECT 1 AS x"})
    assert list(source_refs([named, counted, table, several])) == ["sales_data", "sales12345", "b", "duckdb"]


def test_a_source_param_named_past_its_99999th_object_is_still_named_by_its_data():
    late = DuckDBSource(uri=":memory:", tables={"b": "SELECT 1 AS x"}, name="DuckDBSource123456")
    assert list(source_refs([late])) == ["b"]


def test_earlier_table_names_still_read_in_queries_but_are_not_listed(served):
    (served / "x").mkdir()
    (served / "x" / "plants.csv").write_text("plant,mw\nq,9\n")
    editor = build_routes(["plants.csv", "x/plants.csv", "turbines.csv"], db_path=served / "dash.db")["/"]().editor
    source = bound_sources(editor)["local"]
    assert tables(source) == ["plants", "plants_2", "turbines"]
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "local"}, name="local")
    # turbines_csv: the file name with its extension; x_plants_csv: the path as given.
    assert sql_node(ops, "local", "SELECT COUNT(*) AS n FROM turbines_csv", "t")["n"].tolist() == [1]
    assert sql_node(ops, "local", "SELECT plant FROM x_plants_csv", "x")["plant"].tolist() == ["q"]
    # plants_csv named both files, so it reads neither.
    result = sql_node(ops, "local", "SELECT COUNT(*) AS n FROM plants_csv", "p")
    assert not hasattr(result, "columns")
    assert "plants_csv" in str(getattr(result, "exception", result))


def test_earlier_source_names_still_resolve_unless_two_sources_had_them(served):
    (served / "shop.csv").write_text("x\n1\n")
    assert aliases("shop.db", "plants.csv", "turbines.csv") == {
        "data": "shop", "data_2": "local", "shop_db": "shop", "files": "local",
        "plants": "local", "turbines": "local", "plants_files": "local", "turbines_files": "local",
    }
    clash = aliases("shop.db", "plants.csv", "shop.csv")
    assert "shop_db" in clash and "shop_files" in clash and "files" in clash
    assert "shop" not in clash


@pytest.mark.parametrize("fixture", ["positional_refs.json", "positional_refs_v3.json"])
def test_dashboard_saved_with_positional_refs_still_loads(served, fixture):
    """
    The fixtures were saved when ``lumen serve shop.db plants.csv`` named
    its sources ``data`` (shop.db, read first) and ``data_2`` (the CSV
    files) and the CSV's table ``plants_csv``, as stored model versions 4 and 3.
    """
    routes = build_routes(["plants.csv", "shop.db"], db_path=served / "dash.db")
    editor = routes["/"]().editor
    assert list(bound_sources(editor)) == ["plants", "shop"]
    assert editor.context[SOURCE_ALIASES_KEY] == {
        "data": "shop", "data_2": "plants", "files": "plants", "local": "plants", "plants_files": "plants",
        "shop_db": "shop",
    }

    editor.import_dashboard(json.loads((FIXTURES / fixture).read_text()))
    ops = DashboardOps(editor)

    assert ops.tile_item(ops.instance_id("first"))["config"]["ref"] == "data"
    assert output(ops, "first", "source") is bound_sources(editor)["shop"]
    assert output(ops, "second", "source") is bound_sources(editor)["plants"]
    assert output(ops, "order_count", "data")["n"].tolist() == [2]
    assert output(ops, "plant_count", "data")["n"].tolist() == [3]
    assert ops.validate() == []


def test_dashboard_saved_with_one_file_keeps_its_source_when_files_are_added(served):
    editor = build_routes(["turbines.csv", "plants.csv", "shop.db"], db_path=served / "dash.db")["/"]().editor
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "plants"}, name="saved")
    assert output(ops, "saved", "source") is bound_sources(editor)["local"]
    assert sql_node(ops, "saved", "SELECT COUNT(*) AS n FROM plants")["n"].tolist() == [3]


def test_every_served_source_is_named_by_its_ref(served):
    (served / "shop.csv").write_text("x\n1\n")
    editor = build_routes(["shop.db", "shop.csv"], db_path=served / "dash.db")["/"]().editor
    sources = bound_sources(editor)
    assert {ref: source.name for ref, source in sources.items()} == {"shop": "shop", "shop_2": "shop_2"}
    assert editor.context[SOURCE_ALIASES_KEY]["shop_db"] == "shop"


def test_a_served_folder_keeps_resolving_when_files_are_served_beside_it(served):
    (served / "f").mkdir()
    (served / "f" / "wind.csv").write_text("x\n1\n")
    assert list(refs("f")) == ["f"]
    assert aliases("f", "plants.csv")["f"] == "local"
    assert "f" not in aliases("f/wind.csv", "plants.csv")


def test_local_resolves_with_one_file(served):
    assert aliases("plants.csv")["local"] == "plants"


def test_clashing_file_names_are_logged_with_their_tables(served, caplog):
    for folder in ("x", "y"):
        (served / folder).mkdir()
        (served / folder / "sales.csv").write_text("x\n1\n")
    with caplog.at_level("WARNING", logger="lumen.flowdash.app"):
        refs("y/sales.csv", "plants.csv", "x/sales.csv")
    assert "sales: y/sales.csv, sales_2: x/sales.csv" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="lumen.flowdash.app"):
        refs("plants.csv", "turbines.csv")
    assert "share a name" not in caplog.text


def test_earlier_table_names_never_come_from_the_working_directory(served):
    source = refs("plants.csv")["plants"]
    legacy = set(source.get_tables()) - set(tables(source))
    assert legacy == {"plants_csv"}


def test_concurrent_queries_on_a_source_with_earlier_names_create_no_views_again(served, caplog):
    from concurrent.futures import ThreadPoolExecutor

    from lumen.flowdash import compile_sql, fetch

    source = refs("plants.csv")["plants"]
    queries = ["SELECT * FROM plants", "SELECT * FROM plants_csv WHERE mw > 1", "SELECT plant FROM plants WHERE mw = 3"]

    def run(i):
        pipeline = compile_sql(source, queries[i % 3], f"result_{i % 3}")
        return i % 3, len(fetch(pipeline))

    with caplog.at_level("WARNING"), ThreadPoolExecutor(8) as pool:
        counts = list(pool.map(run, range(64 * 3)))
    assert set(counts) == {(0, 3), (1, 2), (2, 1)}
    assert "could not create a view" not in caplog.text
    assert "conflict" not in caplog.text


def test_sources_keep_resolve_data_order_when_it_makes_sources_of_its_own(served):
    import pandas as pd

    frame = pd.DataFrame({"x": [1]})
    # The frame joins the data files' source, so there is no source per position.
    sources = resolve_sources([frame, "plants.csv", "shop.db"])
    assert [sorted(listed_tables(s)) for s in sources] == [["orders"], ["data", "plants"]]


def test_a_source_the_host_passes_keeps_its_name(served):
    warehouse = DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS x"}, name="Warehouse DB")
    first = build_routes([warehouse, "shop.db"], db_path=served / "one.db")["/"]().editor
    other = DuckDBSource(uri=":memory:", tables={"u": "SELECT 1 AS x"}, name="warehouse_db")
    second = build_routes([other, warehouse], db_path=served / "two.db")["/"]().editor
    assert list(bound_sources(first)) == ["warehouse_db", "shop"]
    assert list(bound_sources(second)) == ["warehouse_db", "warehouse_db_2"]
    assert warehouse.name == "Warehouse DB" and other.name == "warehouse_db"
    assert bound_sources(first)["shop"].name == "shop"
    ops = DashboardOps(first)
    ops.add_node(SOURCE_ID, {"ref": "warehouse_db"}, name="w")
    node = first.node_component(ops.instance_id("w"))
    assert node._body().object == escape_markdown("warehouse_db: t")


METRICS = """\
metrics:
  total:
    source: sales
    table: sales
    measures: {amount: "SUM(amount)"}
    dimensions: {category: category}
"""


@pytest.mark.parametrize("given", [True, False])
def test_flowdash_reads_the_project_file_given_or_found(csv, given):
    project = csv.parent / ("metrics.yaml" if given else "flowdash.yaml")
    project.write_text(METRICS)
    argv = [str(csv), *(["--project", str(project)] if given else [])]
    command = LumenServe(argparse.ArgumentParser())
    with patch.object(Serve, "invoke", return_value=True), \
         patch("lumen.flowdash.app.build_project_routes", wraps=build_project_routes) as routes:
        command.invoke(parse(*argv))
    assert Path(routes.call_args.kwargs["project"]) == project


def test_flowdash_refuses_a_project_file_with_problems(csv):
    project = csv.parent / "flowdash.yaml"
    project.write_text(METRICS.replace("SUM(amount)", "SUM(amount"))
    with patch.object(Serve, "invoke", return_value=True), pytest.raises(ValueError, match=(
        r"flowdash.yaml:5:24: Measure 'amount' does not parse"
    )):
        LumenServe(argparse.ArgumentParser()).invoke(parse(str(csv)))


@pytest.mark.parametrize("given", [True, False])
def test_the_project_file_read_is_logged(csv, caplog, given):
    project = csv.parent / "flowdash.yaml"
    project.write_text(METRICS)
    argv = [str(csv), *(["--project", str(project)] if given else [])]
    with patch.object(Serve, "invoke", return_value=True), caplog.at_level("INFO", logger="lumen.flowdash"):
        LumenServe(argparse.ArgumentParser()).invoke(parse(*argv))
    assert f"Reading the project file {project}" in caplog.text


def test_a_failing_command_reports_its_error_once(csv, monkeypatch, capsys):
    from lumen import command

    (csv.parent / "flowdash.yaml").write_text(METRICS.replace("SUM(amount)", "SUM(amount"))
    monkeypatch.setattr(sys, "argv", ["lumen", "serve", str(csv)])
    with patch.object(Serve, "invoke", return_value=True), pytest.raises(SystemExit):
        command.main()
    err = capsys.readouterr().err
    assert err.startswith("ERROR: ") and not err.startswith("ERROR: ERROR")


@pytest.mark.parametrize("sensitive, held", [
    ([], set()),
    (["Lumen/analysis"], {"add_analysis"}),
    (["Lumen/metric"], {"add_metric"}),
    (["Lumen/*"], {"add_analysis", "add_metric"}),
])
def test_a_sensitive_lumen_component_holds_back_the_tool_placing_it(csv, sensitive, held):
    pytest.importorskip("pydantic_ai")
    app = build_routes(
        [str(csv)], db_path=csv.parent / "dash.db", agent_model="test", agent_sensitive_components=sensitive,
    )["/"]()
    session = app.agent_session

    for policy in (session.approval_policy(), *(runner.approval_policy for runner in session.runners)):
        needs = {tool for tool in ("add_analysis", "add_metric") if policy.requires_approval(tool, {})}
        assert needs == held


@pytest.mark.parametrize("sensitive, tool, args", [
    (["Lumen/sql"], "add_sql", {}),
    (["Lumen/source"], "add_sql", {}),
    (["Views/VegaLite"], "add_chart", {}),
    (["Views/Table"], "add_table", {}),
    (["Views/DeckGL"], "add_map", {}),
    (["Data/EmbedAndProject"], "add_row_map", {}),
    (["Views/DeckGL"], "add_row_map", {}),
    (["Text/Markdown"], "add_text", {"kind": "markdown"}),
    (["Text/Markdown"], "add_text", {}),
    (["Widgets/KPI"], "add_kpi", {}),
    (["Lumen/filter"], "add_filter_control", {}),
    (["Widgets/*"], "add_filter_control", {}),
])
def test_every_lumen_tool_placing_a_sensitive_component_is_held_back(csv, sensitive, tool, args):
    pytest.importorskip("pydantic_ai")
    app = build_routes(
        [str(csv)], db_path=csv.parent / "dash.db", agent_model="test", agent_sensitive_components=sensitive,
    )["/"]()
    assert app.agent_session.approval_policy().requires_approval(tool, args)


def test_a_text_tool_is_held_back_only_for_the_kind_it_places(csv):
    pytest.importorskip("pydantic_ai")
    app = build_routes(
        [str(csv)], db_path=csv.parent / "dash.db", agent_model="test", agent_sensitive_components=["Text/Markdown"],
    )["/"]()
    policy = app.agent_session.approval_policy()
    assert not policy.requires_approval("add_text", {"kind": "heading"})
    assert not policy.requires_approval("add_chart", {})


def test_the_component_ids_held_back_are_those_the_agent_places():
    pytest.importorskip("pydantic_ai")
    from lumen.agent import _graph, authoring, controls
    from lumen.flowdash.app import (
        CONTROL_IDS, DATA_ID, EMBED_ID, KPI_ID, TEXT_IDS,
    )

    assert (KPI_ID, DATA_ID, EMBED_ID) == (controls.KPI_ID, controls.DATA_ID, authoring.EMBED_ID)
    assert set(CONTROL_IDS) == set(controls.CONTROLS.values())
    assert set(TEXT_IDS.values()) == {_graph.HEADING_ID, _graph.MARKDOWN_ID, _graph.DIVIDER_ID}


def test_a_component_made_sensitive_later_holds_back_its_tool_from_the_next_call(csv):
    pytest.importorskip("pydantic_ai")
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", agent_model="test")["/"]()
    policy = app.agent_session.approval_policy()
    assert not policy.requires_approval("add_analysis", {})

    app.agent_sensitive_components = ["Lumen/analysis"]

    assert policy.requires_approval("add_analysis", {})
    assert not policy.requires_approval("add_metric", {})


@pytest.fixture
def admin_link_shown():
    from panel_flowdash.admin.access import reset_admin_token

    reset_admin_token()
    yield
    reset_admin_token()


def invoke_serve(*argv):
    """Runs ``lumen serve`` up to the server, then hands it one bound to ``--address``/``--port``."""
    from bokeh.settings import settings as bokeh_settings

    command = LumenServe(argparse.ArgumentParser())
    args = parse(*argv)
    with patch.object(Serve, "invoke", return_value=True):
        command.invoke(args)
    # Bokeh's invoke resolves --ssl-certfile this way before calling customize_kwargs.
    server_kwargs = {"ssl_certfile": bokeh_settings.ssl_certfile(args.ssl_certfile)}
    with patch.object(Serve, "customize_kwargs", lambda self, args, kwargs: {**kwargs, "extra_patterns": []}):
        command.customize_kwargs(args, server_kwargs)
    command.customize_server(SimpleNamespace(address=args.address, port=args.port))
    return command


def test_flowdash_prints_the_admin_link_with_the_servers_address(csv, capsys, admin_link_shown):
    invoke_serve(str(csv), "--port", "5123", "--prefix", "lumen")

    out = capsys.readouterr().out
    assert re.search(r"^    http://localhost:5123/lumen/admin#token=\S+$", out, re.MULTILINE), out


def test_flowdash_prints_the_given_address(csv, capsys, admin_link_shown):
    invoke_serve(str(csv), "--address", "127.0.0.1", "--port", "5123")

    assert "    http://127.0.0.1:5123/admin#token=" in capsys.readouterr().out


def test_flowdash_brackets_an_ipv6_address_and_links_https_with_a_certificate(csv, capsys, admin_link_shown):
    invoke_serve(str(csv), "--address", "::1", "--port", "8443", "--ssl-certfile", "cert.pem")

    assert "    https://[::1]:8443/admin#token=" in capsys.readouterr().out


def test_flowdash_prints_the_port_a_real_server_bound(csv, capsys, admin_link_shown):
    from bokeh.server.server import Server

    command = LumenServe(argparse.ArgumentParser())
    with patch.object(Serve, "invoke", return_value=True):
        command.invoke(parse(str(csv), "--port", "0"))
    server = Server({}, port=0, address="127.0.0.1")
    try:
        command.customize_server(server)
        assert server.port != 0
        assert f"    http://127.0.0.1:{server.port}/admin#token=" in capsys.readouterr().out
    finally:
        server.stop()


def test_flowdash_makes_the_admin_token_before_bokeh_forks_workers(csv, admin_link_shown):
    from panel_flowdash.admin import access

    command = LumenServe(argparse.ArgumentParser())
    with patch.object(Serve, "invoke", return_value=True):
        command.invoke(parse(str(csv), "--num-procs", "2"))

    assert access._TOKEN is not None


def test_flowdash_prints_the_admin_link_from_the_first_worker_only(csv, capsys, admin_link_shown):
    with patch("lumen.command.serve.task_id", return_value=1):
        invoke_serve(str(csv), "--port", "5123", "--num-procs", "2")
    assert "admin#token=" not in capsys.readouterr().out

    with patch("lumen.command.serve.task_id", return_value=0):
        invoke_serve(str(csv), "--port", "5123", "--num-procs", "2")
    assert "    http://localhost:5123/admin#token=" in capsys.readouterr().out


def test_flowdash_with_an_admin_prints_no_admin_link(csv, capsys, admin_link_shown):
    (csv.parent / "flowdash.yaml").write_text("general:\n  admins: [alice]\n")

    invoke_serve(str(csv), "--port", "5123")

    assert "admin#token=" not in capsys.readouterr().out


ANALYSES_PY = '''
import sys

from pathlib import Path

import param

from lumen.analysis import Analysis
from lumen.tests.flowdash.util import read_output

sys.path.insert(0, str(Path(__file__).parent))
from shared_analysis import Shared as ImportedHere


class DelayProfile(Analysis):
    """Band the amounts."""

    def __call__(self, pipeline, context):
        return pipeline


class Ranking(Analysis):
    """Rank the amounts."""

    def __call__(self, pipeline, context):
        return pipeline


NOT_AN_ANALYSIS = param.Parameterized
'''


@pytest.fixture
def analyses_file(csv):
    (csv.parent / "shared_analysis.py").write_text(
        "from lumen.analysis import Analysis\n\n\nclass Shared(Analysis):\n    pass\n"
    )
    path = csv.parent / "my_analyses.py"
    path.write_text(ANALYSES_PY)
    yield path
    sys.modules.pop("shared_analysis", None)
    sys.modules.pop("my_analyses", None)


def served_analyses(*argv):
    command = LumenServe(argparse.ArgumentParser())
    with patch.object(Serve, "invoke", return_value=True), \
         patch("lumen.flowdash.app.build_project_routes", wraps=build_project_routes) as routes:
        command.invoke(parse(*argv))
    return routes.call_args.kwargs["analyses"], command


def test_an_analysis_file_registers_every_analysis_it_defines(csv, analyses_file):
    from lumen.flowdash import ANALYSES_KEY

    analyses, command = served_analyses(str(csv), "--analysis", str(analyses_file))

    assert list(analyses) == ["DelayProfile", "Ranking"]
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", analyses=analyses)["/"]()
    assert set(app.editor.context[ANALYSES_KEY]) == {"DelayProfile", "Ranking"}


def test_an_analysis_is_named_by_module_or_file_and_class(csv, analyses_file, monkeypatch):
    monkeypatch.syspath_prepend(str(csv.parent))
    analyses, _ = served_analyses(
        str(csv), "--analysis", "my_analyses:Ranking", "--analysis", f"{analyses_file}:DelayProfile",
    )

    assert list(analyses) == ["Ranking", "DelayProfile"]


@pytest.mark.parametrize("spec, error", [
    ("my_analyses.py:Missing", "has no 'Missing'"),
    ("my_analyses.py:NOT_AN_ANALYSIS", "names ParameterizedMetaclass, not a Lumen Analysis"),
    ("missing.py", "There is no Python file 'missing.py'"),
    ("no_such_module_here", "There is no module 'no_such_module_here'"),
    ("json", "'json' defines no Lumen Analysis subclass"),
])
def test_an_analysis_that_cannot_be_read_is_refused(csv, analyses_file, spec, error):
    with patch.object(Serve, "invoke", return_value=True), pytest.raises(ValueError, match=re.escape(error)):
        LumenServe(argparse.ArgumentParser()).invoke(parse(str(csv), "--analysis", spec))


ANALYSES_ACCESS = """\
general:
  admins: [alice]
analyses:
  DelayProfile:
    access:
      allow_users: [bob]
"""


def test_the_project_files_analyses_section_restricts_who_runs_them(csv, analyses_file):
    from panel_flowdash.auth import Identity

    from lumen.flowdash import ANALYSES_KEY
    from lumen.flowdash.access import can_access_analysis
    from lumen.flowdash.analysis import import_analyses

    project = csv.parent / "flowdash.yaml"
    project.write_text(ANALYSES_ACCESS)
    analyses = import_analyses([str(analyses_file)])
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", analyses=analyses, project=project)["/"]()
    context = app.editor.context

    assert set(context[ANALYSES_KEY]) == {"DelayProfile", "Ranking"}
    assert not can_access_analysis("DelayProfile", context, identity=Identity("carol"), admin=False)
    assert can_access_analysis("DelayProfile", context, identity=Identity("bob"), admin=False)
    assert can_access_analysis("Ranking", context, identity=Identity("carol"), admin=False)


def test_analysis_access_given_in_code_wins_over_the_project_file(csv, analyses_file):
    from panel_flowdash.auth import Identity

    from lumen.flowdash.access import can_access_analysis
    from lumen.flowdash.analysis import import_analyses

    project = csv.parent / "flowdash.yaml"
    project.write_text(ANALYSES_ACCESS)
    app = build_routes(
        [str(csv)], db_path=csv.parent / "dash.db", analyses=import_analyses([str(analyses_file)]),
        analysis_access={"Ranking": {"allow_users": ["dave"]}}, project=project,
    )["/"]()
    context = app.editor.context

    assert can_access_analysis("DelayProfile", context, identity=Identity("carol"), admin=False)
    assert not can_access_analysis("Ranking", context, identity=Identity("carol"), admin=False)


def test_an_analyses_section_with_problems_is_refused_where_written(csv):
    project = csv.parent / "flowdash.yaml"
    project.write_text("analyses:\n  DelayProfile:\n    acess: {allow_users: [bob]}\n")
    with pytest.raises(ValueError, match=r"flowdash.yaml:3:5: Unknown key 'acess' of analysis 'DelayProfile'"):
        build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project)["/"]()


def test_an_access_rule_for_an_unregistered_analysis_is_warned_about(csv, analyses_file, caplog):
    from lumen.flowdash.analysis import import_analyses

    project = csv.parent / "flowdash.yaml"
    project.write_text(ANALYSES_ACCESS.replace("DelayProfile:", "Delays:"))
    with caplog.at_level("WARNING"):
        build_routes(
            [str(csv)], db_path=csv.parent / "dash.db", analyses=import_analyses([str(analyses_file)]), project=project,
        )["/"]()

    assert "No analysis 'Delays' is registered" in caplog.text


def served_title(app, title=DEFAULT_TITLE):
    """The title of ``app``'s document served by a server titled ``title``, Panel's default without one."""
    return app.__panel__().server_doc(Document(), title).title


@pytest.mark.parametrize("theme, served_as, title", [
    ("", DEFAULT_TITLE, "Lumen"),
    ("", "Host App", "Host App"),
    ("theme:\n  title: Flights\n", DEFAULT_TITLE, "Flights"),
    ("theme:\n  title: Flights\n", "Host App", "Flights"),
], ids=["lumen", "server", "project", "project-over-server"])
def test_the_app_takes_the_project_files_title_then_the_servers_then_lumen(csv, theme, served_as, title):
    project = csv.parent / "flowdash.yaml"
    project.write_text(theme or "general: {}\n")
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project)["/"]()

    assert served_title(app, served_as) == title
    assert app.title == title


def test_a_host_can_override_the_default_title(csv):
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", default_title="Fleet")["/"]()

    assert served_title(app) == "Fleet"


def test_a_title_given_in_code_wins_over_the_project_files_and_the_servers(csv):
    project = csv.parent / "flowdash.yaml"
    project.write_text("theme:\n  title: Flights\n")
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project, title="Ops")["/"]()

    assert served_title(app, "Host App") == "Ops"
    assert app.title == "Ops"


def test_a_title_saved_in_admin_names_an_app_that_started_as_lumen(csv):
    project = csv.parent / "flowdash.yaml"
    project.write_text("general: {}\n")
    routes = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project)
    open_app = routes["/"]()
    assert served_title(open_app) == "Lumen"

    open_app.settings_project().set("theme", {"title": "Flights"})

    assert served_title(routes["/"]()) == "Flights"


def test_new_sessions_read_lumen_again_once_an_admin_clears_the_title(csv):
    project = csv.parent / "flowdash.yaml"
    project.write_text("theme:\n  title: Flights\n")
    routes = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project)
    open_app = routes["/"]()
    assert served_title(open_app) == "Flights"

    open_app.settings_project().set("theme", {})

    assert served_title(routes["/"]()) == "Lumen"
    assert served_title(routes["/"](), "Host App") == "Host App"


def test_lumen_serve_flowdash_serves_the_project_files_title_or_lumen(csv):
    from panel.io import application

    project = csv.parent / "flowdash.yaml"
    served = []

    def routes(*args, **kwargs):
        result = build_project_routes(*args, **kwargs)
        served.append(result[0])
        return result

    with patch.object(Serve, "invoke", return_value=True), \
         patch.object(application, "build_applications", wraps=application.build_applications) as built, \
         patch("lumen.flowdash.app.build_project_routes", side_effect=routes):
        LumenServe(argparse.ArgumentParser()).invoke(parse(str(csv)))
        project.write_text("theme:\n  title: Flights\n")
        LumenServe(argparse.ArgumentParser()).invoke(parse(str(csv)))

    # Served without a title of its own, so a title saved in Admin > Theme later names new sessions too.
    assert all("title" not in call.kwargs for call in built.call_args_list)
    assert [served_title(routes["/"]()) for routes in served] == ["Lumen", "Flights"]


def test_the_app_shows_lumens_logo_and_makes_its_favicon_from_it(csv):
    from panel_flowdash.favicon import page_icons

    from lumen.flowdash.app import LOGO

    app = build_routes([str(csv)], db_path=csv.parent / "dash.db")["/"]()

    assert app._page.logo == str(LOGO)
    assert app._page.favicon == page_icons(logo=LOGO).favicon


@pytest.mark.parametrize("key", ["logo", "favicon"])
def test_the_project_files_logo_or_favicon_wins_over_lumens(csv, key):
    from panel_flowdash.favicon import page_icons

    from lumen.flowdash.app import LOGO

    own = csv.parent / "own.svg"
    own.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1"><rect width="1" height="1"/></svg>')
    project = csv.parent / "flowdash.yaml"
    project.write_text(f"theme:\n  {key}: own.svg\n")
    app = build_routes([str(csv)], db_path=csv.parent / "dash.db", project=project)["/"]()

    assert app._page.favicon == page_icons(favicon=own).favicon != page_icons(logo=LOGO).favicon
    assert app._page.logo == str(own if key == "logo" else LOGO)


def test_a_logo_given_in_code_wins_over_lumens(csv):
    app = build_routes(
        [str(csv)], db_path=csv.parent / "dash.db", page_options={"logo": "https://example.com/logo.png"},
    )["/"]()

    assert app._page.logo == "https://example.com/logo.png"


def test_build_routes_and_hydration_do_not_import_agent_or_ai(tmp_path):
    import subprocess

    csv = tmp_path / "sales.csv"
    csv.write_text("category,amount,extra\nA,10,1\nB,20,2\n")
    project = tmp_path / "flowdash.yaml"
    project.write_text("general: {}\n")
    code = f"""
import sys
from bokeh.document import Document
from panel.io.state import set_curdoc
from panel_flowdash.agent import DashboardOps
from lumen.flowdash import SOURCE_ID, TABLE_ID, VIEW_ID
from lumen.flowdash.app import build_routes

routes = build_routes([{str(csv)!r}], db_path={str(tmp_path / 'dash.db')!r}, project={str(project)!r})
doc = Document()
with set_curdoc(doc):
    app = routes["/"]()
    ops = DashboardOps(app.editor)
    ops.add_node(SOURCE_ID, {{"ref": "sales"}}, name="src")
    ops.add_node(TABLE_ID, {{"table": "sales"}}, name="tbl")
    ops.connect("src.source", "tbl.source")
    ops.add_node(
        VIEW_ID,
        {{"spec": {{"mark": "bar", "encoding": {{"x": {{"field": "category", "type": "nominal"}}, "y": {{"field": "amount", "type": "quantitative"}}}}}}}},
        name="chart",
    )
    ops.connect("tbl.pipeline", "chart.data")
    assert len(app.editor.node_component(ops.instance_id("chart"))._last_frame) == 2

loaded = [m for m in ("lumen.ai", "lumen.agent", "lumen.agent.assistant", "pydantic_ai", "openai") if m in sys.modules]
assert not loaded, f"Unexpectedly imported: {{loaded}}"
assert callable(app.agent_report_context)
app.editor.dispose()
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_lazy_report_context_loads_on_first_call(csv):
    from lumen.agent.report import report_context
    from lumen.flowdash.app import _report_context

    app = build_routes([str(csv)], db_path=csv.parent / "dash.db")["/"]()
    assert app.agent_report_context is _report_context
    assert _report_context(DashboardOps(app.editor)) == report_context(DashboardOps(app.editor))


def test_build_routes_with_descriptions_does_not_import_agent_or_table_cards(tmp_path):
    """Restoring persisted descriptions at startup must not import lumen.agent or table_cards."""
    import json
    import subprocess

    csv = tmp_path / "sales.csv"
    csv.write_text("category,amount\nA,10\nB,20\n")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "descriptions.json").write_text(json.dumps({
        "version": 1,
        "sources": {"sales": {"sales": {"description": "Sales rows", "columns": {"amount": "USD"}}}},
    }))
    code = f"""
import sys
from lumen.flowdash.app import build_project_routes

_routes, project = build_project_routes([{str(csv)!r}], db_path={str(tmp_path / 'dash.db')!r}, project_dir={str(tmp_path)!r})
source = project.context["lumen.sources"]["sales"]
assert source.get_metadata("sales")["description"] == "Sales rows"
loaded = [m for m in ("lumen.agent", "lumen.agent.data", "lumen.flowdash.table_cards", "pydantic_ai") if m in sys.modules]
assert not loaded, f"Unexpectedly imported: {{loaded}}"
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
