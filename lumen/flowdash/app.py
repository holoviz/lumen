"""
A FlowDash app over data the host provides, built from Lumen's nodes; what
``lumen serve`` serves.
"""
from __future__ import annotations

import logging
import os
import re
import weakref

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache, partial
from importlib.util import find_spec
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import param

from panel_flowdash import AssetStore
from panel_flowdash.agent import parse_models
from panel_flowdash.app import FlowDashApp
from panel_flowdash.project import parse_project_data

from ..config import config
from ..sources.base import Source, source_root
from ..sources.data import PROVIDED_SOURCE_NAME
from .access import parse_analysis_access
from .analysis import (
    ANALYSES_ACCESS_KEY, ANALYSES_KEY, ANALYSIS_ID,
    SECTION as ANALYSES_SECTION, host_analyses,
)
from .answers import attach_answers
from .catalog import CATALOG_KEY, ProjectCatalog
from .contracts import (
    FILTER_ID, METRIC_ID, SOURCE_ID, SQL_ID,
)
from .data_section import (
    MOVED, ROUTE as DATA_ROUTE, SECTION_ID as DATA_SECTION_ID, data_section,
)
from .decisions import decision_provider
from .home import attach_home
from .metadata import DESCRIPTIONS_KEY
from .metrics import (
    METRICS_KEY, ProjectMetrics, serve_data, serve_lumen, unserve,
)
from .nodes import SOURCE_ALIASES_KEY, SOURCES_KEY
from .project import (
    DOCUMENT_SERVICE, PROJECT_FILE, Problem, Project, ProjectError,
    existing_project_file, load_document_project, load_project,
    reject_classic_data, reject_classic_spec,
)
from .transforms import AGGREGATE_ID
from .uploads import (
    UPLOAD_DIR, UPLOADS_KEY, Uploads, upload_formats,
)
from .views import DECKGL_ID, TABLE_VIEW_ID, VIEW_ID

LIBRARY = "lumen.flowdash"

#: The logo the app shows, and makes its favicon from, unless the project or the caller gives one.
LOGO = Path(__file__).parent.parent / "_assets" / "logo.svg"


# Lumen reads files with these suffixes into one DuckDB source, see ``resolve_data``.
_DATA_FILES = (".parq", ".parquet", ".csv", ".json", ".tsv", ".jsonl", ".ndjson")
# The refs lumen serve gave by position before refs were named after the data.
_POSITIONAL = re.compile(r"data(_\d+)?")
# Names the source of several served files had before; still resolve as aliases.
FILES_REF = "files"

# The source the served data files are read into: the files in command-line order
# and the names a served folder or the files' folders gave it.
_FILES: weakref.WeakKeyDictionary[Source, tuple[list[_DataFile], list[str]]] = weakref.WeakKeyDictionary()
# The sources ``resolve_sources`` made from paths, URLs and connection strings, which
# ``name_sources`` may name; a source the host passed keeps its name.
_BUILT: weakref.WeakSet[Source] = weakref.WeakSet()
# The names of a served source from before ``name_sources`` named it by its ref.
_NAMES: weakref.WeakKeyDictionary[Source, tuple[str, list[str]]] = weakref.WeakKeyDictionary()

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _DataFile:
    """A data file ``lumen serve`` reads into the one DuckDB source of all data files."""

    text: str
    """The path or URL to read."""
    given: str
    """The path without the app's directory prefix, for saved table names."""
    key: str
    """The resolved path, or the URL, so a file given twice is read once."""
    stem: str
    extension: str
    parent: str
    remote: bool

    @classmethod
    def of(cls, text: str, root: Path | None = None) -> _DataFile | None:
        remote = "://" in text
        path = PurePosixPath(urlsplit(text).path) if remote else Path(text).resolve()
        name = path.name
        if not name.lower().endswith(_DATA_FILES):
            return None
        stem, _, extension = name.rpartition(".")
        # A folder counts only when given, never the working directory's name.
        given = text
        if not remote and root is not None and Path(text).is_relative_to(root):
            given = str(Path(text).relative_to(root))
        parent = path.parent if remote else Path(given).parent
        return cls(text, given, text if remote else str(path), _slug(stem) or "data", _slug(extension),
                   _slug(parent.name), remote)


def _slug(text: str) -> str:
    return re.sub(r"\W+", "_", text).strip("_").lower()


def _type_slug(source: Source) -> str:
    return _slug(type(source).__name__.removesuffix("Source")) or "source"


def _auto_named(source: Source) -> bool:
    """Whether param named ``source`` by its type and a counter, as it does without a name."""
    return re.fullmatch(rf"{re.escape(type(source).__name__)}\d{{5,}}", source.name) is not None


def _numbered(names: Sequence[str]) -> list[str]:
    """
    ``names`` made unique in their order: the first of a name keeps it, later
    ones get ``_2``, ``_3`` and so on, never taking a name given as is.
    """
    reserved, taken, unique = set(names), set(), []
    for name in names:
        candidate, n = name, 1
        while candidate in taken or (candidate != name and candidate in reserved):
            n += 1
            candidate = f"{name}_{n}"
        taken.add(candidate)
        unique.append(candidate)
    return unique


def _served_files(
    data: Sequence[str | os.PathLike | Source], root: Path,
) -> tuple[list[_DataFile], str | None, list[str]]:
    """
    The data files of ``data`` in command-line order, a folder standing for
    the data files in it by name, each file once; and the folder's name when
    a single folder is all the data files given; and the names of the
    folders given.
    """
    files: dict[str, _DataFile] = {}
    given = []
    for item in data:
        if not isinstance(item, (str, os.PathLike)):
            continue
        text = str(item)
        if "://" not in text and Path(text).is_dir():
            given.append(_slug(Path(text).resolve().name))
            texts = [str(p) for p in sorted(Path(text).iterdir()) if p.is_file()]
        elif _DataFile.of(text) is not None:
            given.append(None)
            texts = [text]
        else:
            continue
        for entry in texts:
            if (file := _DataFile.of(entry, root)) is not None:
                files.setdefault(file.key, file)
    folder = given[0] if len(given) == 1 else None
    return list(files.values()), folder, sorted({name for name in given if name})


def _source_name(files: Sequence[_DataFile], folder: str | None) -> str:
    """The name of the source of the served data files: the file, the folder, or else ``local`` or ``data``."""
    if folder:
        return folder
    if len(files) == 1:
        return files[0].stem
    return "data" if any(file.remote for file in files) else "local"


def _legacy_tables(files: Sequence[_DataFile], tables: Sequence[str]) -> dict[str, str]:
    """
    Names earlier releases gave the files' tables, by the table each now
    names: the path as given (``x_a_csv`` for ``x/a.csv``) and the file name
    with its extension (``a_csv``), alone or after its folder. A name two
    files had, or that is a table now, is left out.
    """
    from ..util import normalize_table_name

    claims: dict[str, set[str]] = {}
    for file, table in zip(files, tables, strict=True):
        names = {normalize_table_name(file.given), f"{file.stem}_{file.extension}"}
        if file.parent:
            names.add(f"{file.parent}_{file.stem}_{file.extension}")
        for name in names:
            claims.setdefault(name, set()).add(table)
    return {
        name: next(iter(targets)) for name, targets in claims.items()
        if len(targets) == 1 and name not in tables
    }


def data_path(path: str, directory: Path) -> str:
    """Anchor local files and file-backed database connections without rewriting remote URLs."""
    if path == "no_data":
        return path
    if "://" not in path:
        return str(directory / path)
    if not path.startswith(("sqlite:///", "duckdb:///")):
        return path
    scheme, file = path.split(":///", 1)
    file, mark, query = file.partition("?")
    prefix = ""
    if scheme == "sqlite":
        if ("mode", "memory") in parse_qsl(query):
            return path
        # SQLite recognizes URI options only when the filename starts with file:.
        if file.startswith("file:"):
            prefix, file = "file:", file.removeprefix("file:")
    if not file or file == ":memory:" or file.startswith("/") or Path(file).is_absolute():
        return path
    return f"{scheme}:///{prefix}{(directory / file).as_posix()}{mark}{query}"


def resolve_sources(
    data: Sequence[str | os.PathLike | Source], *, project_dir: str | os.PathLike | None = None,
) -> list[Source]:
    """
    Sources for files, folders, URLs, database connection strings or
    sources, read as ``lumen serve`` reads them for Lumen AI, in
    command-line order (the data files' source where the first of them is
    given), except for how the data files are named.

    The data files go into one source named after the data: the file's
    stem for one file, the folder's name for a folder, else ``local`` (or
    ``data`` when some are URLs). Each file's table is its stem, e.g.
    ``turbines`` for ``turbines.csv``; files of one stem get ``_2``, ``_3``
    in command-line order, so adding a file never renames a table a saved
    dashboard reads. The names earlier releases gave the tables still
    work in queries where only one file had them, but are not listed.
    """
    from ..sources.data import resolve_data
    from .nodes import add_legacy_tables, set_served_files

    if project_dir is not None:
        project_dir = Path(project_dir).resolve()
        data = [
            data_path(str(item), project_dir) if isinstance(item, (str, os.PathLike)) else item for item in data
        ]
    files, folder, folders = _served_files(data, project_dir or Path.cwd())
    tables = _numbered([file.stem for file in files])
    stems = [file.stem for file in files]
    if clashing := [(table, file) for file, table in zip(files, tables, strict=True) if stems.count(file.stem) > 1]:
        logger.warning(
            "Data files share a name, so their tables are numbered in the order given: %s",
            ", ".join(f"{table}: {file.text}" for table, file in clashing),
        )
    items: list[Any] = []
    positions: list[int] = []
    first_file = None
    for position, item in enumerate(data):
        if not isinstance(item, (str, os.PathLike)):
            items.append(item)
            positions.append(position)
            continue
        text = str(item)
        if ("://" not in text and Path(text).is_dir()) or _DataFile.of(text) is not None:
            if first_file is None:
                first_file = position
                items.extend((table, file.text) for file, table in zip(files, tables, strict=True))
            continue
        items.append(text)
        positions.append(position)
    with source_root(project_dir):
        sources = resolve_data(items)
    provided = next((s for s in sources if s.name == PROVIDED_SOURCE_NAME), None) if files else None
    others = [s for s in sources if s is not provided]
    passed = {id(item) for item in data if isinstance(item, Source)}
    _BUILT.update(s for s in sources if id(s) not in passed)
    if provided is not None:
        with param.edit_constant(provided):
            provided.name = _source_name(files, folder)
        add_legacy_tables(provided, _legacy_tables(files, tables))
        _FILES[provided] = (files, folders)
        set_served_files(provided, {table: file.text for file, table in zip(files, tables, strict=True)})
    if len(others) != len(positions):
        # Data that resolve_data reads into sources of its own making, e.g. data
        # frames; its order is then the one to keep.
        return sources
    order = dict(zip(map(id, others), positions, strict=True))
    if provided is not None:
        order[id(provided)] = first_file
    return sorted(sources, key=lambda s: order[id(s)])


def _names(source: Source) -> tuple[str, list[str]]:
    """
    The name ``source`` is named by, and the names earlier releases of
    ``lumen serve`` may have given it.
    """
    if source in _NAMES:
        return _NAMES[source]
    served = _FILES.get(source)
    if served is not None:
        files, folders = served
        stems = sorted({file.stem for file in files})
        legacy = [FILES_REF, "local", *stems, *(f"{stem}_{FILES_REF}" for stem in stems), *folders]
        return _slug(source.name) or "data", legacy
    from .catalog import list_tables

    # Listed through the catalog, so the first session draws the source's tables without listing them again.
    # The catalog leaves out LEGACY_TABLE aliases, which only the served files' source has, and it returned above.
    tables = list_tables(source)
    if not _auto_named(source) and (name := _slug(source.name)):
        return name, [f"{name}_{_type_slug(source)}"]
    location = getattr(source, "uri", None) or getattr(source, "url", None)
    if isinstance(location, str) and location != ":memory:":
        parts = urlsplit(location)
        path = PurePosixPath(parts.path) if "://" in location else Path(location)
        if stem := _slug(path.stem):
            tag = _slug(path.suffix) or _slug(parts.scheme) or _type_slug(source)
            return stem, [f"{stem}_{tag}"]
    if len(tables) == 1 and (table := _slug(tables[0])):
        return table, [f"{table}_{_type_slug(source)}"]
    return _type_slug(source), []


def source_refs(sources: Sequence[Source]) -> dict[str, Source]:
    """
    The refs source nodes name ``sources`` by, given in command-line order
    as ``resolve_sources`` returns them.

    A ref is the source's name, not its position: the name ``resolve_sources``
    gives the data files' source, a name the host gave a source, or a
    database file's or connection's file or database name (``shop`` for
    ``shop.db``). Sources of one name get ``_2``, ``_3`` in command-line
    order, so the first given keeps the name and a source added later
    never takes over a saved dashboard's ref.
    """
    refs = _numbered([_names(source)[0] for source in sources])
    return dict(zip(refs, sources, strict=True))


def name_sources(refs: Mapping[str, Source]) -> None:
    """
    Name each source ``resolve_sources`` made by its ref, so its source node
    shows the name a dashboard uses, keeping the names it had for
    ``source_aliases``. A source the host passed keeps its own name, which
    other apps and its caches may rely on.
    """
    for ref, source in refs.items():
        if source not in _BUILT:
            continue
        _NAMES.setdefault(source, _names(source))
        if source.name != ref:
            with param.edit_constant(source):
                source.name = ref


def source_aliases(refs: Mapping[str, Source]) -> dict[str, str]:
    """
    Further names that resolve to the refs of ``refs``, for dashboards
    saved by earlier releases: ``data``, ``data_2`` and so on by position in
    the order those releases read the data (database files and connections
    first, then the data files), and the names they gave a source (``files``,
    a data file's stem, ``shop_db``). A ref always wins over an alias, and a
    name two sources may have had resolves to neither.
    """
    sources = list(refs.values())
    ref_of = {id(source): ref for ref, source in refs.items()}
    legacy_order = [s for s in sources if s not in _FILES] + [s for s in sources if s in _FILES]
    aliases = {
        ("data" if i == 0 else f"data_{i + 1}"): ref_of[id(source)] for i, source in enumerate(legacy_order)
    }
    claims: dict[str, set[str]] = {}
    for ref, source in refs.items():
        base, legacy = _names(source)
        for name in {base, *legacy}:
            claims.setdefault(name, set()).add(ref)
    for name, targets in claims.items():
        if name in refs or name in aliases or _POSITIONAL.fullmatch(name):
            continue
        if len(targets) == 1:
            aliases[name] = next(iter(targets))
    return {alias: ref for alias, ref in aliases.items() if alias not in refs}


def lumen_agent(model: Any, choice: Any = None, **kwargs: Any):
    """
    Lumen's assistant on a model FlowDash resolved, as its ``agent_factory``.

    The drawer's assistant builds dashboards, so it also wires nodes and lays
    out tiles; the Explore view keeps its own agent for answering questions.
    """
    from ..agent import create_agent

    return create_agent(model, dashboard_tools="layout", **kwargs)


def lumen_explore_agent(model: Any, choice: Any = None, *, documents: bool = False, **kwargs: Any):
    """Lumen's Explore agent on a model FlowDash resolved, as its ``explore_agent_factory``."""
    if documents:
        from ..agent.assistant import create_document_agent

        return create_document_agent(model, **kwargs)

    from ..agent import create_explore_agent

    return create_explore_agent(model, **kwargs)


def _report_context(*args: Any, **kwargs: Any) -> Any:
    # Deferred so build_routes does not eagerly import lumen.agent / pydantic_ai / lumen.ai.
    from ..agent.report import report_context

    return report_context(*args, **kwargs)


def build_routes(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """
    The routes of a FlowDash app whose dashboards are built from Lumen's
    nodes over ``data``, for ``panel.serve`` or ``build_applications``.
    See ``build_project_routes`` for the parameters.
    """
    return build_project_routes(*args, **kwargs)[0]


def build_project_routes(
    data: Sequence[str | os.PathLike | Source] = (),
    *,
    db_path: str | os.PathLike | None = None,
    agent_model: str | Sequence[str] | None = None,
    project: str | os.PathLike | Project | None = None,
    project_dir: str | os.PathLike | None = None,
    title: str | None = None,
    analyses: Mapping[str, Any] | Sequence[Any] | None = None,
    analysis_access: Mapping[str, Any] | None = None,
    upload_handlers: Mapping[str, Any] | None = None,
    upload_dir: str | os.PathLike | None = None,
    decision_model: Any = None,
    strict_project: bool = True,
    static_roots: Sequence[str | os.PathLike] = (),
    url_prefix: str = "",
    **params: Any,
) -> tuple[dict[str, Any], Project]:
    """
    The routes of a FlowDash app whose dashboards are built from Lumen's
    nodes over ``data``, for ``panel.serve`` or ``build_applications``,
    with the project they were built from.

    Parameters
    ----------
    data
        Files, URLs, database connection strings or sources. Source nodes
        name them by the refs ``source_refs`` gives, or by an alias from
        ``source_aliases``.
    db_path
        The SQLite database dashboards are saved in. Defaults to
        ``dashboards.db`` in the working directory unless ``project_dir`` is given.
    agent_model
        A pydantic-ai model, e.g. ``"openai:gpt-6-luna"``, for Lumen's
        FlowDash agent, or several the person using the agent may pick
        from, each written as ``id`` or ``id=label``. The first is the
        default. Lumen's agents run on the models FlowDash resolves for
        each person, from these and the project file's ``ai:`` section
        (Admin > AI) as for its own agents: given both, these come first
        and the default is the first of them. Without either the app has
        no agent.
    project
        The project file, e.g. ``flowdash.yaml``, or one already loaded
        with the sources in its context. Its ``metrics:`` are checked
        against ``data`` here, so a bad definition fails with its line and
        column before the app serves; a metric over a source that is not
        served is left out with a warning.
    project_dir
        The app's directory, used for uploads, FlowDash settings and the
        session's Lumen root. Defaults to the project file's directory or,
        without a file, the working directory. When given explicitly, it
        also anchors relative paths in ``data``, ``project``, ``db_path`` and
        ``upload_dir``, and the caches of sources built from ``data``.
    title
        The app's title, also over one saved in Admin > Theme. By default
        the project file's ``theme.title``, which follows Admin > Theme
        without a restart, then the title the app is served with, else
        "Lumen". Likewise the logo is Lumen's, which the favicon is made
        from, unless ``page_options`` or the project file's ``theme:`` give
        one; a favicon given there still wins.
    analyses
        Host-registered Lumen ``Analysis`` subclasses or instances (a mapping by
        name or a sequence) available to ``Lumen/analysis`` nodes and the agent.
    analysis_access
        Optional per-analysis ``access:`` rules, mapping an analysis name to a
        ``panel_flowdash.auth.Permission`` or a dict of ``allow_users``,
        ``allow_groups``, ``deny_users`` and ``deny_groups``. Evaluated with
        the same semantics as source, table and metric access rules. Unknown
        keys log a warning at startup and are ignored; registered analyses
        without rules remain open. By default the rules of the project
        file's ``analyses:`` section.
    upload_handlers
        Readers of further file types people may upload, by extension, e.g.
        ``{"h5ad": upload_h5ad}``, each ``handler(context, file, alias,
        filename)`` returning a Lumen source, as Lumen AI's
        ``upload_handlers``; see ``lumen.flowdash.uploads``. They come
        after Lumen's and those of the ``lumen.upload_handlers`` entry
        points.
    upload_dir
        Where uploaded files are kept; an ``uploads`` folder in the app's
        directory by default. The uploads there are served again when
        the app starts.
    decision_model
        The decision model that answers the questions of FlowDash's Model
        nodes in Decide mode, with calibrated probabilities: a
        ``lumen.agent.decisions.DecisionModel`` or its id, e.g.
        ``"openrouter:~typesafe/jev-latest"``. By default the model of the
        project file's ``decisions:`` section; without either the node's
        chat model answers, uncalibrated.
    strict_project
        Without ``project``, whether a project file in the app's
        directory is loaded in full here, so that one that can't be read
        raises rather than the app serving without the access rules it
        sets (the default). With False its sections are loaded when first
        asked for and a file that can't be read is logged and served as
        empty.
    static_roots
        All directories served as static files by an embedding server.
    url_prefix
        The server prefix for FlowDash's sign-in routes.
    **params
        Further ``FlowDashApp`` parameters. A Lumen component matching
        ``agent_sensitive_components`` also needs approval for the agent
        tool that places it, e.g. ``"Lumen/analysis"`` for ``add_analysis``.
        ``agent_toolsets`` and ``agent_instructions`` reach Lumen's
        assistant and Explore agent, as do the agent tools a library in
        ``component_libraries`` declares in ``__flowdash_agent_tools__``,
        so a library such as lumen-anndata needs no agent factory of its own.
    """
    root = Path(project_dir).resolve() if project_dir is not None else None
    base = root or Path.cwd()
    if project is not None and not isinstance(project, Project):
        project = (base / project).resolve()
    path = project.path if isinstance(project, Project) else project
    directory = root or (Path(path).resolve().parent if path else base)
    if str(db_path) != ":memory:":
        db_path = base / (db_path or "dashboards.db")
    # Inspect the section names before restoring uploads, importing libraries
    # or opening data engines. Load ordinary sections with their sources below.
    candidate = project
    if project is None:
        candidate = existing_project_file(directory / PROJECT_FILE)
    if candidate is not None and not isinstance(candidate, Project):
        try:
            candidate = load_project(candidate, lazy=True)
        except ProjectError as exc:
            # Invalid YAML never reaches the section loader. Don't log the
            # parser's text or fall back to an ordinary app with SQL enabled.
            try:
                documents = any(p.section == "documents" for p in exc.problems) or b"documents" in Path(candidate).read_bytes()
            except OSError:
                raise exc from None
            if documents:
                raise ProjectError([
                    Problem("Invalid documents project.", p.path, p.line, p.column, "documents") for p in exc.problems
                ]) from None
            if project is not None or strict_project:
                raise
            candidate = None
    # Only FlowDash versions with the sign-in gate consume this routing option.
    routing = {"url_prefix": url_prefix} if url_prefix and hasattr(FlowDashApp, "_access_gate") else {}
    if candidate is not None and "documents" in candidate:
        from .documents import ProjectDocuments

        if (
            data or analyses or analysis_access or upload_handlers or upload_dir or agent_model or decision_model
            or params or candidate.context.get(SOURCES_KEY) or candidate.context.get(UPLOADS_KEY)
        ):
            raise ProjectError([candidate.problem(("documents",), "Hosted documents require a documents-only project.")])
        load_document_project(candidate)
        service = candidate.context.get(DOCUMENT_SERVICE)
        if service is None:
            service = ProjectDocuments(candidate, static_roots)
            candidate.context[DOCUMENT_SERVICE] = service
        else:
            try:
                service.check_static(static_roots)
            except (ValueError, TypeError, OSError, RuntimeError):
                problem = candidate.problem(("documents",), "Check private document storage and input roots.")
                raise ProjectError([problem]) from None
        routes = FlowDashApp.build_routes(
            project_dir=str(directory), project=candidate, registry={},
            store=AssetStore(str(db_path)),
            include_builtin_components=False, agent=False, explore_agent=False,
            **routing, **({"title": title} if title else {}),
        )
        return {
            path: _lumen_session(factory, project_dir=directory, documents=service, default_title=None if title else "Lumen")
            for path, factory in routes.items()
        }, candidate
    params.update(routing)
    sources = source_refs(resolve_sources(data, project_dir=root))
    aliases = source_aliases(sources)
    name_sources(sources)
    models = parse_models(agent_model, source="agent_model")
    if models:
        params.setdefault("agent_model", models[0]["id"])
        params.setdefault("agent_models", models)
    # FlowDash resolves the models of agent_model and the project file's ai: section for each
    # person and builds Lumen's agents on them. With a choice of agent_model every request names
    # its model, so an unusable default must not fail when a session starts.
    checks = {"defer_model_check": True} if len(models) > 1 else {}
    params.setdefault("agent_factory", partial(lumen_agent, **checks))
    if params.get("explore_agent") in (None, True):
        params.setdefault("explore_agent_factory", partial(lumen_explore_agent, **checks))
    if "agent_report_context" not in params:
        params["agent_report_context"] = _report_context
    uploads = Uploads(upload_dir or directory / UPLOAD_DIR, sources, upload_formats(upload_handlers), project_dir=root)
    # Uploads take the refs they were given, after the served sources took theirs.
    uploads.restore()
    descriptions = uploads.descriptions
    descriptions.restore(sources)
    editor_options = dict(params.pop("editor_options", {}))
    context = {
        **editor_options.get("context", {}), SOURCES_KEY: sources, SOURCE_ALIASES_KEY: aliases,
        UPLOADS_KEY: uploads, DESCRIPTIONS_KEY: descriptions,
    }
    if analyses is not None:
        context[ANALYSES_KEY] = analyses
    if analysis_access is not None:
        context[ANALYSES_ACCESS_KEY] = parse_analysis_access(
            analysis_access, known=host_analyses(context),
        )
    if candidate is None:
        project = _working_project(directory, context, strict=strict_project)
        reject_classic_data(project.data, project.path)
    else:
        reject_classic_data(candidate.data, candidate.path)
        if not isinstance(project, Project):
            candidate.context.update(context, project_dir=directory)
            if project is not None or strict_project:
                candidate.load_all()
        project = candidate
    if "documents" in project:
        raise ProjectError([project.problem(("documents",), "Document settings changed during startup. Restart the server.")])
    _resolve_ollama_models(models, project)
    if analysis_access is None and (rules := project.get(ANALYSES_SECTION)):
        context[ANALYSES_ACCESS_KEY] = rules
    if params.get("decision_provider") is None:
        params["decision_provider"] = decision_provider(project, decision_model)
    if title is not None:
        params["title"] = title
    page_options = params.get("page_options") or {}
    # Like the title, a logo given in code would keep the project file's from applying;
    # a favicon of the project's own still wins over the one made from the logo.
    if not (page_options.get("logo") or project_theme(project).get("logo")):
        params["page_options"] = {**page_options, "logo": str(LOGO)}
    # The admin view edits this project, so what it saves is what the app reads.
    context[METRICS_KEY] = ProjectMetrics(project)
    context[CATALOG_KEY] = ProjectCatalog(project)
    # The Data section reads them from the project it edits.
    project.context.setdefault(METRICS_KEY, context[METRICS_KEY])
    project.context.setdefault(CATALOG_KEY, context[CATALOG_KEY])
    project.context.setdefault(DESCRIPTIONS_KEY, descriptions)
    uploads.project = project
    editor_options["context"] = context
    # Lumen opens on a question about the data; Browse keeps the dashboards a click away.
    params.setdefault("home", "explore")
    if "lineage_reads" in FlowDashApp.param:
        from .source_registry import lineage_reads

        params.setdefault("lineage_reads", lineage_reads)
    data = _with_data_section(params)
    if data:
        _with_moved_admin_sections(params)
    routes = FlowDashApp.build_routes(
        project_dir=str(directory),
        registry={},
        store=AssetStore(str(db_path)),
        component_libraries=[LIBRARY, *params.pop("component_libraries", [])],
        editor_options=editor_options,
        agent_sensitive_components=list(params.pop("agent_sensitive_components", [])),
        project=project,
        **params,
    )
    default_title = "Lumen" if title is None else None
    return {
        path: _lumen_session(factory, uploads, data, default_title, directory) for path, factory in routes.items()
    }, project


def _resolve_ollama_models(models: list[dict[str, Any]], project: Project) -> None:
    """
    Give each ``ollama:`` model of ``models`` the model it runs, on the
    server ``lumen.agent.local.ollama_endpoint()`` names, unless the project
    file's ``ai:`` section configures the Ollama provider. pydantic-ai makes
    such an id into a model only with ``$OLLAMA_BASE_URL`` set, so the model
    picker would otherwise offer it disabled.
    """
    if not any(entry["id"].startswith("ollama:") for entry in models):
        return
    try:
        providers = (project.get("ai") or {}).get("providers") or {}
    except ProjectError:
        providers = {}
    if providers.get("ollama"):
        return
    from ..agent.local import resolve_model

    for entry in models:
        if entry["id"].startswith("ollama:") and "model" not in entry:
            model = resolve_model(entry["id"])
            if not isinstance(model, str):
                entry["model"] = model


def project_theme(project: Project | str | os.PathLike | None) -> Mapping[str, Any]:
    """The project file's ``theme:`` section, empty if it has none or cannot be read."""
    if project is None:
        return {}
    if not isinstance(project, Project):
        try:
            data, _positions = parse_project_data(Path(project).read_text(encoding="utf-8"), str(project))
        except (OSError, UnicodeDecodeError, ProjectError):
            return {}
        theme = data.get("theme") if isinstance(data, Mapping) else None
    else:
        try:
            theme = project.get("theme")
        except ProjectError:
            return {}
    return theme if isinstance(theme, Mapping) else {}


def _with_data_section(params: dict[str, Any]) -> bool:
    """
    Add the Data section to the sidebar sections in ``params``, the
    ``FlowDashApp`` parameters, where panel-flowdash has sidebar sections
    and the app shows them; returns whether it did. A section of the host's
    with the same id takes its place.
    """
    section = data_section()
    if section is None or params.get("nav_variant", FlowDashApp.param.nav_variant.default) != "rail":
        return False
    given = params.get("sections")
    given = list((given() if callable(given) else given) or [])
    if any(getattr(other, "id", None) == DATA_SECTION_ID for other in given):
        return False
    params["sections"] = [section, *given]
    return True


def _with_moved_admin_sections(params: dict[str, Any]) -> None:
    """
    Send the admin view's sections that moved to the Data section there, e.g.
    ``/admin/catalog`` from a bookmark, and panel-flowdash's ``/admin/mcp``
    to its Integrations page.
    """
    redirects = dict(params.get("admin_section_redirects") or {})
    for section, route in MOVED.items():
        redirects.setdefault(section, route)
    redirects.setdefault("mcp", f"/{DATA_ROUTE}/integrations")
    params["admin_section_redirects"] = redirects


@cache
def _has_source_registry() -> bool:
    """Whether panel-flowdash has the admin view's Sources section that ``source_registry`` fills."""
    try:
        return find_spec("panel_flowdash.sources") is not None
    except (ImportError, ValueError):
        return False


def _lumen_session(
    factory: Any, uploads: Uploads | None = None, data: bool = False, default_title: str | None = None,
    project_dir: Path | None = None, *, documents: Any = None,
) -> Any:
    """
    ``factory`` marking each session it serves as a Lumen app's, which shows
    the Lumen admin sections, and with ``data`` as one with the Data
    section, which leaves the catalog and the metrics out of the admin
    view; giving it the app's uploads; and serving it titled
    ``default_title`` where the server gives no title.

    A route that serves something other than an app, such as FlowDash's
    sign-in pages (``/no-access``, ``/invite/<id>``), is served as it is.
    """
    if not callable(factory):
        return factory

    def lumen_factory(*args: Any, **kwargs: Any) -> Any:
        import panel as pn

        doc = pn.state.curdoc
        if doc is not None and project_dir is not None:
            config.root = str(project_dir)
        if documents is None:
            serve_lumen(doc)
        if data:
            serve_data(doc)
        app = factory(*args, **kwargs)
        if not isinstance(app, FlowDashApp):
            unserve(doc)
            return app
        if default_title:
            _serve_titled(app, default_title)
        from .access import attach_access

        attach_access(app)
        if documents is not None:
            documents.attach(app, doc)
            return app
        require_tool_approval(app)
        if uploads is not None:
            uploads.attach(app)
            if _has_source_registry():
                from .source_registry import attach_source_registry

                attach_source_registry(app, uploads)
        attach_home(app, _add_data_action(app, uploads) if data else None, f"/{DATA_ROUTE}" if data else None)
        attach_answers(app)
        return app

    return lumen_factory


def _serve_titled(app: Any, name: str) -> None:
    """
    Serve ``app`` titled ``name`` where the server gives no title of its own.

    FlowDash names an app after the title it is served with when neither
    code nor the project file names it. Passing ``name`` as its title instead
    would count as a title given in code, which a title saved in
    Admin > Theme could no longer replace.

    This relies on a panel-flowdash detail that isn't public API: since
    fd#465, ``FlowDashApp.__init__`` replaces the page's bound ``server_doc``
    with a wrapper that picks the served title, so wrapping it again here
    runs first. If panel-flowdash moves that wrapping, embedded apps fall back
    to "FlowDash". Replace this with the public fallback title planned for
    panel-flowdash (a ``default_title`` parameter) once it ships.
    """
    from panel.io.resources import DEFAULT_TITLE

    page = app.__panel__()
    server_doc = page.server_doc

    def titled(doc=None, title=None, location=True):
        return server_doc(doc, title if title and title != DEFAULT_TITLE else name, location)

    page.server_doc = titled


def _add_data_action(app: Any, uploads: Uploads | None) -> Any:
    """
    The Ask home's "Add data" action for ``app``'s session: the Data
    section's Add data dialog, for someone who may add data there.
    """
    from panel_flowdash.home import DataAction

    from .access import is_admin

    if uploads is None or not (uploads.offered(app) or is_admin(app)):
        return None
    return DataAction(label="Add data", action=f"/{DATA_ROUTE}?add=1", icon="add")


# What add_text places for each kind; a call naming none is held back for any of them.
TEXT_IDS = {"heading": "Text/Heading", "markdown": "Text/Markdown", "divider": "Text/Divider"}
# What add_kpi and add_filter_control place besides Lumen's own nodes; lumen.agent,
# which needs pydantic-ai, names them too.
KPI_ID, DATA_ID = "Widgets/KPI", "Lumen/data"
CONTROL_IDS = ("Widgets/Select", "Widgets/MultiChoice", "Widgets/RangeSlider", "Widgets/DateRange")

# Lumen's agent tools that place components without FlowDash's add_node, with every
# component each may place, which the sensitive-component rules hold back.
COMPONENT_TOOLS: dict[str, tuple[str, ...]] = {
    "add_analysis": (ANALYSIS_ID,),
    "add_metric": (METRIC_ID,),
    # The source node too, which it places for a source the dashboard has none of yet
    "add_sql": (SQL_ID, SOURCE_ID),
    "add_chart": (VIEW_ID,),
    "add_table": (TABLE_VIEW_ID,),
    "add_map": (DECKGL_ID,),
    "add_text": tuple(TEXT_IDS.values()),
    "add_kpi": (KPI_ID, DATA_ID, AGGREGATE_ID),
    "add_filter_control": (FILTER_ID, *CONTROL_IDS),
}


def tool_components(tool: str, args: Mapping[str, Any] | None) -> tuple[str, ...]:
    """The components a call of ``tool`` with ``args`` may place."""
    if tool == "add_text" and isinstance(args, Mapping) and args.get("kind") in TEXT_IDS:
        return (TEXT_IDS[args["kind"]],)
    return COMPONENT_TOOLS.get(tool, ())


def tool_approval_rules(app: Any) -> list[Any]:
    """
    Rules holding back a call to one of ``COMPONENT_TOOLS`` while its
    component is sensitive in ``app``, as FlowDash would hold back placing
    it with ``add_node``. They ask FlowDash's policy at call time, so
    sensitive components changed in the admin view apply from the next
    call; a policy that cannot be asked asks for approval.
    """
    from panel_agents import ApprovalRule

    def placing_needs_approval(tool: str, args: Mapping[str, Any] | None) -> bool:
        policy = app.agent_session.approval_policy()
        return any(
            policy.requires_approval("add_node", {"component": component})
            for component in tool_components(tool, args)
        )

    return [
        ApprovalRule(tool, when=lambda args, tool=tool: placing_needs_approval(tool, args))
        for tool in COMPONENT_TOOLS
    ]


def require_tool_approval(app: Any) -> None:
    """Add ``tool_approval_rules`` to ``app``'s approval rules and its agent's runners."""
    session = app.agent_session
    if session is None:
        return
    app.agent_approval_rules = [*app.agent_approval_rules, *tool_approval_rules(app)]
    for runner in session.runners:
        runner.approval_policy = session.approval_policy()


def _working_project(directory: Path, context: Mapping[str, Any], strict: bool = False) -> Project:
    """
    The project file in the app's directory, where panel-flowdash's admin
    view writes one when none is given, with its sections loaded when first
    asked for, so one it gets wrong is reported where it is used. With
    ``strict`` an existing file is loaded in full and one that can't be
    read raises; only a missing file gives an empty project.
    """
    path = directory / PROJECT_FILE
    context = {**context, "project_dir": directory}
    if strict:
        if existing_project_file(path) is not None:
            reject_classic_spec(path)
            return load_project(path, context)
    elif existing_project_file(path) is not None:
        try:
            return load_project(path, context, lazy=True)
        except ProjectError as exc:
            logger.warning("Not reading the project file %s: %s", path, exc)
    return Project(str(path), context=context)
