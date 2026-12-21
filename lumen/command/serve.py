from __future__ import annotations

import argparse
import logging
import warnings

from pathlib import Path

import bokeh.command.subcommands.serve

from bokeh.settings import settings
from panel import config
from panel.command import Serve
from tornado.process import task_id

YAML_SUFFIXES = ('.yml', '.yaml')

_BUILD_SINGLE_HANDLER_APPLICATIONS = bokeh.command.subcommands.serve.build_single_handler_applications


def _shared_document_server() -> bool:
    return bool(
        config.reuse_sessions or config.session_key_func is not None or config.session_history or config.admin
        or config.nthreads is not None or config.autoreload
    )


class LumenServe(Serve):
    """
    Serves data files, folders, URLs and connection strings in a FlowDash
    app whose dashboards are built from Lumen's nodes. A YAML file among
    the paths is the app's project file.
    """

    _admin_link_prefix: str | None = None
    _documents = None
    _document_loop = None
    _local_documents = False
    _ssl = False

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        super().__init__(parser=parser)
        for action in parser._actions:
            if action.dest == "files":
                action.metavar = "DATA-OR-PROJECT"
                action.help = """
                Data files, folders, URLs or connection strings to serve, and at most one
                project file (flowdash.yaml). Without data the app serves the project's
                catalog, saved dashboards and uploads.
                """
            elif action.dest in ("args", "subpaths"):
                # Bokeh's script handler arguments are unused, and the app is always
                # served on every path below the root (see customize_applications).
                action.help = argparse.SUPPRESS
        group = parser.add_argument_group("Lumen")
        # FlowDash is what lumen serve serves; the flag is accepted so existing scripts keep working.
        group.add_argument("--flowdash", action="store_true", help=argparse.SUPPRESS)
        group.add_argument(
            "--documents", metavar="DIR", action="append",
            help="Ask about PDFs in one trusted local folder. Requires one --agent-model and a dedicated loopback server.",
        )
        group.add_argument(
            "--db-path",
            help="The SQLite database dashboards are saved in (default: dashboards.db).",
        )
        group.add_argument(
            "--project",
            action="append",
            metavar="FILE",
            help="""
            The project file (flowdash.yaml) whose sections configure the app: its catalog,
            metrics, analyses, access rules and models. A YAML file among the served paths
            is taken as the project file too. Defaults to flowdash.yaml next to the data
            files, or else in the working directory, if there is one.
            """,
        )
        group.add_argument(
            "--upload-dir",
            metavar="DIR",
            help="""
            Where files people upload are kept (default: an uploads folder next to the
            project file). Uploads are off until an admin turns them on under Admin, Uploads.
            """,
        )
        group.add_argument(
            "--analysis",
            action="append",
            metavar="MODULE[:NAME]",
            help="""
            A Lumen Analysis dashboards and the agent may run, as 'module:Name' or
            'path/to/file.py:Name', or a module or file alone for every Analysis it
            defines. Repeat it for more. The project file's analyses: section gives
            them access rules.
            """,
        )
        group.add_argument(
            "--agent-model",
            action="append",
            metavar="MODEL[=LABEL]",
            help="""
            A pydantic-ai model for Lumen's agents, e.g. 'openai:gpt-6-luna'. Repeat it,
            or separate models with commas, to let people pick the model in the chat; the
            first is the default and 'openai:gpt-6-luna=Luna' names one 'Luna' in the
            picker. Without it, or models in the project file's ai: section, the app has
            no agent.
            """,
        )

    def _document_routes(self, args):
        from panel_flowdash.agent import parse_models

        from ..flowdash.documents import document_routes
        from ..flowdash.project import PROJECT_FILE, existing_project_file

        # Opt in to server options rather than inheriting new ways to mount apps,
        # proxy requests, persist sessions or change the server after this check.
        allowed = {"address", "agent_model", "documents", "files", "flowdash", "port", "show"}
        extra = any(
            action.dest not in allowed and getattr(args, action.dest, action.default) != action.default
            for action in self.parser._actions
        )
        if (
            extra or args.files or args.address not in (None, "localhost", "127.0.0.1")
            or config.basic_auth or config.oauth_provider or config.authorize_callback
            or _shared_document_server()
            or settings.auth_module() or settings.allowed_ws_origin()
            or settings.ssl_certfile() or settings.ssl_keyfile() or settings.sign_sessions()
        ):
            raise ValueError(
                "--documents needs a dedicated single-user loopback server. Use only --agent-model, "
                "--port and --show, without other data, authentication, proxies or shared sessions."
            )
        if existing_project_file(Path(PROJECT_FILE)) is not None:
            raise ValueError("Run --documents outside a FlowDash project, in a directory without flowdash.yaml.")
        models = parse_models(args.agent_model, source="--agent-model")
        if len(args.documents) != 1 or len(models) != 1:
            raise ValueError("Give one --documents folder and one --agent-model.")
        args.address = "127.0.0.1"
        return document_routes(args.documents[0], models[0]["id"])

    def invoke(self, args: argparse.Namespace) -> bool:
        from panel.io.application import build_applications

        self._documents = self._document_loop = None
        if args.flowdash:
            warnings.warn(
                "--flowdash is no longer needed: lumen serve serves the FlowDash app.",
                FutureWarning, stacklevel=2,
            )

        self._local_documents = bool(args.documents)
        if self._local_documents:
            self._flowdash_apps = build_applications(self._document_routes(args), location=False)
            self._admin_link_prefix = None
            return self._serve(args)

        from panel.command.serve import parse_vars
        from panel_flowdash.admin import project_admins

        from ..flowdash.analysis import import_analyses
        from ..flowdash.app import build_project_routes, data_path
        from ..flowdash.project import (
            DOCUMENT_SERVICE, PROJECT_FILE, existing_project_file,
            project_beside,
        )

        paths = [str(path) for path in args.files or []]
        yaml_paths = [path for path in paths if Path(path).suffix.lower() in YAML_SUFFIXES]
        cwd = Path.cwd()
        data = [data_path(path, cwd) for path in paths if path not in yaml_paths]
        projects = [*(args.project or []), *yaml_paths]
        if len(projects) > 1:
            raise ValueError("Serve one project file: give it as --project or as the one YAML path.")
        project = projects[0] if projects else None
        if project is not None and existing_project_file(Path(project)) is None:
            raise ValueError(f"The project file {project} does not exist.")
        # Configured as the base command configures it later, so the project file is logged now.
        logging.basicConfig(format=args.log_format, filename=args.log_file)
        logging.getLogger("lumen").setLevel(settings.py_log_level(args.log_level) or logging.INFO)
        if project is None:
            working = cwd / PROJECT_FILE
            # Read like a given project file, so that one it can't read stops the server
            # rather than serving the app without the access rules it sets.
            project = project_beside(data) or existing_project_file(working)
        if project is not None:
            logging.getLogger("lumen.flowdash").info("Reading the project file %s", project)
        analyses = import_analyses(args.analysis) if args.analysis else None
        prefix = (args.prefix or "").strip("/")
        url_prefix = f"/{prefix}" if prefix else ""
        routes, loaded = build_project_routes(
            data, db_path=args.db_path, agent_model=args.agent_model, project=project,
            upload_dir=args.upload_dir, analyses=analyses, strict_project=True,
            static_roots=tuple(parse_vars(args.static_dirs or []).values()),
            url_prefix=url_prefix,
        )
        self._documents = loaded.context.get(DOCUMENT_SERVICE)
        if self._documents and (
            _shared_document_server() or args.reuse_sessions or args.warm or args.num_procs != 1
            or getattr(args, "num_threads", None) is not None or args.dev or args.autoreload or args.admin
            or args.session_history or getattr(args, "rest_session_info", False)
            or getattr(args, "rest_provider", None) or getattr(args, "server", "tornado") != "tornado"
            or getattr(args, "plugins", None)
        ):
            raise ValueError(
                "Hosted documents require a dedicated single-threaded Tornado process without "
                "session reuse, warmup, reload, admin, session history, REST or plugins."
            )
        self._flowdash_apps = build_applications(routes, location=True)
        self._admin_link_prefix = None
        if not project_admins(loaded):
            from panel_flowdash.admin import admin_token

            # Printed from customize_server, once the server is bound to its port; the app
            # would print only the path on the first visit. The token is made here, before
            # Bokeh forks --num-procs workers, so that every worker accepts the same link.
            admin_token()
            self._admin_link_prefix = url_prefix
        return self._serve(args)

    def _serve(self, args):
        # The base command would read the data files as apps; the routes above serve them.
        bokeh.command.subcommands.serve.build_single_handler_applications = _BUILD_SINGLE_HANDLER_APPLICATIONS
        args.files = []
        args.args = None
        try:
            return super().invoke(args)
        finally:
            if self._document_loop is not None:
                self._document_loop.run_sync(self._documents.close)

    def customize_applications(self, args, applications):
        if self._local_documents:
            # The document chat is one locked-down page at the root.
            return self._flowdash_apps
        # The app reads its page from the URL (/asset/<id>, /data, /no-access...),
        # so it is served on every path below the root, as flowdash serve does.
        args.subpaths = []
        return super().customize_applications(args, self._flowdash_apps)

    def customize_kwargs(self, args, server_kwargs):
        from bokeh.embed.bundle import extension_dirs
        from bokeh.server.views.multi_root_static_handler import (
            MultiRootStaticHandler,
        )
        from panel_flowdash.routing import trailing_slash_redirect

        kwargs = super().customize_kwargs(args, server_kwargs)
        # Resolved by Bokeh from --ssl-certfile or BOKEH_SSL_CERTFILE.
        self._ssl = bool(kwargs.get("ssl_certfile"))
        if self._local_documents:
            return kwargs
        if self._documents is not None:
            from ..flowdash.documents_routes import document_patterns

            kwargs["extra_patterns"].extend(document_patterns(self._documents))
        # Dashboard pages live below the root, e.g. /asset/<id>, and load
        # extension resources relative to it.
        kwargs["extra_patterns"].extend([
            (r"/.+/static/extensions/(.*)", MultiRootStaticHandler, dict(root=extension_dirs)),
            trailing_slash_redirect(),
        ])
        return kwargs

    def customize_server(self, server):
        from panel_flowdash.routing import claim_components_endpoints

        server = super().customize_server(server)
        if not self._local_documents and (tornado_app := getattr(server, "_tornado", None)) is not None:
            claim_components_endpoints(tornado_app)
        if self._documents is not None:
            self._document_loop = server.io_loop
            self._document_loop.run_sync(self._documents.start)
        # With --num-procs every forked worker gets here; the first one prints the link.
        if self._admin_link_prefix is not None and not task_id():
            from panel_flowdash.admin import show_admin_link
            from panel_flowdash.command import server_base_url

            show_admin_link(
                server_base_url(server.address, server.port, ssl=self._ssl, prefix=self._admin_link_prefix)
            )
        return server
