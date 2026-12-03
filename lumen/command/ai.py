from __future__ import annotations

import argparse
import inspect
import json
import logging
import shutil
import sys
import traceback

from pathlib import Path
from textwrap import dedent

import bokeh.command.subcommands.serve

from bokeh.application.handlers.code import CodeHandler
from bokeh.command.util import die
from bokeh.settings import settings
from panel.command import Serve, transform_cmds
from panel.io.application import Application
from tornado.process import task_id

try:
    from ..ai.config import THIS_DIR
except ImportError as e:
    print(f'You need to install Lumen AI with "pip install lumen": {e}')  # noqa: T201
    sys.exit(1)

from .. import __version__
from ..ai import agents as lumen_agents, llm as lumen_llms  # Aliased here
from ..ai.llm import (
    LLM_PROVIDERS, PROVIDER_ENV_VARS, get_available_llm, llm_class,
    local_cli_providers, ollama_models, provider_name, quiet_retry_log,
)
from ..ai.utils import parse_huggingface_url, render_template
from . import YAML_SUFFIXES

CMD_DIR = THIS_DIR / ".." / "command"

# Captured before any invoke() call can monkeypatch it, so the yaml-routing
# branch below can restore it even after a prior in-process invoke() call
# left the AIHandler-backed override installed.
_ORIGINAL_BUILD_SINGLE_HANDLER_APPLICATIONS = (
    bokeh.command.subcommands.serve.build_single_handler_applications
)


# Options of the Lumen AI explorer that the FlowDash app does not use.
_LUMEN_AI_OPTIONS = (
    "provider", "api_key", "provider_endpoint", "validation_mode", "temperature", "agents",
    "model", "model_kwargs", "llm_model_url", "logfire_tags",
)


class LumenAIServe(Serve):
    """Extended Serve command that handles both Panel/Bokeh and Lumen AI arguments"""

    _admin_link_prefix: str | None = None
    _ssl = False

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        super().__init__(parser=parser)
        self.add_lumen_arguments(parser)

    def add_lumen_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add Lumen AI specific arguments to the parser"""
        group = parser.add_argument_group("Lumen AI Configuration")
        group.add_argument(
            "--provider",
            choices=list(LLM_PROVIDERS.keys()),
            help="LLM provider (auto-detected from environment variables if not specified)",
        )
        group.add_argument("--api-key", help="API key for the LLM provider")
        group.add_argument("--provider-endpoint", help="Custom endpoint for the LLM provider")
        group.add_argument("--validation-mode", help="Validation mode for the LLM")
        group.add_argument("--temperature", type=float, help="Temperature for the LLM")
        group.add_argument("--agents", nargs="+", help="Additional agents to include")
        group.add_argument(
            "--model",
            type=str,
            help="Model name to use (sets model in model_kwargs['default']). Example: --model 'qwen3.5:9b'",
        )
        group.add_argument(
            "--model-kwargs",
            type=str,
            help="JSON string of model keyword arguments for the LLM. Example: --model-kwargs '{\"sql\": {\"model\": \"gpt-5.6-luna\"}}'",
        )
        group.add_argument(
            "--llm-model-url",
            type=str,
            help="""
            Huggingface URL to the GGUF file and model kwargs as query params.
            Example --llm-model-url 'https://huggingface.co/RE/PO/blob/main/FILE.gguf?chat_format=chat_format'
            """,
        )
        group.add_argument(
            "--logfire-tags",
            nargs="*",
            help="Tags for logfire logging. If provided, enables logfire logging with the specified tags.",
        )
        group.add_argument(
            "--code-execution",
            choices=["hidden", "disabled", "prompt", "llm", "allow"],
            default="hidden",
            help="""
            Code execution mode for generating Vega-Lite specs via Altair code.
            Controls whether the code execution selector appears in the UI preferences:
            - hidden: Do not show code execution option in preferences (default)
            - disabled: Show selector, but default to no code execution (Vega-Lite spec only)
            - prompt: Show selector, default to prompting user for permission to execute
            - llm: Show selector, default to LLM-validated code execution
            - allow: Show selector, default to executing code without confirmation

            WARNING: The 'prompt', 'llm', and 'allow' modes execute LLM-generated code and
            must NEVER be enabled in production environments with access to secrets, credentials,
            or sensitive data.
            """,
        )
        flowdash = parser.add_argument_group("FlowDash (experimental)")
        flowdash.add_argument(
            "--flowdash",
            action="store_true",
            help="""
            Serve the data in a FlowDash app whose dashboards are built from Lumen's nodes,
            instead of the Lumen AI explorer. Experimental.
            """,
        )
        flowdash.add_argument(
            "--db-path",
            help="With --flowdash, the SQLite database dashboards are saved in (default: dashboards.db).",
        )
        flowdash.add_argument(
            "--project",
            metavar="FILE",
            help="""
            With --flowdash, the project file whose metrics: section defines the metrics
            dashboards and the agent may use. Defaults to flowdash.yaml next to the data
            files, if there is one.
            """,
        )
        flowdash.add_argument(
            "--upload-dir",
            metavar="DIR",
            help="""
            With --flowdash, where files people upload are kept (default: an uploads
            folder next to the project file). Uploads are off until an admin turns them
            on under Admin, Uploads.
            """,
        )
        flowdash.add_argument(
            "--analysis",
            action="append",
            metavar="MODULE[:NAME]",
            help="""
            With --flowdash, a Lumen Analysis dashboards and the agent may run, as
            'module:Name' or 'path/to/file.py:Name', or a module or file alone for
            every Analysis it defines. Repeat it for more. The project file's
            analyses: section gives them access rules.
            """,
        )
        flowdash.add_argument(
            "--agent-model",
            action="append",
            metavar="MODEL[=LABEL]",
            help="""
            With --flowdash, a pydantic-ai model for Lumen's FlowDash agent, e.g.
            'openai:gpt-6-luna'. Repeat it, or separate models with commas, to let
            people pick the model in the chat; the first is the default and
            'openai:gpt-6-luna=Luna' names one 'Luna' in the picker. Without it the
            app has no agent.
            """,
        )

    def invoke(self, args: argparse.Namespace) -> bool:
        """Override invoke to handle both sets of arguments"""
        paths = args.files or []
        self._flowdash_apps = None
        self._admin_link_prefix = None
        if getattr(args, "flowdash", False):
            return self._invoke_flowdash(args, paths)
        if any(getattr(args, name, None) for name in ("db_path", "agent_model", "analysis", "project", "upload_dir")):
            raise ValueError("--db-path, --agent-model, --analysis, --upload-dir and --project only apply with --flowdash.")
        if paths and all(Path(path).suffix.lower() in YAML_SUFFIXES for path in paths):
            # A YAML dashboard spec needs no LLM provider; let Serve.invoke route it.
            # Restore the original builder in case a prior invoke() call in this
            # same process left the AIHandler-backed closure installed below (#1780).
            bokeh.command.subcommands.serve.build_single_handler_applications = (
                _ORIGINAL_BUILD_SINGLE_HANDLER_APPLICATIONS
            )
            return super().invoke(args)

        provider = args.provider
        llm_model_url = args.llm_model_url
        provider_cls = None
        if llm_model_url and provider and provider != "llama-cpp":
            raise ValueError(
                f"Cannot specify both --llm-model-url and --provider {provider!r}. "
                f"Use --llm-model-url to load a model from HuggingFace."
            )
        elif llm_model_url:
            provider = "llama-cpp"
        elif not provider:
            provider_cls = get_available_llm()
            if provider_cls is not None:
                # Name the provider so every session uses it instead of detecting again.
                provider = provider_name(provider_cls)
                print(  # noqa: T201
                    f"Using {provider_cls.display_name} because {PROVIDER_ENV_VARS[provider]} is set; "
                    "pass --provider to choose another."
                )

        if provider is None:
            clis = local_cli_providers()
            ready = ", ".join(f"--provider {provider_name(cls)}" for cls, signed_in in clis.items() if signed_in)
            unready = ", ".join(f"--provider {provider_name(cls)}" for cls, signed_in in clis.items() if not signed_in)
            cli_options = (
                (f"- Use a coding CLI you are signed in to: {ready}\n" if ready else "")
                + (f"- Sign in to one of these coding CLIs first: {unready}\n" if unready else "")
            )
            ollama_model = lumen_llms.Ollama.param.model_kwargs.default["default"]["model"]
            pulled = ollama_models()
            if pulled:
                ollama_option = f"- Use a model you pulled in Ollama: --provider ollama --model {pulled[0]}\n"
            elif pulled is None:
                ollama_option = f"- Run models locally: install Ollama, then `ollama pull {ollama_model}`\n"
            else:
                ollama_option = f"- Ollama is running with no models: `ollama pull {ollama_model}`\n"
            die(
                "No LLM provider found: no API key is set.\n"
                "Pick one of these to get started:\n\n"
                "- Free models, no signup: --provider kilo\n"
                f"{cli_options}"
                "- Set an API key, e.g. OPENAI_API_KEY, ANTHROPIC_API_KEY or GEMINI_API_KEY\n"
                "- Use an OpenAI-compatible server: --provider openai --provider-endpoint URL\n"
                f"{ollama_option}\n"
                "Docs: https://lumen.holoviz.org/configuration/llm_providers/"
            )

        api_key = args.api_key
        endpoint = args.provider_endpoint
        mode = args.validation_mode
        temperature = args.temperature
        agents = args.agents
        log_level = args.log_level
        if (log_level or "").lower() not in ("debug", "trace"):
            quiet_retry_log()
        logfire_tags = getattr(args, 'logfire_tags', None)
        model = getattr(args, 'model', None)
        code_execution = getattr(args, 'code_execution', 'hide')

        if provider_cls is None:
            provider_cls = llm_class(provider)

        model_kwargs = None
        if args.model_kwargs or llm_model_url or model:
            model_kwargs = {}
            if args.model_kwargs:
                try:
                    model_kwargs = json.loads(args.model_kwargs)
                except json.JSONDecodeError as e:
                    die(f"Invalid JSON format for --model-kwargs: {e}\n"
                        f"Ensure the argument is properly escaped. Example: --model-kwargs '{{\"key\": \"value\"}}'")

            # Handle --model argument
            if model:
                if 'default' not in model_kwargs:
                    model_kwargs['default'] = {}
                model_kwargs['default']['model'] = model

            # Handle huggingface URL if provided
            if llm_model_url:
                try:
                    repo_id, filename, query_kwargs = parse_huggingface_url(llm_model_url)
                    # Initialize default dict if not exists
                    if 'default' not in model_kwargs:
                        model_kwargs['default'] = {}
                    model_kwargs['default'].update({
                        'repo_id': repo_id,
                        'filename': filename,
                        **query_kwargs
                    })
                except ValueError as e:
                    die(str(e))
        if issubclass(provider_cls, lumen_llms.LlmCli):
            executable = provider_cls.param.executable.default
            if not shutil.which(executable):
                die(
                    f"`{executable}` was not found on your PATH. Install "
                    f"{provider_cls.display_name} and sign in, or choose another --provider."
                )
            if provider_cls.signed_in() is False:
                die(
                    f"{provider_cls.display_name} reports no signed-in user. Sign in to "
                    f"`{executable}` first, or choose another --provider."
                )
        elif provider_cls is lumen_llms.Ollama:
            _warn_if_ollama_not_ready(endpoint, model_kwargs)
        provider_cls.warmup(model_kwargs)

        agent_classes = [
            (name, cls) for name, cls in inspect.getmembers(lumen_agents, inspect.isclass)
            if issubclass(cls, lumen_agents.Agent) and cls is not lumen_agents.Agent
        ]
        agent_class_names = {name.lower(): name for name, cls in agent_classes}

        if agents:
            # Adjust agent names to match the class names, case-insensitively
            agents = [
                agent_class_names.get(agent.lower()) or
                agent_class_names.get(f"{agent.lower()}agent") or
                agent
                for agent in agents
            ]

        def build_single_handler_applications(
            paths: list[str], argvs: dict[str, list[str]] | None = None
        ) -> dict[str, Application]:
            kwargs = dict(
                provider=provider,
                api_key=api_key,
                temperature=temperature,
                endpoint=endpoint,
                mode=mode,
                agents=agents,
                log_level=log_level,
                model_kwargs=model_kwargs,
                logfire_tags=logfire_tags,
                code_execution=code_execution,
            )
            kwargs = {k: v for k, v in kwargs.items() if v is not None}
            handler = AIHandler(paths, **kwargs)
            if handler.failed:
                raise RuntimeError(
                    f"Error loading {paths}:\n\n{handler.error}\n{handler.error_detail}"
                )
            return {"/lumen_ai": Application(handler)}

        bokeh.command.subcommands.serve.build_single_handler_applications = (
            build_single_handler_applications
        )

        return super().invoke(args)


    def _invoke_flowdash(self, args: argparse.Namespace, paths: list[str]) -> bool:
        if any(Path(path).suffix.lower() in YAML_SUFFIXES for path in paths):
            raise ValueError("--flowdash serves data files; serve a Lumen YAML dashboard without it.")
        ignored = [
            f"--{name.replace('_', '-')}" for name in _LUMEN_AI_OPTIONS if getattr(args, name, None) is not None
        ]
        if ignored:
            raise ValueError(
                f"{', '.join(ignored)} {'configures' if len(ignored) == 1 else 'configure'} the Lumen AI "
                f"explorer and {'does' if len(ignored) == 1 else 'do'} not apply with --flowdash; "
                "give the agent's model with --agent-model."
            )
        from panel.io.application import build_applications

        from ..flowdash.analysis import import_analyses
        from ..flowdash.app import build_routes, project_title
        from ..flowdash.project import PROJECT_FILE, project_beside

        data = [path for path in paths if path != "no_data"]
        # Configured as the base command configures it later, so the project file is logged now.
        logging.basicConfig(format=args.log_format, filename=args.log_file)
        logging.getLogger("lumen").setLevel(settings.py_log_level(args.log_level) or logging.INFO)
        project = getattr(args, "project", None) or project_beside(data)
        if project is not None:
            logging.getLogger("lumen.flowdash").info("Reading the project file %s", project)
        analyses = import_analyses(args.analysis) if getattr(args, "analysis", None) else None
        routes = build_routes(
            data, db_path=args.db_path, agent_model=args.agent_model, project=project,
            upload_dir=getattr(args, "upload_dir", None), analyses=analyses,
        )
        self._flowdash_apps = build_applications(
            routes, title=project_title(project or Path.cwd() / PROJECT_FILE) or "Lumen", location=True,
        )
        if not _flowdash_admins(project):
            from panel_flowdash.admin.access import admin_token

            # Printed from customize_server, once the server is bound to its port; the app
            # would print only the path on the first visit. The token is made here, before
            # Bokeh forks --num-procs workers, so that every worker accepts the same link.
            admin_token()
            self._admin_link_prefix = "/" + args.prefix.strip("/") if getattr(args, "prefix", None) else ""
        # The base command would read the data files as apps; the routes above serve them.
        bokeh.command.subcommands.serve.build_single_handler_applications = (
            _ORIGINAL_BUILD_SINGLE_HANDLER_APPLICATIONS
        )
        args.files = []
        args.args = None
        return super().invoke(args)

    def customize_applications(self, args, applications):
        if getattr(self, "_flowdash_apps", None):
            return self._flowdash_apps
        return super().customize_applications(args, applications)

    def customize_kwargs(self, args, server_kwargs):
        kwargs = super().customize_kwargs(args, server_kwargs)
        # Resolved by Bokeh from --ssl-certfile or BOKEH_SSL_CERTFILE.
        self._ssl = bool(kwargs.get("ssl_certfile"))
        if getattr(self, "_flowdash_apps", None):
            from bokeh.embed.bundle import extension_dirs
            from bokeh.server.views.multi_root_static_handler import (
                MultiRootStaticHandler,
            )

            # Dashboard pages live below the root, e.g. /asset/<id>, and load
            # extension resources relative to it.
            kwargs["extra_patterns"].append(
                (r"/.+/static/extensions/(.*)", MultiRootStaticHandler, dict(root=extension_dirs))
            )
        return kwargs

    def customize_server(self, server):
        server = super().customize_server(server)
        # With --num-procs every forked worker gets here; the first one prints the link.
        if self._admin_link_prefix is not None and not task_id():
            from panel_flowdash.admin.access import show_admin_link
            from panel_flowdash.command.serve import server_base_url

            show_admin_link(
                server_base_url(server.address, server.port, ssl=self._ssl, prefix=self._admin_link_prefix)
            )
        return server


def _flowdash_admins(project: Path | None) -> list[str]:
    """The admins the FlowDash project file names; the working directory's when none is given."""
    from panel_flowdash.admin.sections import project_admins
    from panel_flowdash.project import (
        PROJECT_FILE, Project, ProjectError, _parse,
    )

    path = Path(project) if project is not None else Path.cwd() / PROJECT_FILE
    try:
        data, positions = _parse(path.read_text(encoding="utf-8"), str(path))
    except (OSError, UnicodeDecodeError, ProjectError):
        return []
    return project_admins(Project(str(path), data, positions, {}))


def _warn_if_ollama_not_ready(endpoint: str | None, model_kwargs: dict | None) -> None:
    """Warn when the Ollama server is unreachable or lacks the requested model."""
    model = (model_kwargs or {}).get("default", {}).get("model") or (
        lumen_llms.Ollama.param.model_kwargs.default["default"]["model"]
    )
    pulled = ollama_models(endpoint)
    if pulled is None:
        url = endpoint or lumen_llms.Ollama.param.endpoint.default
        print(f"Warning: Could not reach Ollama at {url}. Start it with `ollama serve`.")  # noqa: T201
    elif model not in pulled and f"{model}:latest" not in pulled:
        alternative = f", or use --model {pulled[0]}" if pulled else ""
        print(f"Warning: Ollama has no model {model!r}. Run `ollama pull {model}`{alternative}.")  # noqa: T201


class AIHandler(CodeHandler):
    """Handler for Lumen AI applications"""

    def __init__(
        self,
        tables: list[str],
        provider: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        endpoint: str | None = None,
        mode: str | None = None,
        agents: list[str] | None = None,
        log_level: str = "INFO",
        model_kwargs: dict | None = None,
        logfire_tags: list[str] | None = None,
        code_execution: str = "hidden",
        **kwargs,
    ) -> None:
        for table_path in tables:
            if table_path == "no_data":
                continue

            # Skip validation for non-local sources (e.g. URLs, DB connection strings)
            if "://" in table_path or table_path.startswith(
                ("sqlite:", "postgresql:", "mysql:", "mssql:", "oracle:", "duckdb:")
            ):
                continue

            path = Path(table_path)
            if not path.exists():
                raise FileNotFoundError(f"Table file not found: {table_path}")
            if path.is_dir() and not table_path.endswith('.zarr'):
                raise ValueError(
                    f"Table path is a directory: {table_path}. "
                    "Only .zarr directories are supported."
                )
            if not path.is_file() and not path.is_dir():
                raise ValueError(f"Table path is not a file: {table_path}")

        source = self._build_source_code(
            tables=tables,
            provider=provider,
            api_key=api_key,
            temperature=temperature,
            endpoint=endpoint,
            mode=mode,
            agents=agents,
            log_level=log_level,
            model_kwargs=model_kwargs,
            logfire_tags=logfire_tags,
            code_execution=code_execution,
        )
        super().__init__(filename="lumen_ai.py", source=source, **kwargs)

    def _build_source_code(self, tables: list[str], **config) -> str:
        """Build source code with configuration"""
        # Only include llm_provider in context if a provider was explicitly specified
        provider = config.get('provider')

        context = {
            "tables": [repr(t) for t in tables],
            "api_key": config.get("api_key"),
            "endpoint": config.get("endpoint"),
            "mode": config.get("mode"),
            "agents": config.get("agents"),
            "log_level": config["log_level"],
            "temperature": config.get("temperature"),
            "model_kwargs": config.get('model_kwargs') or {},
            "logfire_tags": config.get("logfire_tags"),
            "code_execution": config.get("code_execution"),
        }

        # Only add llm_provider if explicitly specified
        if provider is not None:
            if provider not in LLM_PROVIDERS:
                available_providers = list(LLM_PROVIDERS.keys())
                raise ValueError(
                    f"Unknown provider '{provider}'. Available providers: {available_providers}"
                )
            context["llm_provider"] = LLM_PROVIDERS[provider]

        context = {k: v for k, v in context.items() if v is not None}

        source = render_template(
            CMD_DIR / "app.py.jinja2", relative_to=CMD_DIR, **context
        ).replace("\n\n", "\n").strip()

        print(f"\033[93mGenerated source code:\n```python\n{source}\n```\033[0m\n")  # noqa: T201 for reusability
        return source


def main(args=None):
    parser = argparse.ArgumentParser(
        prog="lumen-ai",
        description=dedent("""\
            Lumen AI - Launch Lumen AI applications with customizable LLM configuration.
            To start the application without any data, simply run 'lumen-ai' with no additional arguments.

            First time running Lumen AI take a look at getting started documentation:
            https://lumen.holoviz.org/getting_started/launching_lumen/

            Found a Bug or Have a Feature Request?
            Open an issue at: https://github.com/holoviz/lumen/issues

            Have a Question?
            Ask on our Discord chat server: https://discord.gg/rb6gPXbdAr

            Need Help?
            Ask a question on our forum: https://discourse.holoviz.org
        """),
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="See '<command> --help' to read about a specific subcommand.",
    )

    parser.add_argument("-v", "--version", action="version", version=f"Lumen AI {__version__}")

    subs = parser.add_subparsers(help="Sub-commands", dest="command")

    serve_parser = subs.add_parser(
        Serve.name, help="Run a bokeh server to serve the Lumen AI application."
    )
    serve_command = LumenAIServe(parser=serve_parser)
    serve_parser.set_defaults(invoke=serve_command.invoke)

    if len(sys.argv) > 1 and sys.argv[1] in ("--help", "-h"):
        args = parser.parse_args(sys.argv[1:])
        args.invoke(args)
        sys.exit()

    if len(sys.argv) == 1:
        sys.argv.extend(["serve", "no_data"])

    sys.argv = transform_cmds(sys.argv)
    args = parser.parse_args(sys.argv[1:])

    if not hasattr(args, "invoke"):
        parser.print_help()
        sys.exit(1)

    try:
        ret = args.invoke(args)
    except Exception as e:
        levels = logging.getLevelNamesMapping()
        if levels.get((args.log_level or 'warn').upper(), 30) < 20:
            traceback.print_exc()
        die(str(e))

    if ret is False:
        sys.exit(1)
    elif ret is not True and isinstance(ret, int) and ret != 0:
        sys.exit(ret)


if __name__ == "__main__":
    main()
