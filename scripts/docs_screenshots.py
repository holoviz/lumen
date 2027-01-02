"""Capture reproducible light and dark screenshots for the Lumen 2.0 docs.

Uses headless bundled Chromium at 1440x900, device scale 2, and writes WebP
files under ``docs/assets/images/<section>/``. Later docs PRs register one
capture function per section in ``SECTIONS``.

    export OPENROUTER_API_KEY=...
    pixi run -e test-ui python scripts/docs_screenshots.py --section get-started
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import (
    Browser, Page, TimeoutError as PlaywrightTimeout, expect, sync_playwright,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "images"
NYC_FLIGHTS = ROOT / "examples" / "flowdash" / "nyc_flights"
EXAMPLE_DOCS = ROOT / "examples" / "documents"
PENGUINS_URL = "https://datasets.holoviz.org/penguins/v1/penguins.csv"

VIEWPORT = {"width": 1440, "height": 900}
DEVICE_SCALE = 2
FORBIDDEN_PORTS = frozenset({5070, 5080, 5081, 5090, 5097, 5098})
BROWSER_ARGS = [
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
    "--ignore-gpu-blocklist",
]

NYC_QUESTION = (
    "Which airline had the worst on-time departure rate at LaGuardia in July 2013, "
    "and how does that compare with its rate across the whole year?"
)
DOCS_QUESTION = (
    "According to page 1 of usgs-mcs2025-rare-earths.pdf, what was U.S. domestic production "
    "in 2024? Quote the exact sentence."
)


@dataclass(frozen=True)
class CaptureConfig:
    model: str
    out_dir: Path
    only: frozenset[str] = frozenset()
    quality: int = 88

    def want(self, group: str) -> bool:
        return not self.only or group in self.only


def free_port() -> int:
    """Return an ephemeral loopback port that avoids the live demo ports."""
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port not in FORBIDDEN_PORTS:
            return port
    raise RuntimeError("Could not allocate a free loopback port")


def wait_for_server(url: str, proc: subprocess.Popen | None = None, timeout: float = 120.0) -> None:
    """Wait until ``url`` responds with an HTTP status, or raise on exit/timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Server exited early with code {proc.returncode}:\n{stderr}")
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except urllib.error.HTTPError:
            # A redirect or 401/302 login response still means the server is up.
            return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"Server did not become ready at {url} within {timeout:.0f}s")


def save_webp(target, path: Path, quality: int = 88) -> Path:
    """Capture a Playwright Page or Locator directly to a WebP file via Pillow."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = target.screenshot(type="png", animations="disabled", timeout=120_000)
    with Image.open(io.BytesIO(raw)) as img:
        img.save(path, format="WEBP", quality=quality, method=6)
    try:
        label = path.relative_to(ROOT)
    except ValueError:
        label = path
    sys.stdout.write(f"wrote {label}\n")
    sys.stdout.flush()
    return path


def _lumen_bin() -> str:
    return shutil.which("lumen", path=str(Path(sys.executable).parent)) or "lumen"


@contextmanager
def launch_server(cmd: list[str], cwd: Path, url: str, env: dict[str, str] | None = None):
    """Start a subprocess server, wait for it, and always terminate it cleanly."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        wait_for_server(url, proc=proc)
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _body_luma(page: Page) -> float:
    return float(page.evaluate("""() => {
        const bg = getComputedStyle(document.body).backgroundColor;
        const m = bg.match(/\\d+/g);
        if (!m) return 255;
        return 0.2126 * Number(m[0]) + 0.7152 * Number(m[1]) + 0.0722 * Number(m[2]);
    }"""))


def _apply_scheme(page: Page, scheme: str) -> None:
    """Ensure the app matches ``scheme`` even if FlowDash defaults to light."""
    page.emulate_media(color_scheme=scheme)
    # Wait for the app shell to finish rendering, then toggle if the background
    # does not match the requested color scheme.
    page.wait_for_timeout(1200)
    bg_luma = _body_luma(page)
    want_dark = scheme == "dark"
    if (bg_luma < 128) != want_dark:
        toggle = page.locator(
            'button[aria-label*="theme" i], button[aria-label*="dark" i], '
            'button[aria-label*="light" i], button[title*="theme" i], '
            'button[title*="dark" i], button[title*="light" i]'
        ).filter(visible=True).first
        if not toggle.count():
            raise RuntimeError(f"Could not find a theme toggle to switch to {scheme!r} mode (body luma={bg_luma:.1f})")
        toggle.click()
        page.wait_for_timeout(1200)
        bg_luma = _body_luma(page)
        if (bg_luma < 128) != want_dark:
            raise RuntimeError(f"Theme did not switch to {scheme!r} mode after toggling (body luma={bg_luma:.1f})")


def _login_basic_auth(page: Page, base: str, username: str, password: str) -> None:
    """Sign in through Panel's basic-auth login form."""
    page.goto(base, wait_until="domcontentloaded")
    user_input = page.locator('input[name="username"], input[id="username"]').first
    user_input.wait_for(state="visible", timeout=30_000)
    user_input.fill(username)
    page.locator('input[name="password"], input[id="password"]').first.fill(password)
    page.locator('button[type="submit"], input[type="submit"]').first.click()
    page.wait_for_url(re.compile(rf"^{re.escape(base)}/(?!login)"), timeout=30_000)
    page.wait_for_timeout(3000)


def _capture_penguins_home(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """T1: Ask home over penguins.csv."""
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    written: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            _lumen_bin(), "serve", PENGUINS_URL,
            "--agent-model", cfg.model,
            "--port", str(port),
            "--address", "127.0.0.1",
            "--db-path", str(Path(tmp) / "dashboards.db"),
        ]
        with launch_server(cmd, cwd=Path(tmp), url=f"{base}/"):
            for scheme in ("light", "dark"):
                ctx = browser.new_context(
                    viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme=scheme,
                )
                page = ctx.new_page()
                page.goto(f"{base}/", wait_until="domcontentloaded")
                page.get_by_placeholder(re.compile("Ask a question", re.I)).first.wait_for(timeout=45_000)
                page.wait_for_timeout(4000)
                _apply_scheme(page, scheme)
                written.append(save_webp(page, section_dir / f"ask-home-{scheme}.webp", cfg.quality))
                ctx.close()
    return written


def _basic_auth_cookies(browser: Browser, base: str, username: str, password: str) -> list[dict]:
    """Sign in through Panel's basic-auth form and return the session cookies."""
    ctx = browser.new_context(
        viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme="light",
    )
    try:
        page = ctx.new_page()
        _login_basic_auth(page, base, username, password)
        return ctx.cookies()
    finally:
        ctx.close()


@contextmanager
def _nyc_flights_server(*, upload_dir: Path | None = None, agent_model: str | None = None):
    """Serve ``examples/flowdash/nyc_flights`` on a free port with a fresh seeded DB."""
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "dashboards.db"
        subprocess.run(
            [sys.executable, "seed.py", "--db", str(db_path)],
            cwd=NYC_FLIGHTS, check=True, stdout=subprocess.DEVNULL,
        )
        env = dict(os.environ)
        env.pop("PANEL_COOKIE_SECRET", None)
        env["FLOWDASH_SECRET_KEY"] = secrets.token_urlsafe(32)
        env["FLOWDASH_MCP_STDIO_COMMANDS"] = f"{sys.executable} mcp_server.py"
        cmd = [
            _lumen_bin(), "serve", "data/flights", "data/weather.db",
            "--project", "flowdash.yaml",
            "--db-path", str(db_path),
            "--basic-auth", "demo_users.json",
            "--cookie-secret", secrets.token_urlsafe(32),
            "--port", str(port),
            "--address", "127.0.0.1",
        ]
        if upload_dir is not None:
            cmd.extend(["--upload-dir", str(upload_dir)])
        if agent_model is not None:
            cmd.extend(["--agent-model", agent_model])
        with launch_server(cmd, cwd=NYC_FLIGHTS, url=f"{base}/", env=env):
            yield base


def _capture_nyc_flights(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """T2 + T3: NYC Flight Operations home, answer, steps, dashboard, graph, Data tables and metrics."""
    written: list[Path] = []
    with _nyc_flights_server(agent_model=cfg.model) as base:
        # Sign in as Ana once, ask the T2 question so the chat is persisted in dashboards.db,
        # capture the live expanded steps in light and dark (saved chats reload without the
        # transient step trace), and keep her auth cookies for the remaining captures.
        cookies = _basic_auth_cookies(browser, base, "ana", "ana-demo")

        def _new_ctx(scheme: str):
            ctx = browser.new_context(
                viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme=scheme,
            )
            ctx.add_cookies(cookies)
            return ctx

        prep_ctx = _new_ctx("light")
        prep_page = prep_ctx.new_page()
        prep_page.goto(f"{base}/", wait_until="domcontentloaded")
        box = prep_page.get_by_placeholder(re.compile("Ask a question", re.I)).first
        box.wait_for(timeout=45_000)
        box.fill(NYC_QUESTION)
        box.press("Enter")
        try:
            prep_page.get_by_text(re.compile(r"^1 answer ·")).first.wait_for(timeout=180_000)
        except PlaywrightTimeout as exc:
            raise RuntimeError("Timed out waiting for NYC flights answer") from exc
        prep_page.wait_for_timeout(4000)
        chat_url = prep_page.url

        # Expand the live steps list and capture light and dark directly on the live page.
        step_btn = prep_page.locator(".pa-step-list-summary button").first
        step_btn.wait_for(state="visible", timeout=15_000)
        step_btn.click()
        prep_page.wait_for_timeout(1500)
        _apply_scheme(prep_page, "light")
        written.append(save_webp(prep_page, section_dir / "nyc-steps-light.webp", cfg.quality))
        _apply_scheme(prep_page, "dark")
        written.append(save_webp(prep_page, section_dir / "nyc-steps-dark.webp", cfg.quality))
        prep_ctx.close()

        for scheme in ("light", "dark"):
            ctx = _new_ctx(scheme)
            page = ctx.new_page()

            # 1. Home
            page.goto(f"{base}/", wait_until="domcontentloaded")
            page.get_by_placeholder(re.compile("Ask a question", re.I)).first.wait_for(timeout=45_000)
            page.wait_for_timeout(4000)
            _apply_scheme(page, scheme)
            written.append(save_webp(page, section_dir / f"nyc-home-{scheme}.webp", cfg.quality))

            # 2. Answer card in Chats
            page.goto(chat_url, wait_until="domcontentloaded")
            page.get_by_text(re.compile(r"^1 answer ·")).first.wait_for(timeout=45_000)
            page.wait_for_timeout(4000)
            _apply_scheme(page, scheme)
            written.append(save_webp(page, section_dir / f"nyc-answer-{scheme}.webp", cfg.quality))

            # 3. Airport operations dashboard
            page.goto(f"{base}/asset/airport-operations", wait_until="domcontentloaded")
            page.locator(".fd-kpi-value").first.wait_for(timeout=60_000)
            page.wait_for_timeout(6000)
            _apply_scheme(page, scheme)
            written.append(save_webp(page, section_dir / f"nyc-dashboard-{scheme}.webp", cfg.quality))

            # 4. Airport operations Dataflow graph
            page.goto(f"{base}/asset/airport-operations?edit=true&view=dataflow", wait_until="domcontentloaded")
            page.locator(".react-flow__controls-fitview").first.wait_for(timeout=60_000)
            page.wait_for_timeout(3000)
            _apply_scheme(page, scheme)
            page.locator(".react-flow__controls-fitview").first.click()
            page.wait_for_timeout(2000)
            written.append(save_webp(page, section_dir / f"nyc-graph-{scheme}.webp", cfg.quality))

            # 5. Data > Tables (T3)
            page.goto(f"{base}/data/tables", wait_until="domcontentloaded")
            page.get_by_text("flights", exact=False).first.wait_for(timeout=45_000)
            page.wait_for_timeout(4000)
            _apply_scheme(page, scheme)
            written.append(save_webp(page, section_dir / f"nyc-data-tables-{scheme}.webp", cfg.quality))

            # 6. Data > Metrics (T3)
            page.goto(f"{base}/data/metrics", wait_until="domcontentloaded")
            page.get_by_text("departures", exact=False).first.wait_for(timeout=45_000)
            page.wait_for_timeout(4000)
            _apply_scheme(page, scheme)
            written.append(save_webp(page, section_dir / f"nyc-data-metrics-{scheme}.webp", cfg.quality))

            ctx.close()
    return written


def _capture_notebook_answer(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """T4: Real rendered notebook Answer card over penguins.csv."""
    import panel as pn

    import lumen

    source = lumen.read({"penguins": PENGUINS_URL})
    answer = source.ask("Plot the average body mass per species as a bar chart", llm=cfg.model)
    if answer.status != "success":
        raise RuntimeError(f"Notebook ask failed: {answer.error}")

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    written: list[Path] = []

    def make_app(dark: bool):
        def app():
            card = answer.__panel__()
            return pn.ui.Page(
                title="Lumen",
                dark_theme=dark,
                theme_toggle=False,
                site_url="",
                main=[
                    pn.ui.Container(
                        pn.ui.Paper(card, elevation=1, sx={"p": 3}, sizing_mode="stretch_width"),
                        width_option="md",
                        margin=(24, 0),
                    ),
                ],
            )

        return app

    server = pn.serve(
        {"/light": make_app(False), "/dark": make_app(True)},
        port=port, address="127.0.0.1", show=False, threaded=True,
        websocket_origin=[f"127.0.0.1:{port}", f"localhost:{port}"],
    )
    try:
        wait_for_server(f"{base}/light")
        for scheme in ("light", "dark"):
            ctx = browser.new_context(
                viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme=scheme,
            )
            page = ctx.new_page()
            page.goto(f"{base}/{scheme}", wait_until="domcontentloaded")
            page.locator("canvas, svg").first.wait_for(timeout=45_000)
            page.wait_for_timeout(3000)
            # Expand the SQL accordion so the screenshot shows the chart and SQL together.
            sql_btn = page.get_by_role("button", name="SQL").first
            if sql_btn.count():
                sql_btn.click()
                page.wait_for_timeout(1000)
            card = page.locator(".MuiPaper-root").filter(has=page.locator("canvas, svg")).first
            written.append(save_webp(card, section_dir / f"notebook-answer-{scheme}.webp", cfg.quality))
            ctx.close()
    finally:
        server.stop()
    return written


def _capture_local_documents(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """T5a: Local ``lumen serve --documents examples/documents`` answer with Sources."""
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    written: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            _lumen_bin(), "serve",
            "--documents", str(EXAMPLE_DOCS.resolve()),
            "--agent-model", cfg.model,
            "--port", str(port),
            "--address", "127.0.0.1",
        ]
        with launch_server(cmd, cwd=Path(tmp), url=f"{base}/"):
            ctx = browser.new_context(
                viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme="light",
            )
            page = ctx.new_page()
            page.goto(f"{base}/", wait_until="domcontentloaded")
            enable = page.get_by_role("button", name="Enable document chat")
            enable.wait_for(timeout=45_000)
            enable.click()
            composer = page.locator(".flowdash-explore textarea").first
            composer.wait_for(timeout=30_000)
            citation = page.get_by_text(re.compile(r"\[1\] usgs-mcs2025-")).first
            for attempt in range(2):
                composer.fill(DOCS_QUESTION)
                composer.press("Enter")
                # Wait for either a verified citation or a verification refusal.
                page.get_by_text(re.compile(r"(\[1\] usgs-mcs2025-|could not verify)")).first.wait_for(timeout=90_000)
                if citation.count():
                    break
                if attempt == 1:
                    raise RuntimeError("Local documents model response did not produce a verified citation")
            page.wait_for_timeout(2000)
            for scheme in ("light", "dark"):
                _apply_scheme(page, scheme)
                written.append(save_webp(page, section_dir / f"docs-local-answer-{scheme}.webp", cfg.quality))
            ctx.close()
    return written


@contextmanager
def _hosted_document_demo(
    cfg: CaptureConfig,
    *,
    uploads: bool = False,
    user: str = "bob",
    access: dict | None = None,
    with_agent: bool = True,
):
    """Serve a temporary signed-in document project populated with ``examples/documents/``.

    Private scaffolding lives in this one helper because hosted ``ProjectDocuments``
    cannot be driven via a local ``lumen serve --project ... --basic-auth`` subprocess:
    hosted documents reject basic-auth sign-in (requiring an OAuth identity) and hosted
    folder sync requires rootless Podman on Linux with a pinned parser image ID.
    """
    from types import SimpleNamespace

    import panel as pn
    import yaml

    from panel.util import base64url_encode
    from panel_flowdash.auth import Identity
    from tornado.web import create_signed_value

    from lumen.documents.extractors.pdf import _extract
    from lumen.documents.index import PassageIndex
    from lumen.documents.policy import Policy
    from lumen.documents.worker import _decode
    from lumen.flowdash.app import build_project_routes
    from lumen.flowdash.documents_routes import document_patterns
    from lumen.flowdash.project import DOCUMENT_SERVICE

    def _extract_pdf_pages(stream, version):
        data = stream.read()
        number = 1
        while True:
            page = _decode(
                json.dumps(_extract(data, number)).encode(),
                version.document_id, version.version, version.extraction_id, number,
            )
            yield page
            if number == page.page_count:
                break
            number += 1

    def _login_cookies(user: str, secret: str) -> list[dict]:
        info = {
            "login": user,
            "email": f"{user}@example.org",
            "email_verified": True,
            "exp": int(time.time()) + 3600,
        }
        return [
            {
                "name": name,
                "value": create_signed_value(secret, name, value).decode(),
                "domain": "127.0.0.1",
                "path": "/",
            }
            for name, value in (("user", user), ("id_token", base64url_encode(json.dumps(info))))
        ]

    port = free_port()
    prefix = "/docs-demo"
    base = f"http://127.0.0.1:{port}{prefix}"
    secret = os.urandom(24).hex()
    prev_cwd = Path.cwd()
    prev_secret = os.environ.get("PANEL_COOKIE_SECRET")
    prev_expiry = os.environ.get("PANEL_OAUTH_EXPIRY")
    prev_oauth = pn.config.oauth_provider
    prev_auth_cb = pn.config.authorize_callback
    prev_encryption = pn.state.encryption

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        os.environ["PANEL_COOKIE_SECRET"] = secret
        os.environ["PANEL_OAUTH_EXPIRY"] = "1"
        pn.config.authorize_callback = None
        pn.config.oauth_provider = "github"
        pn.state.encryption = None

        docs_cfg: dict = {
            "project_id": "usgs-minerals",
            "storage": str(tmp_path / "private"),
            "image": hashlib.sha256(b"docs-screenshots").hexdigest(),
            "access": access or {"allow_users": ["alice", "bob"]},
            "assistant_models": [cfg.model] if with_agent else [],
        }
        if uploads:
            docs_cfg["uploads"] = True
            docs_cfg["roots"] = {"reports": str(EXAMPLE_DOCS.resolve())}

        project_yaml = tmp_path / "flowdash.yaml"
        project_yaml.write_text(yaml.safe_dump({
            "general": {"admins": ["auth:alice"]},
            "theme": {"title": "USGS Mineral Summaries"},
            "documents": docs_cfg,
        }), encoding="utf-8")

        os.chdir(tmp_path)
        server = None
        try:
            routes, project = build_project_routes(
                project=project_yaml,
                project_dir=tmp_path,
                agent_model=cfg.model if with_agent else None,
                db_path=tmp_path / "chat.db",
                url_prefix=prefix,
            )
            service = project.context[DOCUMENT_SERVICE]
            admin_app = SimpleNamespace(
                identity=Identity("alice", oauth_user="alice"),
                still_admin=lambda: True,
            )
            owner = service.session(admin_app)
            collection = owner.create_collection()
            owner.set_policy(collection, Policy(assistant=True, readers=frozenset({"bob"})))
            idx = PassageIndex(owner._store)
            for pdf in sorted(EXAMPLE_DOCS.glob("*.pdf")):
                idx.publish(
                    owner._store.prepare(collection, pdf.stem),
                    BytesIO(pdf.read_bytes()),
                    title=pdf.name,
                    parser_profile=service._config.launcher.profile,
                    extract=_extract_pdf_pages,
                )

            server = pn.serve(
                routes,
                port=port,
                address="127.0.0.1",
                show=False,
                threaded=True,
                prefix=prefix,
                subpaths=True,
                oauth_provider="github",
                extra_patterns=document_patterns(service),
                websocket_origin=[f"127.0.0.1:{port}", f"localhost:{port}"],
            )
            wait_for_server(f"{base}/")
            yield base, _login_cookies(user, secret)
        finally:
            if server is not None:
                server.stop()
            os.chdir(prev_cwd)
            if prev_secret is None:
                os.environ.pop("PANEL_COOKIE_SECRET", None)
            else:
                os.environ["PANEL_COOKIE_SECRET"] = prev_secret
            if prev_expiry is None:
                os.environ.pop("PANEL_OAUTH_EXPIRY", None)
            else:
                os.environ["PANEL_OAUTH_EXPIRY"] = prev_expiry
            pn.config.oauth_provider = prev_oauth
            pn.config.authorize_callback = prev_auth_cb
            pn.state.encryption = prev_encryption


def _capture_document_citations(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """T5b: Citation popover and PDF inspector on the USGS PDFs in ``examples/documents/``."""
    written: list[Path] = []
    with _hosted_document_demo(cfg) as (base, cookies):
        ctx = browser.new_context(
            viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme="light",
        )
        ctx.add_cookies(cookies)
        page = ctx.new_page()
        page.goto(f"{base}/", wait_until="domcontentloaded")
        chips = page.locator(".flowdash-home-chips")
        chips.get_by_text(re.compile(r"Collection .*3 PDFs")).click(timeout=30_000)
        composer = page.locator(".flowdash-home-ask textarea").first
        composer.fill(DOCS_QUESTION)
        composer.press("Enter")
        page.get_by_role("button", name="Allow this question").click(timeout=20_000)
        badge = page.get_by_role("button", name="Inspect source 1")
        expect(badge).to_be_visible(timeout=90_000)
        page.wait_for_timeout(1500)

        for scheme in ("light", "dark"):
            _apply_scheme(page, scheme)
            # Popover on focus
            badge.focus()
            expect(page.get_by_role("tooltip").first).to_be_visible(timeout=10_000)
            page.wait_for_timeout(800)
            written.append(
                save_webp(page, section_dir / f"docs-citation-popover-{scheme}.webp", cfg.quality)
            )

            # Split inspector with highlighted PDF page
            badge.press("Enter")
            reader = page.locator(".pdf-reader")
            expect(reader.get_by_role("button", name="Citation 1")).to_be_visible(timeout=20_000)
            page.wait_for_timeout(2000)
            written.append(
                save_webp(page, section_dir / f"docs-citation-inspector-{scheme}.webp", cfg.quality)
            )
            # Close inspector before switching theme for the next pass
            close_btn = page.get_by_role("button", name=re.compile("Close", re.I)).filter(visible=True).first
            if close_btn.count():
                close_btn.click()
            else:
                page.keyboard.press("Escape")
            page.wait_for_timeout(800)
        ctx.close()
    return written


def capture_get_started(cfg: CaptureConfig) -> list[Path]:
    """Capture screenshots for the Get started tutorials (T1 through T5)."""
    section_dir = cfg.out_dir / "get-started"
    section_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=BROWSER_ARGS)
        try:
            if cfg.want("penguins"):
                written.extend(_capture_penguins_home(browser, cfg, section_dir))
            if cfg.want("nyc"):
                written.extend(_capture_nyc_flights(browser, cfg, section_dir))
            if cfg.want("notebook"):
                written.extend(_capture_notebook_answer(browser, cfg, section_dir))
            if cfg.want("docs-local"):
                written.extend(_capture_local_documents(browser, cfg, section_dir))
            if cfg.want("docs-citations"):
                written.extend(_capture_document_citations(browser, cfg, section_dir))
        finally:
            browser.close()
    return written


_EXTEND_SERVER = """
import os, secrets, sys
from pathlib import Path
import panel as pn
from bokeh.embed.bundle import extension_dirs
from bokeh.server.views.multi_root_static_handler import MultiRootStaticHandler
from analyses import ANALYSES, ANALYSIS_ACCESS, sources
from lumen.flowdash.app import build_routes

port = int(sys.argv[1])
db_path = Path(sys.argv[2])
routes = build_routes(
    sources(),
    project="flowdash.yaml",
    db_path=db_path,
    analyses=ANALYSES,
    analysis_access=ANALYSIS_ACCESS,
)
extensions = (r"/.+/static/extensions/(.*)", MultiRootStaticHandler, {"root": extension_dirs})
pn.serve(
    routes,
    port=port,
    address="127.0.0.1",
    show=False,
    title="NYC Flight Operations",
    location=True,
    subpaths=True,
    basic_auth="demo_users.json",
    cookie_secret=secrets.token_urlsafe(32),
    extra_patterns=[extensions],
    websocket_origin=[f"127.0.0.1:{port}", f"localhost:{port}"],
)
"""


def _capture_extend_nyc(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """Extend: analysis tile (Weather and fleet) and Data > Integrations (MCP server)."""
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    written: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "dashboards.db"
        subprocess.run(
            [sys.executable, "seed.py", "--db", str(db_path)],
            cwd=NYC_FLIGHTS, check=True, stdout=subprocess.DEVNULL,
        )
        env = dict(os.environ)
        env.pop("PANEL_COOKIE_SECRET", None)
        env["FLOWDASH_MCP_STDIO_COMMANDS"] = "python mcp_server.py"
        cmd = [sys.executable, "-c", _EXTEND_SERVER, str(port), str(db_path)]
        with launch_server(cmd, cwd=NYC_FLIGHTS, url=f"{base}/", env=env):
            prep_ctx = browser.new_context(
                viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme="light",
            )
            prep_page = prep_ctx.new_page()
            _login_basic_auth(prep_page, base, "ana", "ana-demo")
            cookies = prep_ctx.cookies()
            prep_ctx.close()

            for scheme in ("light", "dark"):
                ctx = browser.new_context(
                    viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme=scheme,
                )
                ctx.add_cookies(cookies)
                page = ctx.new_page()

                if cfg.want("analysis"):
                    page.goto(f"{base}/asset/weather-and-fleet", wait_until="domcontentloaded")
                    page.get_by_text("Departures by delay band", exact=False).first.wait_for(timeout=60_000)
                    page.locator(".vega-embed").nth(3).wait_for(timeout=60_000)
                    page.wait_for_timeout(1500)
                    _apply_scheme(page, scheme)
                    written.append(save_webp(page, section_dir / f"analysis-tile-{scheme}.webp", cfg.quality))

                if cfg.want("mcp"):
                    page.goto(f"{base}/data/integrations", wait_until="domcontentloaded")
                    page.get_by_text("airports", exact=False).first.wait_for(timeout=45_000)
                    page.wait_for_timeout(1500)
                    test_btn = page.get_by_role("button", name="Test").first
                    if test_btn.count():
                        test_btn.click()
                        toast = page.locator(".MuiAlert-message").filter(has_text="airports: Connected").first
                        toast.wait_for(timeout=30_000)
                        close_btn = page.locator(".MuiAlert-root").filter(has_text="airports: Connected").locator("button").first
                        if close_btn.count():
                            close_btn.click()
                        toast.wait_for(state="hidden", timeout=15_000)
                    _apply_scheme(page, scheme)
                    written.append(save_webp(page, section_dir / f"mcp-integrations-{scheme}.webp", cfg.quality))

                ctx.close()
    return written


def capture_extend(cfg: CaptureConfig) -> list[Path]:
    """Capture screenshots for the Extend how-to guides (analysis tile and MCP integrations)."""
    section_dir = cfg.out_dir / "extend"
    section_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=BROWSER_ARGS)
        try:
            if cfg.want("analysis") or cfg.want("mcp"):
                written.extend(_capture_extend_nyc(browser, cfg, section_dir))
        finally:
            browser.close()
    return written

def _capture_chat_answer_steps(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """PR 4: Expanded answer steps including a retried SQL query on nyc_flights."""
    import panel as pn

    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel

    from lumen.agent import create_agent, create_explore_agent
    from lumen.flowdash.app import build_project_routes

    valid_sql = (
        "SELECT a.name AS airline, f.carrier, "
        "ROUND(AVG(CASE WHEN f.month = 7 AND f.dep_delay IS NOT NULL "
        "THEN CASE WHEN f.dep_delay <= 15 THEN 1.0 ELSE 0.0 END END), 3) AS july_rate, "
        "COUNT(*) FILTER (WHERE f.month = 7 AND f.dep_delay IS NOT NULL) AS july_flights, "
        "ROUND(AVG(CASE WHEN f.dep_delay IS NOT NULL "
        "THEN CASE WHEN f.dep_delay <= 15 THEN 1.0 ELSE 0.0 END END), 3) AS annual_rate, "
        "COUNT(*) FILTER (WHERE f.dep_delay IS NOT NULL) AS annual_flights "
        "FROM flights f JOIN airlines a ON f.carrier = a.carrier "
        "WHERE f.origin = 'LGA' "
        "GROUP BY a.name, f.carrier "
        "HAVING COUNT(*) FILTER (WHERE f.month = 7 AND f.dep_delay IS NOT NULL) > 0 "
        "ORDER BY july_rate ASC LIMIT 1"
    )
    script = [
        ToolCallPart("list_tables", {}),
        # Intentionally reference flights.flights so Lumen's SQL check refuses it and
        # the step list renders "Retried in a later step, which succeeded."
        ToolCallPart(
            "add_sql",
            {
                "source": "flights",
                "name": "worst_lga_july_carrier_vs_annual",
                "sql": "SELECT carrier FROM flights.flights WHERE origin = 'LGA' LIMIT 5",
            },
        ),
        ToolCallPart(
            "add_sql",
            {
                "source": "flights",
                "name": "worst_lga_july_carrier_vs_annual",
                "sql": valid_sql,
            },
        ),
        TextPart(
            "Frontier Airlines Inc. (F9) had the lowest on-time departure rate at LaGuardia "
            "in July 2013: **44.8%** across 58 departed flights. Across all of 2013 at "
            "LaGuardia, its rate was **71.8%** across 682 departed flights, 27.0 percentage "
            "points higher."
        ),
    ]

    def _respond(messages, info):
        step = sum(isinstance(message, ModelResponse) for message in messages)
        return ModelResponse(parts=[script[min(step, len(script) - 1)]])

    async def _stream(messages, info):
        for i, part in enumerate(_respond(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                yield {i: DeltaToolCall(name=part.tool_name, json_args=json.dumps(part.args))}

    model = FunctionModel(_respond, stream_function=_stream, model_name="openai/gpt-6-luna")
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    written: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        import yaml

        tmp_path = Path(tmp)
        db_path = tmp_path / "dashboards.db"
        spec = yaml.safe_load((NYC_FLIGHTS / "flowdash.yaml").read_text(encoding="utf-8"))
        spec.pop("permissions", None)
        spec.pop("mcp", None)
        project_yaml = tmp_path / "flowdash.yaml"
        project_yaml.write_text(yaml.safe_dump(spec), encoding="utf-8")

        routes, _ = build_project_routes(
            [str(NYC_FLIGHTS / "data" / "flights"), str(NYC_FLIGHTS / "data" / "weather.db")],
            project=project_yaml,
            project_dir=NYC_FLIGHTS,
            db_path=db_path,
            agent_model=cfg.model,
            agent_factory=lambda _model=None, _choice=None, **kw: create_agent(model, **kw),
            explore_agent_factory=lambda _model=None, _choice=None, **kw: create_explore_agent(model, **kw),
        )
        server = pn.serve(
            routes,
            port=port,
            address="127.0.0.1",
            show=False,
            threaded=True,
            subpaths=True,
            websocket_origin=[f"127.0.0.1:{port}", f"localhost:{port}"],
        )
        try:
            wait_for_server(f"{base}/")
            ctx = browser.new_context(
                viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme="light",
            )
            page = ctx.new_page()
            page.goto(f"{base}/", wait_until="domcontentloaded")
            box = page.get_by_placeholder(re.compile("Ask a question", re.I)).first
            box.wait_for(timeout=45_000)
            box.fill(NYC_QUESTION)
            box.press("Enter")
            page.get_by_text("Frontier Airlines Inc. (F9)", exact=False).first.wait_for(timeout=60_000)
            page.get_by_text(re.compile(r"^1 answer ·")).first.wait_for(timeout=60_000)
            page.wait_for_timeout(2000)

            retried = page.get_by_text("Retried in a later step, which succeeded.")
            if not retried.is_visible():
                step_btn = page.locator(".pa-step-list-summary button").first
                step_btn.wait_for(state="visible", timeout=15_000)
                step_btn.click()
            expect(retried).to_be_visible(timeout=15_000)
            page.wait_for_timeout(1500)
            question = page.get_by_text(NYC_QUESTION, exact=True).last
            for scheme in ("light", "dark"):
                _apply_scheme(page, scheme)
                question.evaluate(
                    "el => {"
                    "  let p = el;"
                    "  while (p) {"
                    "    if (p.scrollHeight && p.clientHeight && p.scrollHeight > p.clientHeight + 4) {"
                    "      p.scrollTop = 0;"
                    "    }"
                    "    const next = p.parentElement;"
                    "    if (next) { p = next; continue; }"
                    "    const root = p.getRootNode ? p.getRootNode() : null;"
                    "    p = root && root.host ? root.host : null;"
                    "  }"
                    "}"
                )
                page.wait_for_timeout(300)
                written.append(save_webp(page, section_dir / f"answer-steps-{scheme}.webp", cfg.quality))
            ctx.close()
        finally:
            server.stop()
    return written


def _capture_chat_documents_ui(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """PR 4: Data > Documents list and Upload documents dialog on ``examples/documents/``."""
    written: list[Path] = []
    with _hosted_document_demo(cfg, uploads=True, user="alice") as (base, cookies):
        ctx = browser.new_context(
            viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme="light",
        )
        ctx.add_cookies(cookies)
        page = ctx.new_page()
        page.goto(f"{base}/data/documents", wait_until="domcontentloaded")
        expect(page.get_by_role("button", name="usgs-mcs2025-rare-earths.pdf")).to_be_visible(timeout=45_000)
        expect(page.get_by_role("button", name="Upload documents")).to_be_visible(timeout=15_000)
        page.wait_for_timeout(2000)

        for scheme in ("light", "dark"):
            _apply_scheme(page, scheme)
            written.append(save_webp(page, section_dir / f"documents-list-{scheme}.webp", cfg.quality))

        page.get_by_role("button", name="Upload documents").click()
        dialog = page.get_by_role("dialog")
        expect(dialog.get_by_text("New private collection", exact=True)).to_be_visible(timeout=15_000)
        expect(dialog.get_by_role("button", name="Drop documents here or choose files")).to_be_visible(timeout=15_000)
        page.wait_for_timeout(1200)

        for scheme in ("light", "dark"):
            _apply_scheme(page, scheme)
            written.append(save_webp(page, section_dir / f"upload-dialog-{scheme}.webp", cfg.quality))
        ctx.close()
    return written


def _capture_chat_citations(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """PR 4: Citation popover and split PDF inspector on ``examples/documents/``."""
    written: list[Path] = []
    with _hosted_document_demo(cfg) as (base, cookies):
        ctx = browser.new_context(
            viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme="light",
        )
        ctx.add_cookies(cookies)
        page = ctx.new_page()
        page.goto(f"{base}/", wait_until="domcontentloaded")
        chips = page.locator(".flowdash-home-chips")
        chips.get_by_text(re.compile(r"Collection .*3 PDFs")).click(timeout=30_000)
        composer = page.locator(".flowdash-home-ask textarea").first
        composer.fill(DOCS_QUESTION)
        composer.press("Enter")
        page.get_by_role("button", name="Allow this question").click(timeout=20_000)
        badge = page.get_by_role("button", name="Inspect source 1")
        expect(badge).to_be_visible(timeout=90_000)
        page.wait_for_timeout(1500)

        for scheme in ("light", "dark"):
            _apply_scheme(page, scheme)
            badge.focus()
            expect(page.get_by_role("tooltip").first).to_be_visible(timeout=10_000)
            page.wait_for_timeout(800)
            written.append(
                save_webp(page, section_dir / f"citation-popover-{scheme}.webp", cfg.quality)
            )

            badge.press("Enter")
            reader = page.locator(".pdf-reader")
            expect(reader.get_by_role("button", name="Citation 1")).to_be_visible(timeout=20_000)
            page.wait_for_timeout(2000)
            written.append(
                save_webp(page, section_dir / f"citation-inspector-{scheme}.webp", cfg.quality)
            )
            close_btn = page.get_by_role("button", name=re.compile("Close", re.I)).filter(visible=True).first
            if close_btn.count():
                close_btn.click()
            else:
                page.keyboard.press("Escape")
            page.wait_for_timeout(800)
        ctx.close()
    return written


def capture_chat(cfg: CaptureConfig) -> list[Path]:
    """Capture screenshots for the Chat with data and documents how-to guides (PR 4)."""
    section_dir = cfg.out_dir / "chat"
    section_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=BROWSER_ARGS)
        try:
            if cfg.want("answer-steps"):
                written.extend(_capture_chat_answer_steps(browser, cfg, section_dir))
            if cfg.want("documents-ui"):
                written.extend(_capture_chat_documents_ui(browser, cfg, section_dir))
            if cfg.want("citations"):
                written.extend(_capture_chat_citations(browser, cfg, section_dir))
        finally:
            browser.close()
    return written


def _capture_access_views(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """Share: Analyst (ana) vs viewer (victor) Data > Tables views on nyc_flights."""
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    written: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "dashboards.db"
        subprocess.run(
            [sys.executable, "seed.py", "--db", str(db_path)],
            cwd=NYC_FLIGHTS, check=True, stdout=subprocess.DEVNULL,
        )
        env = dict(os.environ)
        env.pop("PANEL_COOKIE_SECRET", None)
        env["FLOWDASH_MCP_STDIO_COMMANDS"] = f"{sys.executable} mcp_server.py"
        cmd = [
            _lumen_bin(), "serve", "data/flights", "data/weather.db",
            "--project", "flowdash.yaml",
            "--db-path", str(db_path),
            "--basic-auth", "demo_users.json",
            "--cookie-secret", secrets.token_urlsafe(32),
            "--port", str(port),
            "--address", "127.0.0.1",
        ]
        with launch_server(cmd, cwd=NYC_FLIGHTS, url=f"{base}/", env=env):
            for persona, username, password, expected_rows in (
                ("analyst", "ana", "ana-demo", 6),
                ("viewer", "victor", "victor-demo", 4),
            ):
                login_ctx = browser.new_context(
                    viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme="light",
                )
                login_page = login_ctx.new_page()
                _login_basic_auth(login_page, base, username, password)
                cookies = login_ctx.cookies()
                login_ctx.close()

                for scheme in ("light", "dark"):
                    ctx = browser.new_context(
                        viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme=scheme,
                    )
                    ctx.add_cookies(cookies)
                    page = ctx.new_page()
                    page.goto(f"{base}/data/tables", wait_until="domcontentloaded")
                    expect(page.get_by_role("row")).to_have_count(expected_rows, timeout=45_000)
                    expect(page.get_by_text("336,776", exact=False).first).to_be_visible(timeout=45_000)
                    _apply_scheme(page, scheme)
                    written.append(
                        save_webp(page, section_dir / f"access-{persona}-{scheme}.webp", cfg.quality)
                    )
                    ctx.close()
    return written


def _capture_collection_access(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """Share: Collection access editor in Data > Documents for a signed-in admin."""
    written: list[Path] = []
    with _hosted_document_demo(
        cfg,
        user="alice",
        access={"allow_users": ["alice", "bob"], "allow_groups": ["finance"]},
        with_agent=False,
    ) as (base, cookies):
        for scheme in ("light", "dark"):
            ctx = browser.new_context(
                viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme=scheme,
            )
            ctx.add_cookies(cookies)
            page = ctx.new_page()
            page.goto(f"{base}/data/documents", wait_until="domcontentloaded")
            doc_btn = page.get_by_role("button", name="usgs-mcs2025-rare-earths.pdf").first
            doc_btn.wait_for(state="visible", timeout=45_000)
            doc_btn.click()
            access_btn = page.get_by_role("button", name="Collection access").first
            access_btn.wait_for(state="visible", timeout=30_000)
            access_btn.click()
            expect(page.get_by_role("textbox", name="Reader IDs")).to_be_visible(timeout=20_000)
            expect(page.get_by_text("Effective access", exact=False).first).to_be_visible(timeout=20_000)
            _apply_scheme(page, scheme)
            written.append(
                save_webp(page, section_dir / f"collection-access-{scheme}.webp", cfg.quality)
            )
            ctx.close()
    return written


def _capture_model_picker(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """Models: Ask home with the multi-model picker open (enabled, local and disabled entries)."""
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    written: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ)
        # No request is sent to the provider; a placeholder key lets the picker list
        # the OpenRouter default as available while leaving Anthropic unavailable.
        env.setdefault("OPENROUTER_API_KEY", "sk-or-placeholder")
        env.pop("ANTHROPIC_API_KEY", None)
        cmd = [
            _lumen_bin(), "serve", PENGUINS_URL,
            "--agent-model", "openrouter:openai/gpt-6-luna=Luna",
            "--agent-model", "ollama:gpt-oss:20b=Local",
            "--agent-model", "anthropic:claude-sonnet-5-5=Sonnet",
            "--port", str(port),
            "--address", "127.0.0.1",
            "--db-path", str(Path(tmp) / "dashboards.db"),
        ]
        with launch_server(cmd, cwd=Path(tmp), url=f"{base}/", env=env):
            # Trigger background table stats on a throwaway load so both light and dark
            # captures show the row and column counts consistently.
            warm_ctx = browser.new_context(viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE)
            warm_page = warm_ctx.new_page()
            warm_page.goto(f"{base}/", wait_until="domcontentloaded")
            warm_page.get_by_placeholder(re.compile("Ask a question", re.I)).first.wait_for(timeout=45_000)
            warm_page.wait_for_timeout(3000)
            warm_ctx.close()

            for scheme in ("light", "dark"):
                ctx = browser.new_context(
                    viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme=scheme,
                )
                page = ctx.new_page()
                page.goto(f"{base}/", wait_until="domcontentloaded")
                page.get_by_placeholder(re.compile("Ask a question", re.I)).first.wait_for(timeout=45_000)
                page.wait_for_timeout(2000)
                _apply_scheme(page, scheme)
                picker = page.get_by_role("button", name=re.compile(r"^Model:", re.I)).first
                picker.wait_for(state="visible", timeout=30_000)
                picker.click()
                page.get_by_role("listbox", name=re.compile("Model", re.I)).first.wait_for(
                    state="visible", timeout=15_000,
                )
                page.wait_for_timeout(800)
                written.append(save_webp(page, section_dir / f"model-picker-{scheme}.webp", cfg.quality))
                ctx.close()
    return written


def _capture_connect_data(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """Capture Data tables, Metrics, Admin Sources and the Add data dialog on nyc_flights."""
    written: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        with _nyc_flights_server(upload_dir=Path(tmp) / "uploads") as base:
            cookies = _basic_auth_cookies(browser, base, "ana", "ana-demo")

            for scheme in ("light", "dark"):
                ctx = browser.new_context(
                    viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme=scheme,
                )
                ctx.add_cookies(cookies)
                page = ctx.new_page()

                if cfg.want("tables"):
                    page.goto(f"{base}/data/tables", wait_until="domcontentloaded")
                    page.get_by_text("flights", exact=False).first.wait_for(timeout=45_000)
                    page.wait_for_timeout(4000)
                    _apply_scheme(page, scheme)
                    written.append(save_webp(page, section_dir / f"data-tables-{scheme}.webp", cfg.quality))

                if cfg.want("metrics"):
                    page.goto(f"{base}/data/metrics", wait_until="domcontentloaded")
                    page.get_by_text("departures", exact=False).first.wait_for(timeout=45_000)
                    page.wait_for_timeout(4000)
                    _apply_scheme(page, scheme)
                    written.append(save_webp(page, section_dir / f"data-metrics-{scheme}.webp", cfg.quality))

                if cfg.want("admin-sources"):
                    page.goto(f"{base}/admin/data_sources", wait_until="domcontentloaded")
                    page.get_by_role("button", name=re.compile("Connect a source", re.I)).first.wait_for(
                        timeout=45_000
                    )
                    page.wait_for_timeout(4000)
                    _apply_scheme(page, scheme)
                    written.append(save_webp(page, section_dir / f"admin-sources-{scheme}.webp", cfg.quality))

                if cfg.want("add-data"):
                    page.goto(f"{base}/data", wait_until="domcontentloaded")
                    page.locator(".lumen-data-add button").first.wait_for(state="visible", timeout=45_000)
                    page.wait_for_timeout(2000)
                    _apply_scheme(page, scheme)
                    page.locator(".lumen-data-add button").first.click()
                    page.get_by_role("dialog").first.wait_for(state="visible", timeout=30_000)
                    page.wait_for_timeout(2500)
                    written.append(save_webp(page, section_dir / f"add-data-dialog-{scheme}.webp", cfg.quality))

                ctx.close()
    return written


def capture_connect_data(cfg: CaptureConfig) -> list[Path]:
    """Capture screenshots for the Connect data how-to guides."""
    section_dir = cfg.out_dir / "connect-data"
    section_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=BROWSER_ARGS)
        try:
            return _capture_connect_data(browser, cfg, section_dir)
        finally:
            browser.close()


def capture_share(cfg: CaptureConfig) -> list[Path]:
    """Capture screenshots for the Share, permissions and deploy how-to guides."""
    section_dir = cfg.out_dir / "share"
    section_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=BROWSER_ARGS)
        try:
            if cfg.want("access"):
                written.extend(_capture_access_views(browser, cfg, section_dir))
            if cfg.want("collection-access"):
                written.extend(_capture_collection_access(browser, cfg, section_dir))
        finally:
            browser.close()
    return written


def capture_models(cfg: CaptureConfig) -> list[Path]:
    """Capture screenshots for the Configure models how-to guides."""
    section_dir = cfg.out_dir / "models"
    section_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=BROWSER_ARGS)
        try:
            if cfg.want("model-picker"):
                written.extend(_capture_model_picker(browser, cfg, section_dir))
        finally:
            browser.close()
    return written


DASHBOARD_DOCS = ROOT / "docs" / "how-to" / "dashboards"


def _doc_files(page: Path, target: Path) -> dict[str, Path]:
    """Write the titled code blocks of a docs page to ``target``, so a capture runs what the page shows."""
    text = page.read_text(encoding="utf-8")
    written = {}
    for indent, title, body in re.findall(r'^( *)```\w+ title="([^"]+)"\n(.*?)^\1```', text, re.M | re.S):
        if Path(title).name != title:
            raise ValueError(f"Code block title {title!r} is not a plain file name")
        lines = [line[len(indent):] for line in body.splitlines()]
        path = target / title
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written[title] = path
    return written


def _import_dashboard(page: Page, base: str, path: Path) -> str:
    """Import a dashboard file through Dashboards > New dashboard > Import a file and return its URL."""
    page.goto(f"{base}/dashboards", wait_until="domcontentloaded")
    page.get_by_text("New dashboard").first.wait_for(timeout=60_000)
    page.locator("button:right-of(:text('New dashboard'))").first.click()
    page.get_by_text("Import a file").first.click()
    page.wait_for_timeout(800)
    page.locator("input[type=file]").last.set_input_files(str(path))
    page.wait_for_url(re.compile(r".*/asset/.*"), timeout=60_000)
    return page.url.split("?")[0]


def _capture_ship_map(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """Large point maps: 10M sample positions on a DatashaderLayer with a box selection."""
    bundle = os.environ.get("FLOWDASH_DATASHADER_BUNDLE")
    if not bundle:
        raise RuntimeError("Set FLOWDASH_DATASHADER_BUNDLE to the datashader-js bundle to capture the ship map")
    import datashader_rs  # noqa: F401
    import panel_deckgl  # noqa: F401

    written: list[Path] = []
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        files = _doc_files(DASHBOARD_DOCS / "large-point-maps.md", work)
        subprocess.run([sys.executable, "make_ships.py"], cwd=work, check=True)
        files["serve.py"].write_text(files["serve.py"].read_text().replace("5077", str(port)))
        with launch_server([sys.executable, "serve.py"], cwd=work, url=f"{base}/"):
            ctx = browser.new_context(viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme="light")
            url = _import_dashboard(ctx.new_page(), base, files["ship-map.yaml"])
            ctx.close()
            for scheme in ("light", "dark"):
                ctx = browser.new_context(viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme=scheme)
                page = ctx.new_page()
                page.goto(url, wait_until="domcontentloaded")
                canvas = page.locator("canvas[data-selection-tool]").first
                canvas.wait_for(timeout=120_000)
                count = page.locator(".fd-kpi-value").first
                expect(count).to_have_text("10,000,000", timeout=120_000)
                _apply_scheme(page, scheme)
                page.wait_for_timeout(6000)
                page.get_by_text("Box", exact=True).click()
                expect(canvas).to_have_attribute("data-selection-tool", "box")
                box = canvas.bounding_box()
                if box is None:
                    raise RuntimeError("The map canvas is not visible")
                x, y = box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.35
                page.mouse.move(x, y)
                page.mouse.down()
                page.mouse.move(x + 250, y + 150, steps=10)
                page.mouse.move(x + 300, y + 200, steps=5)
                page.mouse.up()
                expect(count).not_to_have_text("10,000,000", timeout=60_000)
                page.wait_for_timeout(4000)
                written.append(save_webp(page, section_dir / f"ship-map-{scheme}.webp", cfg.quality))
                ctx.close()
    return written


class _WebhookSink:
    """A loopback HTTP server that records the JSON posts a webhook channel sends."""

    def __init__(self):
        import http.server
        import threading

        posts = self.posts = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                posts.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(204)
                self.end_headers()

            def log_message(self, *args):
                pass

        self._server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/hook"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()


def _capture_reports(browser: Browser, cfg: CaptureConfig, section_dir: Path) -> list[Path]:
    """Reports: the report made from departures-brief.yaml and a schedule sent to a webhook."""
    written: list[Path] = []
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    with _WebhookSink() as sink, tempfile.TemporaryDirectory() as tmp:
        # A copy, since schedules are kept in the project's .flowdash folder.
        project = Path(tmp) / "nyc_flights"
        shutil.copytree(NYC_FLIGHTS, project, ignore=shutil.ignore_patterns("dashboards.db", ".flowdash", "uploads"))
        files = _doc_files(DASHBOARD_DOCS / "reports.md", Path(tmp))
        delivery = files["flowdash.yaml"].read_text().replace("https://flights.example.com", base)
        with (project / "flowdash.yaml").open("a", encoding="utf-8") as f:
            f.write("\n" + delivery)
        db_path = Path(tmp) / "dashboards.db"
        subprocess.run([sys.executable, "seed.py", "--db", str(db_path)], cwd=project, check=True, stdout=subprocess.DEVNULL)
        env = dict(os.environ)
        env.pop("PANEL_COOKIE_SECRET", None)
        env["FLOWDASH_WEBHOOK_OPS"] = sink.url
        env["FLOWDASH_ALLOW_PRIVATE_ENDPOINTS"] = "127.0.0.1"
        cmd = [
            _lumen_bin(), "serve", "data/flights", "data/weather.db",
            "--project", "flowdash.yaml", "--db-path", str(db_path),
            "--basic-auth", "demo_users.json", "--cookie-secret", secrets.token_urlsafe(32),
            "--port", str(port), "--address", "127.0.0.1",
        ]
        with launch_server(cmd, cwd=project, url=f"{base}/", env=env):
            cookies = _basic_auth_cookies(browser, base, "ana", "ana-demo")
            ctx = browser.new_context(viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme="light")
            ctx.add_cookies(cookies)
            page = ctx.new_page()
            _import_dashboard(page, base, files["departures-brief.yaml"])
            page.wait_for_timeout(6000)
            page.get_by_role("button", name=re.compile("More actions", re.I)).first.click()
            page.get_by_role("menuitem", name=re.compile("Create report from this dashboard")).click()
            page.get_by_role("dialog").get_by_role("button", name="Create report").click()
            expect(page).to_have_url(re.compile(r"/asset/.*\?edit=true"), timeout=60_000)
            report_url = page.url.split("?")[0]

            page.goto(f"{base}/admin/schedules", wait_until="domcontentloaded")
            page.get_by_role("button", name=re.compile("New schedule", re.I)).first.click()
            dialog = page.get_by_role("dialog")
            dialog.get_by_role("combobox").first.click()
            page.get_by_role("option", name=re.compile(r"Departures in brief report \(report\)")).click()
            dialog.get_by_role("combobox").nth(4).click()
            page.get_by_role("option", name="Webhook ops").click()
            dialog.get_by_role("button", name="Save schedule").click()
            page.get_by_role("button", name="Send now").first.click()
            page.get_by_text("Sent now").first.wait_for(timeout=120_000)
            if not sink.posts or "336,776" not in sink.posts[-1]["text"]:
                raise RuntimeError("The webhook did not receive the report")
            ctx.close()

            for scheme in ("light", "dark"):
                ctx = browser.new_context(viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE, color_scheme=scheme)
                ctx.add_cookies(cookies)
                page = ctx.new_page()
                page.goto(f"{report_url}?edit=true", wait_until="domcontentloaded")
                page.get_by_text("26,581").first.wait_for(timeout=60_000)
                page.locator(".vega-embed").first.wait_for(timeout=60_000)
                _apply_scheme(page, scheme)
                page.wait_for_timeout(2000)
                written.append(save_webp(page, section_dir / f"report-view-{scheme}.webp", cfg.quality))

                page.goto(f"{base}/admin/schedules", wait_until="domcontentloaded")
                page.get_by_text("Sent now").first.wait_for(timeout=60_000)
                _apply_scheme(page, scheme)
                page.wait_for_timeout(1500)
                written.append(save_webp(page, section_dir / f"report-schedules-{scheme}.webp", cfg.quality))
                ctx.close()
    return written


def capture_dashboards(cfg: CaptureConfig) -> list[Path]:
    """Capture screenshots for the Dashboards and reports how-to guides."""
    section_dir = cfg.out_dir / "dashboards"
    section_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=BROWSER_ARGS)
        try:
            if cfg.want("ship-map"):
                written.extend(_capture_ship_map(browser, cfg, section_dir))
            if cfg.want("reports"):
                written.extend(_capture_reports(browser, cfg, section_dir))
        finally:
            browser.close()
    return written


SECTIONS: dict[str, Callable[[CaptureConfig], list[Path]]] = {
    "get-started": capture_get_started,
    "connect-data": capture_connect_data,
    "share": capture_share,
    "models": capture_models,
    "extend": capture_extend,
    "chat": capture_chat,
    "dashboards": capture_dashboards,
}

SECTION_GROUPS: dict[str, frozenset[str]] = {
    "get-started": frozenset({"penguins", "nyc", "notebook", "docs-local", "docs-citations"}),
    "connect-data": frozenset({"tables", "metrics", "admin-sources", "add-data"}),
    "share": frozenset({"access", "collection-access"}),
    "models": frozenset({"model-picker"}),
    "extend": frozenset({"analysis", "mcp"}),
    "chat": frozenset({"answer-steps", "documents-ui", "citations"}),
    "dashboards": frozenset({"ship-map", "reports"}),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--section",
        action="append",
        choices=[*SECTIONS, "all"],
        help="Section to capture (repeatable; defaults to all).",
    )
    group_help = "; ".join(
        f"{section}: {', '.join(sorted(groups))}"
        for section, groups in SECTION_GROUPS.items()
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help=f"Optional capture group filter within a section ({group_help}).",
    )
    parser.add_argument("--list", action="store_true", help="List available sections and exit.")
    parser.add_argument("--model", default="openrouter:openai/gpt-6-luna", help="Agent model id.")
    parser.add_argument("--out", type=Path, default=OUT, help="Base image output directory.")
    parser.add_argument("--quality", type=int, default=88, help="WebP quality (1-100).")
    args = parser.parse_args(argv)

    if args.list:
        for name in SECTIONS:
            sys.stdout.write(f"{name}\n")
        return 0

    selected = list(dict.fromkeys(args.section or ["all"]))
    if "all" in selected:
        selected = list(SECTIONS)

    if args.only:
        valid = set().union(*(SECTION_GROUPS.get(name, frozenset()) for name in selected))
        unknown = sorted(set(args.only) - valid)
        if unknown:
            parser.error(
                f"Unknown --only group(s): {', '.join(unknown)}. "
                f"Valid for {', '.join(selected)}: {', '.join(sorted(valid))}"
            )

    cfg = CaptureConfig(
        model=args.model,
        out_dir=args.out,
        only=frozenset(args.only),
        quality=args.quality,
    )
    for name in selected:
        SECTIONS[name](cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
