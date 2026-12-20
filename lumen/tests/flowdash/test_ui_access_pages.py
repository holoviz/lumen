"""Playwright UI tests for FlowDash's sign-in pages served by Lumen's FlowDash app."""
import base64
import json

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("sqlalchemy")
pytest.importorskip("pytest_playwright")

import panel as pn

from panel.tests.util import serve_and_wait
from playwright.sync_api import expect

from lumen.flowdash.app import build_routes
from lumen.flowdash.project import PROJECT_FILE

users = pytest.importorskip("panel_flowdash.users")
if not hasattr(users, "NO_ACCESS_ROUTE"):
    pytest.skip("panel-flowdash has no sign-in pages", allow_module_level=True)

from panel_flowdash.project import load_project

pytestmark = pytest.mark.filterwarnings("ignore:reference already known")

SECRET = "lumen-served-access-test"
MEMBER = "ada@example.com"
STRANGER = "mallory@example.com"
FLOWDASH_ENV = ("FLOWDASH_USERS_DATABASE_URL", "FLOWDASH_DATABASE_URL", "FLOWDASH_ADMINS")


@pytest.fixture(autouse=True)
def stop_servers():
    yield
    from panel.io.state import state

    state.kill_all_servers()


def _sign_in(context, port, email):
    """Give *context* the cookies Panel's OAuth login sets for *email*."""
    from tornado.web import create_signed_value

    def b64(data):
        return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()

    claims = {"email": email, "email_verified": True, "name": email.split("@")[0].title()}
    id_token = f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64(claims)}."
    context.add_cookies([
        {"name": name, "value": create_signed_value(SECRET, name, value).decode(), "url": f"http://127.0.0.1:{port}"}
        for name, value in {"user": email, "id_token": id_token}.items()
    ])


@pytest.fixture
def served(page, tmp_path, monkeypatch):
    """Serve Lumen's routes invite-only, behind a provider that trusts the signed ``user`` cookie."""
    from bokeh.server.auth_provider import AuthProvider
    from tornado.web import decode_signed_value

    class CookieAuth(AuthProvider):
        login_url = "/login"

        @property
        def get_user_async(self):
            async def get_user(handler):
                cookie = handler.request.cookies.get("user")
                raw = decode_signed_value(SECRET, "user", cookie.value) if cookie else None
                return raw.decode() if raw else None

            return get_user

    for name in FLOWDASH_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pn.config, "oauth_provider", "github")
    monkeypatch.setattr(pn.config, "authorize_callback", None)
    monkeypatch.setenv("PANEL_COOKIE_SECRET", SECRET)
    (tmp_path / "turbines.csv").write_text("p_name,p_cap\nAlta,6.0\n")
    project = tmp_path / PROJECT_FILE
    project.write_text("users:\n  access: invited\ngeneral:\n  admins: [auth:admin@example.com]\n")
    routes = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db", project=project)
    port = serve_and_wait(routes, page, auth_provider=CookieAuth(), subpaths=True)
    directory = users.directory_for(load_project(project, {}, lazy=True), create=True)

    def open_as(email, path="/"):
        context = page.context
        _sign_in(context, port, email)
        page.goto(f"http://127.0.0.1:{port}{path}", wait_until="domcontentloaded")
        return page

    return open_as, directory


def test_an_uninvited_account_sees_the_no_access_page(served):
    open_as, _ = served
    page = open_as(STRANGER)
    expect(page.get_by_text("You haven't been invited yet")).to_be_visible(timeout=30000)
    assert page.url.endswith(users.NO_ACCESS_ROUTE)
    expect(page.locator(".alert-danger, .bk-notification-error")).to_have_count(0)


def test_an_invite_link_opens_its_welcome_page(served):
    open_as, directory = served
    [invite] = directory.invite([MEMBER], invited_by="admin@example.com")
    page = open_as(MEMBER, f"{users.INVITE_ROUTE}/{invite.id}")
    expect(page.get_by_text("Welcome", exact=True)).to_be_visible(timeout=30000)
    expect(page.get_by_text("invited you to")).to_be_visible()
