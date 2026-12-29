import json
import time

from io import BytesIO
from types import SimpleNamespace

import pytest
import yaml

from panel.util import base64url_encode
from panel_flowdash.auth import Identity
from tornado.web import create_signed_value

from lumen.documents.policy import Access

CANARY = "privatecanary"

# The first private question opens the chat view and loads its bundles before the
# approval card shows, which takes several seconds on a busy shared CI runner.
FIRST_QUESTION_TIMEOUT = 30_000


def app(user="alice", admin=True, groups=()):
    return SimpleNamespace(
        identity=Identity(user, oauth_user=user, groups=frozenset(groups)),
        still_admin=lambda: admin,
    )


@pytest.fixture(name="spec")
def document_spec(tmp_path):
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


@pytest.fixture(name="project")
def document_project(tmp_path, spec):
    from lumen.flowdash.project import load_project

    path = tmp_path / "flowdash.yaml"
    path.write_text(yaml.safe_dump(spec))
    return load_project(path)


@pytest.fixture(name="service")
def document_service(project):
    from lumen.flowdash.documents import ProjectDocuments

    return ProjectDocuments(project)


def publish(service, collection, title):
    store = service._store.with_access(lambda *_: Access("alice", write=True))
    return store.publish(
        store.prepare(collection, title), BytesIO(b"test"), title=title, parser_profile=service._config.launcher.profile,
    ).document_id


def _login(user, secret, age=0):
    info = {"login": user, "email": f"{user}@example.org", "email_verified": True, "exp": int(time.time()) + 3600}
    values = {"user": user, "id_token": base64url_encode(json.dumps(info))}
    issued = time.time() - age
    cookies = [
        f"{key}={create_signed_value(secret, key, value, clock=lambda: issued).decode()}"
        for key, value in values.items()
    ]
    return "; ".join(cookies)
