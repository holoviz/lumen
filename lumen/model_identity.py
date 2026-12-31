"""
Who a pydantic-ai model client acts as and where it sends requests, without
the credentials themselves. lumen.agent checks a document permission against
it and lumen.ai binds notebook sessions and caches to it, so it depends on
neither.
"""
from __future__ import annotations

import hashlib
import json
import re

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pydantic_ai.models import Model

_SECRET_PARAM = re.compile(r"key|secret|token|password|credential", re.IGNORECASE)
# Settings named like a secret that are limits on the output, kept when their value is a number
_TOKEN_LIMITS = frozenset({"max_tokens", "max_output_tokens", "max_completion_tokens", "max_new_tokens"})


def _is_secret(name: str, value: Any) -> bool:
    if name in _TOKEN_LIMITS and (value is None or (isinstance(value, int) and not isinstance(value, bool))):
        return False
    return bool(_SECRET_PARAM.search(name))


def _public_settings(settings: dict | None) -> dict | None:
    """Model settings without credentials: headers can carry an Authorization token."""
    if not settings:
        return settings
    return {k: v for k, v in settings.items() if k != "extra_headers" and not _is_secret(k, v)}


def pydantic_ai_fingerprint(model: Model) -> str:
    """The class, model name, endpoint and settings of a pydantic-ai model, never its credentials."""
    return type(model).__name__ + json.dumps({
        "system": model.system, "model": model.model_name, "base_url": model.base_url,
        "settings": _public_settings(model.settings),
    }, sort_keys=True, default=str)


# Client attributes that hand out credentials or rewrite requests when they are made, so nothing
# read beforehand tells which account a request acts as
_DYNAMIC_AUTH = (
    "_api_key_provider", "_azure_ad_token_provider", "_workload_identity_auth", "_provider", "_provider_runtime",
    "credentials", "_custom_auth",
)


def _client_settings(model: Model) -> list | None:
    """
    Who a model client acts as and where it sends requests: the request
    settings of the model and every model it wraps (headers and bodies can
    name a project or carry a key), and the client's keys, tokens,
    organization, project, region, endpoint and default headers, for the
    SDK clients whose settings are known; no client settings for a local
    FunctionModel or TestModel. None for any other client, or one whose
    credentials are decided when a request is made, which nothing then
    tells apart from another, so it is never taken for one.
    """
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.models.wrapper import WrapperModel

    settings = []
    while True:
        try:
            settings.append(json.dumps(getattr(model, "settings", None), sort_keys=True, default=repr))
        except (TypeError, ValueError):
            # Keys no sort can order, e.g. str and int mixed, tell no account apart reliably
            return None
        if not isinstance(model, WrapperModel):
            break
        model = model.wrapped
    if isinstance(model, FunctionModel | TestModel):
        return settings
    try:
        client = model.client
    except Exception:
        return None
    module = type(client).__module__.split(".")[0]
    if module in ("openai", "anthropic", "groq"):
        http = getattr(client, "_client", None)
        if (
            any(vars(client).get(name) for name in _DYNAMIC_AUTH) or callable(getattr(client, "api_key", None))
            or getattr(http, "auth", None) is not None or any(getattr(http, "event_hooks", {}).get("request", ()))
        ):
            return None
        names = (
            "api_key", "auth_token", "organization", "project", "base_url", "_api_version",
            "_azure_ad_token", "_custom_headers", "_credential_headers", "_custom_query",
        )
        return [*settings, module, type(client).__name__, *(str(getattr(client, name, None)) for name in names)]
    if module == "google":
        api = getattr(client, "_api_client", None)
        if api is None or api.vertexai or getattr(api, "_credentials", None) is not None:
            # Vertex AI acts as whichever account its credentials hold
            return None
        return [*settings, "google", str(api.api_key), str(api._http_options.base_url), str(getattr(api._http_options, "headers", None))]
    if module == "botocore":
        from botocore.credentials import Credentials

        credentials = getattr(getattr(client, "_request_signer", None), "_credentials", None)
        if type(credentials) is not Credentials:
            # Refreshable or absent credentials say nothing about the account they will act as
            return None
        return [
            *settings, "bedrock", credentials.access_key, credentials.secret_key, str(credentials.token),
            client.meta.region_name, client.meta.endpoint_url,
        ]
    return None


def model_identity(model: Model) -> str | None:
    """
    What a model client is: its class, model name, endpoint and settings
    (see pydantic_ai_fingerprint) and a digest of who it acts as (see
    _client_settings), never a credential itself. None for a client whose
    credentials are unknown: only the same client object is then the same.
    """
    settings = _client_settings(model)
    if settings is None:
        return None
    digest = hashlib.sha256(json.dumps(settings, default=str).encode()).hexdigest()[:16]
    return f"{pydantic_ai_fingerprint(model)}\0{digest}"
