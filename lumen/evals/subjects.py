"""The system under evaluation and the registry ``--subject`` resolves."""
from __future__ import annotations

from importlib import import_module
from typing import (
    TYPE_CHECKING, Any, Protocol, runtime_checkable,
)

from .cases import DEFAULT_SCORING, Scoring

if TYPE_CHECKING:
    from .cases import Inputs
    from .results import Output

DEFAULT_SUBJECT = "flowdash"


@runtime_checkable
class Subject(Protocol):
    """
    The system under evaluation.

    ``build_model`` turns the CLI's model options into whatever model type the
    subject accepts, e.g. a pydantic-ai model. ``run`` receives a case's
    inputs, that model, the source built for the case fixture and its
    documents, and returns one ``Turn`` per answered prompt. It may stop early
    after a turn that errors or times out, and may attach one
    ``TurnArtifacts`` per turn.

    ``supports_architecture`` declares whether the ``Turn`` fields used by
    architecture checks (actors, planner and tool traces, view types) are
    meaningful for this subject; if not, runs are scored on outcome checks
    only. ``fingerprint`` returns a stable string describing the subject's
    agent surface (e.g. a hash of tool schemas and instructions), or None to
    leave case fingerprints unchanged. It must not depend on ``build_model``
    or ``run`` having been called.

    Subjects may also set ``requires_api_key = False`` (default True) when
    they run offline, e.g. on a pydantic-ai ``FunctionModel`` or a cassette;
    ``instructions``, the suite instructions ``build_model`` received;
    ``settings``, a JSON-serializable dict of options that change how the
    subject behaves (e.g. model settings), which is recorded with the run
    settings and is part of the case fingerprint; ``supports_documents``,
    False when ``run`` cannot take document fixtures on the model
    ``build_model`` gave, so the CLI leaves those cases out; and
    ``partial_usage()``, the ``Usage`` of the case run so far, recorded when
    it times out or raises.
    """

    name: str
    supports_architecture: bool

    def build_model(self, model: str, *, provider: str = "openai", api_key: str | None = None,
                    api: str | None = None, instructions: str = "") -> Any: ...

    def fingerprint(self) -> str | None: ...

    async def run(self, inputs: Inputs, model: Any, source: Any, documents: list[Any] | None = None) -> Output: ...


SUBJECTS: dict[str, type] = {}

# Subjects with optional dependencies, imported (and so registered) when first named.
OPTIONAL_SUBJECTS = {"flowdash": "lumen.agent.evals:FlowDashSubject"}


def register_subject(name: str):
    """Class decorator registering a subject under ``name`` for ``--subject``."""

    def decorator(cls):
        cls.name = name
        SUBJECTS[name] = cls
        return cls

    return decorator


def subject_spec(subject: Subject) -> str:
    """The ``package.module:Class`` spec that resolves to ``subject`` in a fresh process."""
    cls = type(subject)
    return f"{cls.__module__}:{cls.__qualname__}"


def resolve_subject(name: str | None = None, **params) -> Subject:
    """
    Instantiate a registered subject, ``DEFAULT_SUBJECT`` if ``name`` is
    None, or one given as ``package.module:Class``, which is imported
    (registering it as a side effect). An instance of a class without a
    ``name`` takes the spec as its name. Names in ``OPTIONAL_SUBJECTS``
    import their module first, which fails if its dependencies are not
    installed.
    """
    name = name or DEFAULT_SUBJECT
    if name not in SUBJECTS and name in OPTIONAL_SUBJECTS:
        module, _ = OPTIONAL_SUBJECTS[name].split(":", 1)
        import_module(module)
    if name in SUBJECTS:
        cls = SUBJECTS[name]
    elif ":" in name:
        module, attr = name.split(":", 1)
        cls = getattr(import_module(module), attr)
    else:
        known = ", ".join(sorted({*SUBJECTS, *OPTIONAL_SUBJECTS}))
        raise ValueError(f"Unknown eval subject {name!r}; registered: {known}")
    try:
        subject = cls(**params)
    except TypeError as exc:
        if not params:
            raise
        raise TypeError(f"Subject {name!r} does not support the option(s) {', '.join(params)}: {exc}") from exc
    if not isinstance(getattr(subject, "name", None), str):
        subject.name = name
    missing = [member for member in ("name", "supports_architecture", "build_model", "fingerprint", "run")
               if not hasattr(subject, member)]
    if missing:
        raise TypeError(f"{name!r} does not implement the Subject protocol; missing: {', '.join(missing)}")
    SUBJECTS.setdefault(subject.name, cls)
    return subject


def effective_scoring(subject: Subject, scoring: Scoring | None = None) -> Scoring:
    """A subject without architecture support is always scored on outcomes only."""
    return (scoring or DEFAULT_SCORING) if subject.supports_architecture else "outcome"
