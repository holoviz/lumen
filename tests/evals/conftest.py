from lumen.tests.project_dir import (  # noqa: F401
    cwd_outside_the_checkout, pytest_sessionfinish,
)
from lumen.tests.threads import collect_unreachable_threads  # noqa: F401

try:
    import pydantic_evals  # noqa

    import lumen.ai  # noqa
except ModuleNotFoundError:
    # Without the AI dependencies (the test-core environment) there is nothing to evaluate.
    collect_ignore_glob = ["*.py"]
