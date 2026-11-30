from lumen.tests.threads import collect_unreachable_threads  # noqa: F401

try:
    import pydantic_evals  # noqa

    import lumen.ai  # noqa
except ModuleNotFoundError:
    # Without the AI dependencies (the test-core environment) there is nothing to evaluate.
    collect_ignore_glob = ["*.py"]
