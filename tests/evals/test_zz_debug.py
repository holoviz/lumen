import importlib
import sys


def test_debug_tests_module():  # TEMP debug, revert
    t = sys.modules.get("tests")
    info = [f"preloaded={t!r} path={list(getattr(t, '__path__', []) or [])}"]
    try:
        m = importlib.import_module("tests")
        info.append(f"import={m!r} file={getattr(m, '__file__', None)} path={list(getattr(m, '__path__', []) or [])}")
    except Exception as e:
        info.append(f"import error={e!r}")
    info.append(f"sys.path={sys.path[:8]}")
    info.append(f"name={__name__}")
    raise AssertionError(" | ".join(info))
