from importlib.util import find_spec

import pytest

if find_spec("panel_flowdash") is None:
    # lumen.agent runs on panel-flowdash, which needs Python 3.12.
    collect_ignore_glob = ["test_*.py"]


@pytest.fixture(autouse=True)
def _no_turn_review(monkeypatch):
    # The scripted conversations answer once; the review of a turn would ask them to answer again.
    # test_honesty.py turns it back on to test it.
    if find_spec("panel_flowdash") is None:
        return
    from lumen.agent import assistant

    monkeypatch.setattr(assistant, "REVIEW_TURNS", False)
