from unittest.mock import MagicMock, Mock

import panel as pn
import pytest

pytest.importorskip("duckdb")

from lumen.flowdash import documents


@pytest.mark.parametrize("missing", ["pypdf", "pypdfium2"])
def test_missing_pdf_dependency_stops_before_opening_the_folder(monkeypatch, missing):
    monkeypatch.setattr(documents, "find_spec", lambda name: None if name == missing else object())
    open_folder = Mock()
    monkeypatch.setattr(documents.DocumentLibrary, "from_folder", open_folder)
    with pytest.raises(ValueError, match=r"Install lumen\[docs\]"):
        documents.document_routes("reports", "test")
    open_folder.assert_not_called()


@pytest.mark.parametrize("error", [OSError, ValueError])
def test_unreadable_folder_does_not_expose_its_path(monkeypatch, error):
    monkeypatch.setattr(documents, "find_spec", lambda name: object())
    open_folder = Mock(side_effect=error("/private/path"))
    monkeypatch.setattr(documents.DocumentLibrary, "from_folder", open_folder)
    with pytest.raises(ValueError, match="readable local directory") as exc:
        documents.document_routes("/private/path", "test")
    assert "/private/path" not in str(exc.value)


def test_startup_releases_the_folder_and_each_page_waits_for_consent(monkeypatch):
    monkeypatch.setattr(documents, "find_spec", lambda name: object())
    monkeypatch.setattr(type(pn.state), "headers", {"Host": "localhost"})
    monkeypatch.setattr(pn.state, "on_session_destroyed", Mock())
    open_folder = MagicMock()
    monkeypatch.setattr(documents.DocumentLibrary, "from_folder", open_folder)
    agent = Mock(side_effect=ValueError("private model details"))
    monkeypatch.setattr(documents, "lumen_explore_agent", agent)

    routes = documents.document_routes("reports", "test")
    assert list(routes) == ["/"]
    open_folder.return_value.__exit__.assert_called_once_with(None, None, None)
    first, second = routes["/"](), routes["/"]()
    open_folder.assert_called_once_with("reports")
    agent.assert_not_called()

    enable, = first.main[0].select(pn.ui.Button)
    enable.clicks += 1
    agent.assert_called_once_with("test", documents=True)
    error, = first.main[0].select(pn.ui.Alert)
    assert error.visible and "model configuration" in error.object
    assert "private model details" not in error.object
    other_error, = second.main[0].select(pn.ui.Alert)
    assert not other_error.visible
