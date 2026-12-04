from pathlib import Path

from lumen.tests import project_dir


def test_tests_run_outside_the_checkout():
    assert Path.cwd() != project_dir._started_in


def test_the_session_check_reports_files_written_to_flowdash(tmp_path, monkeypatch):
    ledger = tmp_path / ".flowdash" / "usage.json"
    ledger.parent.mkdir()
    ledger.write_text("{}")
    monkeypatch.setattr(project_dir, "_started_in", tmp_path)
    monkeypatch.setattr(project_dir, "_before", project_dir._snapshot(ledger.parent))
    assert project_dir.written_flowdash_files() == []

    audit = ledger.parent / "audit.jsonl"
    audit.write_text("{}\n")
    assert project_dir.written_flowdash_files() == [str(audit)]
