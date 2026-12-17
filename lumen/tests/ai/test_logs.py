import sqlite3

from contextlib import closing

import pytest

from lumen.ai.logs import ChatLogs


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "chat_logs.db"


@pytest.fixture
def logs(db_path):
    logs = ChatLogs(filename=str(db_path))
    yield logs
    logs.conn.close()


def _fetch_logs(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute(
            "SELECT session_id, message_id, message_index, message_user, message_content, liked, disliked, removed "
            "FROM logs ORDER BY message_index"
        ).fetchall()


def test_chat_logs_upsert_commits_string_message(logs, db_path):
    logs.upsert(
        session_id="session-1",
        message_id="msg-1",
        message_index=0,
        message_user="User",
        message_content="Hello Lumen",
    )
    assert _fetch_logs(db_path) == [
        ("session-1", "msg-1", 0, "User", "Hello Lumen", 0, 0, 0),
    ]

    logs.upsert(
        session_id="session-1",
        message_id="msg-1",
        message_index=0,
        message_user="User",
        message_content="Hello Lumen (edited)",
    )
    assert _fetch_logs(db_path) == [
        ("session-1", "msg-1", 0, "User", "Hello Lumen (edited)", 0, 0, 0),
    ]


def test_chat_logs_upsert_commits_non_string_fallback(logs, db_path):
    payload = {"text": "fallback payload"}
    logs.upsert(
        session_id="session-2",
        message_id="msg-2",
        message_index=1,
        message_user="Assistant",
        message_content=payload,
    )
    assert _fetch_logs(db_path) == [
        ("session-2", "msg-2", 1, "Assistant", str(payload), 0, 0, 0),
    ]
