import sqlite3

from contextlib import closing

from lumen.ai.logs import ChatLogs


def _fetch_logs(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute(
            "SELECT session_id, message_id, message_index, message_user, message_content, liked, disliked, removed "
            "FROM logs ORDER BY message_index"
        ).fetchall()


def test_chat_logs_upsert_commits_string_message(tmp_path):
    db_path = tmp_path / "chat_logs.db"
    logs = ChatLogs(filename=str(db_path))
    try:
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
    finally:
        logs.conn.close()


def test_chat_logs_upsert_commits_non_string_fallback(tmp_path):
    db_path = tmp_path / "chat_logs.db"
    logs = ChatLogs(filename=str(db_path))
    try:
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
    finally:
        logs.conn.close()


def test_chat_logs_update_status(tmp_path):
    db_path = tmp_path / "chat_logs.db"
    logs = ChatLogs(filename=str(db_path))
    try:
        logs.upsert(
            session_id="session-3",
            message_id="msg-3",
            message_index=0,
            message_user="Assistant",
            message_content="Answer",
        )
        logs.update_status("msg-3", liked=True, disliked=False)
        assert _fetch_logs(db_path) == [
            ("session-3", "msg-3", 0, "Assistant", "Answer", 1, 0, 0),
        ]
    finally:
        logs.conn.close()
