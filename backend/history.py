"""SQLite-backed persistent chat history.

All database access is parameterized and kept independent of the RAG agent.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4


DB_PATH = Path(
    os.getenv(
        "CHAT_HISTORY_DB",
        str(Path(__file__).resolve().parent.parent / "chat_history.db"),
    )
).resolve()


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 10000")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_history() -> None:
    """Create chat-history tables if they do not already exist."""
    with _connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT,
                mode TEXT,
                session_id TEXT,
                created_at TIMESTAMP,
                updated_at TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT,
                role TEXT,
                content TEXT,
                sources TEXT,
                created_at TIMESTAMP,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id) ON DELETE CASCADE
            );
            """
        )
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(conversations)")
        }
        if "session_id" not in columns:
            connection.execute("ALTER TABLE conversations ADD COLUMN session_id TEXT")


def _now() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def create_conversation(
    title: str = "New chat",
    mode: str = "genai",
    session_id: str | None = None,
) -> dict[str, Any]:
    """Create and return a conversation."""
    conversation_id = str(uuid4())
    now = _now()
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO conversations
                (id, title, mode, session_id, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (conversation_id, title[:200], mode, session_id, now, now),
        )
    conversation = get_conversation(conversation_id)
    if conversation is None:
        raise RuntimeError("Conversation could not be created.")
    return conversation


def get_conversation(conversation_id: str) -> dict[str, Any] | None:
    """Return one conversation by ID, or None if it does not exist."""
    with _connect() as connection:
        row = connection.execute(
            "SELECT id, title, mode, session_id, created_at, updated_at "
            "FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
    return dict(row) if row else None


def list_conversations() -> list[dict[str, Any]]:
    """Return conversations ordered by their most recent update."""
    with _connect() as connection:
        rows = connection.execute(
            "SELECT id, title, mode, session_id, created_at, updated_at "
            "FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def set_conversation_session_id(conversation_id: str, session_id: str) -> None:
    """Associate a conversation with a document session if it has none."""
    with _connect() as connection:
        cursor = connection.execute(
            "UPDATE conversations SET session_id = ? "
            "WHERE id = ? AND session_id IS NULL",
            (session_id, conversation_id),
        )
        if cursor.rowcount == 0:
            row = connection.execute(
                "SELECT id FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if row is None:
                raise KeyError(conversation_id)


def get_messages(conversation_id: str) -> list[dict[str, Any]]:
    """Return all messages for a conversation in chronological order."""
    with _connect() as connection:
        rows = connection.execute(
            "SELECT id, conversation_id, role, content, sources, created_at "
            "FROM messages WHERE conversation_id = ? ORDER BY id ASC",
            (conversation_id,),
        ).fetchall()
    messages: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["sources"] = json.loads(item["sources"]) if item["sources"] else []
        except json.JSONDecodeError:
            item["sources"] = []
        messages.append(item)
    return messages


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    sources: list[dict[str, Any]] | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Add a message and update the conversation timestamp and optional mode."""
    now = _now()
    serialized_sources = json.dumps(sources or [], ensure_ascii=False)
    with _connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO messages (conversation_id, role, content, sources, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (conversation_id, role, content, serialized_sources, now),
        )
        if mode is not None:
            connection.execute(
                "UPDATE conversations SET mode = ?, updated_at = ? WHERE id = ?",
                (mode, now, conversation_id),
            )
        else:
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        row = connection.execute(
            "SELECT id, conversation_id, role, content, sources, created_at "
            "FROM messages WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
    item = dict(row)
    item["sources"] = sources or []
    return item


def rename_conversation(
    conversation_id: str,
    title: str,
    mode: str | None = None,
) -> dict[str, Any]:
    """Rename a conversation."""
    now = _now()
    with _connect() as connection:
        if mode is None:
            cursor = connection.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title[:200], now, conversation_id),
            )
        else:
            cursor = connection.execute(
                "UPDATE conversations SET title = ?, mode = ?, updated_at = ? WHERE id = ?",
                (title[:200], mode, now, conversation_id),
            )
        if cursor.rowcount == 0:
            raise KeyError(conversation_id)
    conversation = get_conversation(conversation_id)
    if conversation is None:
        raise KeyError(conversation_id)
    return conversation


def delete_conversation(conversation_id: str) -> bool:
    """Delete a conversation and its messages."""
    with _connect() as connection:
        cursor = connection.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,),
        )
    return cursor.rowcount > 0


def delete_all_conversations() -> int:
    """Delete all saved conversations and return the deleted count."""
    with _connect() as connection:
        cursor = connection.execute("DELETE FROM conversations")
    return cursor.rowcount


def search_conversations(query: str) -> list[dict[str, Any]]:
    """Search conversations by title using a parameterized LIKE query."""
    pattern = f"%{query.strip()}%"
    with _connect() as connection:
        rows = connection.execute(
            "SELECT id, title, mode, session_id, created_at, updated_at "
            "FROM conversations WHERE title LIKE ? ESCAPE '\\' "
            "ORDER BY updated_at DESC",
            (pattern,),
        ).fetchall()
    return [dict(row) for row in rows]
