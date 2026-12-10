import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from backend import history


class ConversationSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "history.db"
        self.db_path_patch = patch.object(history, "DB_PATH", self.database_path)
        self.db_path_patch.start()

    def tearDown(self) -> None:
        self.db_path_patch.stop()
        self.temp_dir.cleanup()

    def test_existing_database_gets_session_id_column(self) -> None:
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.execute(
                """
                CREATE TABLE conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    mode TEXT,
                    created_at TIMESTAMP,
                    updated_at TIMESTAMP
                )
                """
            )
            connection.commit()

        history.initialize_history()

        with closing(sqlite3.connect(self.database_path)) as connection:
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(conversations)")
            }
        self.assertIn("session_id", columns)

    def test_conversation_session_id_is_persisted(self) -> None:
        history.initialize_history()
        conversation = history.create_conversation(
            "RAG chat", "rag", "session_123"
        )

        self.assertEqual(conversation["session_id"], "session_123")
        self.assertEqual(
            history.list_conversations()[0]["session_id"], "session_123"
        )

    def test_legacy_conversation_can_be_associated_with_session(self) -> None:
        history.initialize_history()
        conversation = history.create_conversation()

        history.set_conversation_session_id(conversation["id"], "session_456")

        self.assertEqual(
            history.get_conversation(conversation["id"])["session_id"],
            "session_456",
        )


if __name__ == "__main__":
    unittest.main()
