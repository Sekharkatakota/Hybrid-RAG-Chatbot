import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.agent import HybridRAGAgent


class FakeCollection:
    counts: dict[str, int] = {}

    def __init__(self, name: str) -> None:
        self.name = name

    def count(self) -> int:
        return self.counts.get(self.name, 0)


class FakeChroma:
    counts: dict[str, int] = {}

    def __init__(
        self,
        collection_name: str,
        embedding_function: object | None = None,
        persist_directory: str | None = None,
    ) -> None:
        self.collection_name = collection_name
        self._collection = FakeCollection(collection_name)
        FakeCollection.counts = FakeChroma.counts

    def add_documents(self, documents: list[object], ids: list[str]) -> None:
        self.counts[self.collection_name] = (
            self.counts.get(self.collection_name, 0) + len(documents)
        )


class CapturingGraph:
    def __init__(self) -> None:
        self.state: dict[str, object] | None = None

    def invoke(
        self, state: dict[str, object], config: dict[str, object]
    ) -> dict[str, object]:
        self.state = state
        return {"answer": "answer", "sources": [], "mode": state["mode"]}


class SessionIsolationTests(unittest.TestCase):
    def test_documents_in_one_session_do_not_route_another_to_rag(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            document = root / "notes.txt"
            document.write_text("A fact for session A.", encoding="utf-8")
            FakeChroma.counts = {}
            with patch.dict(
                os.environ,
                {
                    "CHROMA_DIR": str(root / "chroma"),
                    "UPLOAD_DIR": str(root / "uploads"),
                },
            ):
                agent = HybridRAGAgent()
                graph = CapturingGraph()
                agent._graph = graph
                with (
                    patch("backend.agent.Chroma", FakeChroma),
                    patch.object(agent, "_embeddings", return_value=object()),
                ):
                    agent.ingest_files("session_a", [document])

                    self.assertGreater(agent.session_info("session_a")["chunks"], 0)
                    self.assertEqual(agent.session_info("session_b")["chunks"], 0)

                    result = agent.run_chat("session_b", "Question", [])

        self.assertEqual(
            HybridRAGAgent._collection_name("session_a"),
            "session_session_a",
        )
        self.assertNotEqual(
            HybridRAGAgent._collection_name("session_a"),
            HybridRAGAgent._collection_name("session_b"),
        )
        self.assertEqual(result["mode"], "genai")
        self.assertIsNotNone(graph.state)
        self.assertEqual(graph.state["mode"], "genai")


if __name__ == "__main__":
    unittest.main()
