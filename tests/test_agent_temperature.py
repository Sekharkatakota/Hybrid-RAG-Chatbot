import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.agent import HybridRAGAgent


class AgentTemperatureTests(unittest.TestCase):
    def test_genai_chat_uses_requested_temperature(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with patch.dict(
                "os.environ",
                {
                    "CHROMA_DIR": str(root / "chroma"),
                    "UPLOAD_DIR": str(root / "uploads"),
                    "GENAI_GOOGLE_API_KEY": "test-key",
                },
            ):
                agent = HybridRAGAgent()
                model = SimpleNamespace(
                    invoke=lambda _prompt: SimpleNamespace(content="answer")
                )
                with patch(
                    "backend.agent.ChatGoogleGenerativeAI", return_value=model
                ) as model_factory:
                    result = agent._generate_genai(
                        {
                            "message": "Hello",
                            "history": [],
                            "temperature": 0.75,
                        }
                    )

        self.assertEqual(result["answer"], "answer")
        self.assertEqual(model_factory.call_args.kwargs["temperature"], 0.75)


if __name__ == "__main__":
    unittest.main()
