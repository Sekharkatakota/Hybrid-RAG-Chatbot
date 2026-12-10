import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, TypedDict
from uuid import uuid4

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from fastembed import TextEmbedding

load_dotenv()
logger = logging.getLogger(__name__)

LANGSMITH_TRACING_ENABLED = (
    os.getenv("LANGSMITH_TRACING", "").strip().lower() == "true"
    and bool(os.getenv("LANGSMITH_API_KEY", "").strip())
)
for tracing_variable in (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING_V2",
):
    os.environ[tracing_variable] = str(LANGSMITH_TRACING_ENABLED).lower()

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
RETRIEVAL_COUNT = 15
RERANK_COUNT = 4
CONTEXT_BUDGET = 12_000


def clean_text(text: Any) -> str:
    if not isinstance(text, str):
        text = str(text)
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    return text.replace("\x00", "").strip()


class BGEEmbeddings(Embeddings):
    def __init__(self, model_name: str) -> None:
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        normalized = [clean_text(text) or " " for text in texts]
        return [embedding.tolist() for embedding in self.model.embed(normalized)]

    def embed_query(self, text: str) -> list[float]:
        normalized = clean_text(text)
        return next(self.model.query_embed(normalized)).tolist()


def to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_blocks: list[str] = []
        for block in content:
            if isinstance(block, str):
                text_blocks.append(block)
            elif (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ):
                text_blocks.append(block["text"])
        return "\n".join(text_blocks)
    return ""


def _upstream_status_code(exc: BaseException) -> int | None:
    for attribute in ("status_code", "code"):
        status_code = getattr(exc, attribute, None)
        if isinstance(status_code, int):
            return status_code
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    cause = exc.__cause__ or exc.__context__
    return _upstream_status_code(cause) if cause is not None else None


def _is_model_api_error(exc: BaseException) -> bool:
    current: BaseException | None = exc
    while current is not None:
        module = type(current).__module__
        if module.startswith(
            ("google.genai", "google.api_core", "langchain_google_genai")
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def validate_session_id(session_id: str) -> str:
    if not SESSION_ID_PATTERN.fullmatch(session_id or ""):
        raise ValueError(
            "session_id must be 1-64 characters and contain only letters, "
            "numbers, underscores, or hyphens."
        )
    return session_id


def _required_api_key(primary: str, purpose: str) -> str:
    key = os.getenv(primary) or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            f"Missing API key for {purpose}. Set {primary} or GOOGLE_API_KEY."
        )
    return key


def _model_name() -> str:
    return os.getenv("LLM_MODEL") or "gemini-3.5-flash-lite"


def _embedding_model_name() -> str:
    return os.getenv("EMBED_MODEL") or "BAAI/bge-small-en-v1.5"


def _temperature() -> float:
    return float(os.getenv("TEMPERATURE", "0.2"))


class ChatState(TypedDict, total=False):
    session_id: str
    message: str
    history: list[dict[str, str]]
    temperature: float | None
    mode: str
    query: str
    documents: list[Document]
    context: str
    answer: str
    sources: list[dict[str, Any]]


class HybridRAGAgent:
    def __init__(self) -> None:
        self.chroma_dir = Path(os.getenv("CHROMA_DIR", "chroma_db")).resolve()
        self.upload_dir = Path(os.getenv("UPLOAD_DIR", "uploaded_files")).resolve()
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._graph = self._build_graph()

    @staticmethod
    def _collection_name(session_id: str) -> str:
        validate_session_id(session_id)
        return f"session_{session_id}"

    def _collection_count(self, session_id: str) -> int:
        collection_name = self._collection_name(session_id)
        try:
            collection = Chroma(
                collection_name=collection_name,
                persist_directory=str(self.chroma_dir),
            )
            return collection._collection.count()
        except Exception as exc:
            # Chroma raises when the collection does not exist.
            if "does not exist" in str(exc).lower() or "not found" in str(exc).lower():
                return 0
            raise

    def session_info(self, session_id: str) -> dict[str, Any]:
        validate_session_id(session_id)
        return {"session_id": session_id, "chunks": self._collection_count(session_id)}

    @traceable(
        name="ingest_file",
        run_type="chain",
        enabled=LANGSMITH_TRACING_ENABLED,
    )
    def ingest_files(
        self, session_id: str, file_paths: list[Path], source_names: list[str] | None = None
    ) -> int:
        validate_session_id(session_id)
        documents: list[Document] = []
        for index, file_path in enumerate(file_paths):
            extension = file_path.suffix.lower()
            if extension not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"Unsupported file type: {file_path.name}")
            if extension == ".pdf":
                loaded = PyPDFLoader(str(file_path)).load()
            elif extension == ".docx":
                loaded = Docx2txtLoader(str(file_path)).load()
            else:
                loaded = TextLoader(str(file_path), encoding="utf-8").load()
            if not any(document.page_content.strip() for document in loaded):
                raise ValueError(
                    f"{file_path.name} contains no extractable text. "
                    "Scanned PDFs are not supported; use a text-based PDF."
                )
            for document in loaded:
                document.metadata["source"] = (
                    source_names[index]
                    if source_names and index < len(source_names)
                    else file_path.name
                )
            documents.extend(loaded)

        if not documents:
            raise ValueError("No documents were provided.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        chunks = splitter.split_documents(documents)
        cleaned_chunks: list[Document] = []
        for index, chunk in enumerate(chunks):
            try:
                chunk.page_content.encode("utf-8")
            except UnicodeEncodeError:
                logger.warning(
                    "Chunk %d contains text that cannot be encoded as UTF-8: %r",
                    index,
                    chunk.page_content[:200],
                )
            chunk.page_content = clean_text(chunk.page_content)
            if chunk.page_content:
                cleaned_chunks.append(chunk)
        chunks = cleaned_chunks
        if not chunks:
            raise ValueError(
                "No text remained after cleaning the extracted document chunks."
            )

        embeddings = self._embeddings()
        vector_store = Chroma(
            collection_name=self._collection_name(session_id),
            embedding_function=embeddings,
            persist_directory=str(self.chroma_dir),
        )
        try:
            vector_store.add_documents(chunks, ids=[str(uuid4()) for _ in chunks])
        except Exception as exc:
            error_text = str(exc).lower()
            if "dimension" in error_text or "dimensional" in error_text:
                raise RuntimeError(
                    "The existing Chroma vectors use incompatible embedding dimensions. "
                    "Clear this session and upload the documents again."
                ) from exc
            raise
        return self._collection_count(session_id)

    def clear_session(self, session_id: str) -> None:
        validate_session_id(session_id)
        collection_name = self._collection_name(session_id)
        try:
            store = Chroma(
                collection_name=collection_name,
                persist_directory=str(self.chroma_dir),
            )
            store.delete_collection()
        except Exception as exc:
            if "does not exist" not in str(exc).lower() and "not found" not in str(exc).lower():
                raise
        session_dir = self.upload_dir / session_id
        if session_dir.exists():
            shutil.rmtree(session_dir)

    def run_chat(
        self,
        session_id: str,
        message: str,
        history: list[dict[str, str]],
        temperature: float | None = None,
    ) -> dict[str, Any]:
        validate_session_id(session_id)
        mode = "rag" if self._collection_count(session_id) > 0 else "genai"
        result = self._graph.invoke(
            {
                "session_id": session_id,
                "message": message,
                "history": history,
                "temperature": temperature,
                "mode": mode,
                "sources": [],
            },
            config={
                "run_name": "hybrid_rag_chat",
                "tags": ["hybrid-rag"],
                "metadata": {"session_id": session_id, "mode": mode},
            },
        )
        return {
            "answer": to_text(result.get("answer")),
            "sources": result.get("sources", []),
            "mode": result["mode"],
        }

    def chat(
        self,
        session_id: str,
        message: str,
        history: list[dict[str, str]],
        temperature: float | None = None,
    ) -> dict[str, Any]:
        return self.run_chat(session_id, message, history, temperature)

    def _embeddings(self) -> BGEEmbeddings:
        return BGEEmbeddings(_embedding_model_name())

    def _llm(
        self, purpose: str, temperature: float | None = None
    ) -> ChatGoogleGenerativeAI:
        key_name = "GENAI_GOOGLE_API_KEY" if purpose == "Gen AI" else "RAG_GOOGLE_API_KEY"
        return ChatGoogleGenerativeAI(
            model=_model_name(),
            temperature=_temperature() if temperature is None else temperature,
            google_api_key=_required_api_key(key_name, purpose),
        )

    def _build_graph(self):
        graph = StateGraph(ChatState)
        graph.add_node("rewrite_query", self._rewrite_query)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("rerank", self._rerank)
        graph.add_node("build_context", self._build_context)
        graph.add_node("generate_rag", self._generate_rag)
        graph.add_node("generate_genai", self._generate_genai)
        graph.add_conditional_edges(
            START,
            lambda state: (
                "rewrite_query" if state["mode"] == "rag" else "generate_genai"
            ),
            {"rewrite_query": "rewrite_query", "generate_genai": "generate_genai"},
        )
        graph.add_edge("rewrite_query", "retrieve")
        graph.add_edge("retrieve", "rerank")
        graph.add_edge("rerank", "build_context")
        graph.add_edge("build_context", "generate_rag")
        graph.add_edge("generate_rag", END)
        graph.add_edge("generate_genai", END)
        return graph.compile()

    def _rewrite_query(self, state: ChatState) -> dict[str, str]:
        history = state.get("history", [])[-6:]
        history_text = "\n".join(
            f"{item['role']}: {item['content']}" for item in history
        )
        prompt = (
            "Rewrite the latest user question as a standalone search query using "
            "the conversation history only to resolve references. Preserve the "
            "question's intent. Return only the query.\n\n"
            f"Conversation:\n{history_text or '(no prior messages)'}\n\n"
            f"Latest question: {state['message']}"
        )
        response = self._llm("RAG", state.get("temperature")).invoke(prompt)
        query = to_text(response.content).strip()
        return {"query": query or state["message"]}

    def _retrieve(self, state: ChatState) -> dict[str, list[Document]]:
        store = Chroma(
            collection_name=self._collection_name(state["session_id"]),
            embedding_function=self._embeddings(),
            persist_directory=str(self.chroma_dir),
        )
        return {
            "documents": store.similarity_search(state["query"], k=RETRIEVAL_COUNT)
        }

    def _rerank(self, state: ChatState) -> dict[str, list[Document]]:
        documents = state.get("documents", [])
        if len(documents) <= 1:
            return {"documents": documents[:RERANK_COUNT]}
        numbered = "\n\n".join(
            f"[{index}] {document.page_content[:2000]}"
            for index, document in enumerate(documents, start=1)
        )
        prompt = (
            "Select the four most relevant passages for answering the question. "
            "Return only a JSON array of their 1-based passage numbers, in "
            "relevance order. Do not invent numbers.\n\n"
            f"Question: {state['query']}\n\nPassages:\n{numbered}"
        )
        try:
            response = self._llm("RAG", state.get("temperature")).invoke(prompt)
            numbers = [
                int(number)
                for number in re.findall(r"\d+", to_text(response.content))
                if 1 <= int(number) <= len(documents)
            ]
            selected: list[Document] = []
            for number in numbers:
                document = documents[number - 1]
                if document not in selected:
                    selected.append(document)
                if len(selected) == RERANK_COUNT:
                    break
            return {"documents": selected or documents[:RERANK_COUNT]}
        except Exception:
            logger.warning("Gemini reranking failed; retaining vector-search order.", exc_info=True)
            return {"documents": documents[:RERANK_COUNT]}

    def _build_context(self, state: ChatState) -> dict[str, Any]:
        context_parts: list[str] = []
        sources: list[dict[str, Any]] = []
        used = 0
        for document in state.get("documents", []):
            source_number = len(sources) + 1
            source = str(document.metadata.get("source", "Unknown"))
            page = document.metadata.get("page")
            label = f"[Source {source_number}] {source}"
            if page is not None:
                label += f" (page {int(page) + 1})"
            prefix = f"{label}\n"
            remaining = CONTEXT_BUDGET - used - len(prefix)
            if remaining <= 0:
                break
            text = document.page_content[:remaining]
            context_parts.append(prefix + text)
            sources.append(
                {
                    "id": f"Source {source_number}",
                    "filename": source,
                    "page": int(page) + 1 if page is not None else None,
                }
            )
            used += len(prefix) + len(text)
            if len(text) < len(document.page_content):
                break
        return {
            "documents": state.get("documents", []),
            "context": "\n\n".join(context_parts),
            "sources": sources,
        }

    def _generate_rag(self, state: ChatState) -> dict[str, str]:
        prompt = (
            "Answer the question using ONLY the supplied context. If the context "
            "does not contain the answer, say exactly that it was not found in "
            "the uploaded documents instead of guessing. Cite factual statements "
            "with [Source n] using the source labels shown. Be concise.\n\n"
            f"Context:\n{state.get('context', '') or '(no relevant context)'}\n\n"
            f"Question: {state['message']}"
        )
        response = self._llm("RAG", state.get("temperature")).invoke(prompt)
        return {"answer": to_text(response.content).strip(), "mode": "rag"}

    def _generate_genai(self, state: ChatState) -> dict[str, str]:
        messages = state.get("history", [])[-6:]
        conversation = "\n".join(
            f"{item['role']}: {item['content']}" for item in messages
        )
        prompt = (
            "You are a helpful assistant. Answer the user's latest message "
            "naturally.\n\n"
            f"Recent conversation:\n{conversation or '(no prior messages)'}\n\n"
            f"User: {state['message']}"
        )
        response = self._llm("Gen AI", state.get("temperature")).invoke(prompt)
        return {"answer": to_text(response.content).strip(), "mode": "genai"}
