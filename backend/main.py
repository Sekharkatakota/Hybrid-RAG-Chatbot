import ast
import json
import logging
import os
import re
import sqlite3
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend.agent import (
    SUPPORTED_EXTENSIONS,
    HybridRAGAgent,
    _is_model_api_error,
    _upstream_status_code,
    to_text,
    validate_session_id,
)
from backend.history import (
    add_message,
    create_conversation,
    delete_all_conversations,
    delete_conversation,
    get_conversation,
    get_messages,
    initialize_history,
    list_conversations,
    rename_conversation,
    search_conversations,
    set_conversation_session_id,
)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)
app = FastAPI(title="Hybrid RAG Chatbot")
agent = HybridRAGAgent()
initialize_history()


class _LangSmithAuthLogFilter(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self._reported_auth_failure = False

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage().lower()
        is_auth_failure = (
            record.name.startswith("langsmith")
            and record.levelno >= logging.WARNING
            and ("401" in message or "authentication failed" in message)
        )
        if not is_auth_failure:
            return True
        if self._reported_auth_failure:
            return False
        self._reported_auth_failure = True
        return True


_langsmith_auth_log_filter = _LangSmithAuthLogFilter()
for _handler in logging.getLogger().handlers:
    _handler.addFilter(_langsmith_auth_log_filter)


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1)
    history: list[dict[str, Any]] = Field(default_factory=list)
    conversation_id: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)


class ConversationCreateRequest(BaseModel):
    title: str = "New chat"
    mode: str = "genai"
    session_id: str | None = None


class ConversationRenameRequest(BaseModel):
    title: str | None = None
    mode: str | None = None


def _session_or_422(session_id: str) -> str:
    try:
        return validate_session_id(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _safe_filename(filename: str) -> str:
    name = Path(filename or "upload").name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name).strip("._")
    return name[:160] or "upload"


def _looks_like_stringified_block_list(content: str) -> bool:
    return content.lstrip().startswith("[") and re.search(
        r"""['"]type['"]\s*:""", content
    ) is not None


def _parse_stringified_block_list(content: str) -> list[Any] | None:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(content)
        except (SyntaxError, ValueError):
            return None
    return parsed if isinstance(parsed, list) else None


def _sanitize_history(history: list[dict[str, Any]]) -> list[dict[str, str]]:
    sanitized: list[dict[str, str]] = []
    for item in history:
        role = item.get("role")
        if not isinstance(role, str) or not role.strip():
            continue

        content = item.get("content")
        if isinstance(content, str) and _looks_like_stringified_block_list(content):
            parsed = _parse_stringified_block_list(content)
            if parsed is None:
                logger.warning(
                    "Dropping unparseable stringified content-block history item."
                )
                continue
            content = parsed

        normalized_content = to_text(content)
        if not normalized_content.strip():
            continue

        normalized_item = {"role": role, "content": normalized_content}
        if sanitized and sanitized[-1]["role"] == role:
            sanitized[-1] = normalized_item
        else:
            sanitized.append(normalized_item)
    return sanitized


def _readable_error(exc: Exception, fallback: str) -> str:
    detail = str(exc).strip().splitlines()[0] if str(exc).strip() else fallback
    for variable in (
        "RAG_GOOGLE_API_KEY",
        "GENAI_GOOGLE_API_KEY",
        "GOOGLE_API_KEY",
        "LANGSMITH_API_KEY",
    ):
        secret = os.getenv(variable)
        if secret:
            detail = detail.replace(secret, "[redacted]")
    return detail[:300]


def _error_status_code(exc: Exception) -> int:
    if isinstance(exc, ValueError):
        return 400
    if "Missing API key" in str(exc):
        return 503
    module = type(exc).__module__
    if (
        _is_model_api_error(exc)
        or _upstream_status_code(exc) is not None
        or module.startswith(("httpx", "requests"))
    ):
        return 502
    return 500


def _remove_saved_files(paths: list[Path]) -> None:
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not remove temporary upload %s", path.name)


def _fallback_title(message: str) -> str:
    clean = " ".join(message.strip().split())
    if len(clean) > 40:
        clean = clean[:40].rstrip() + "..."
    return clean or "New chat"


def _generate_conversation_title(message: str) -> str:
    fallback = _fallback_title(message)
    try:
        llm = agent._llm("Gen AI")
        response = llm.invoke(
            "Create a short chat title for this message. "
            "Use at most 6 words and no quotes. "
            f"Message: {message}"
        )
        title = " ".join(to_text(response).strip().split())
        words = title.split()
        if words:
            return " ".join(words[:6])[:200]
    except Exception:
        logger.info("Using fallback conversation title.")
    return fallback


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/upload")
async def upload(
    session_id: str = Form(...),
    files: list[UploadFile] = File(...),
) -> dict[str, object]:
    session_id = _session_or_422(session_id)
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required.")
    upload_root = agent.upload_dir / session_id
    saved_paths: list[Path] = []
    source_names: list[str] = []
    try:
        upload_root.mkdir(parents=True, exist_ok=True)
        for upload_file in files:
            filename = _safe_filename(upload_file.filename or "upload")
            if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {filename}. Supported: PDF, TXT, MD, DOCX.",
                )
            destination = upload_root / f"{uuid4().hex}_{filename}"
            destination.write_bytes(await upload_file.read())
            saved_paths.append(destination)
            source_names.append(filename)
        chunks = await run_in_threadpool(
            agent.ingest_files, session_id, saved_paths, source_names
        )
        return {"session_id": session_id, "chunks": chunks}
    except HTTPException:
        _remove_saved_files(saved_paths)
        raise
    except Exception as exc:
        logger.exception("Document ingestion failed for session %s", session_id)
        _remove_saved_files(saved_paths)
        raise HTTPException(
            status_code=_error_status_code(exc),
            detail=_readable_error(exc, "Document ingestion failed."),
        ) from exc
    finally:
        for upload_file in files:
            await upload_file.close()


@app.post("/conversations")
def create_chat_conversation(payload: ConversationCreateRequest) -> dict[str, object]:
    try:
        session_id = (
            _session_or_422(payload.session_id)
            if payload.session_id is not None
            else None
        )
        return create_conversation(payload.title, payload.mode, session_id)
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail="Could not create conversation.") from exc


@app.get("/conversations")
def list_chat_conversations(
    search: str | None = None,
) -> dict[str, object]:
    try:
        conversations = (
            search_conversations(search)
            if search is not None
            else list_conversations()
        )
        return {"conversations": conversations}
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail="Could not load conversations.") from exc


@app.get("/conversations/{conversation_id}")
def get_chat_conversation(conversation_id: str) -> dict[str, object]:
    try:
        conversation = get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {
            "conversation": conversation,
            "messages": get_messages(conversation_id),
        }
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail="Could not load conversation.") from exc


@app.patch("/conversations/{conversation_id}")
def rename_chat_conversation(
    conversation_id: str, payload: ConversationRenameRequest
) -> dict[str, object]:
    try:
        conversation = get_conversation(conversation_id)
        if conversation is None:
            raise KeyError(conversation_id)
        title = payload.title if payload.title is not None else conversation["title"]
        return rename_conversation(conversation_id, title, payload.mode)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found.") from exc
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail="Could not rename conversation.") from exc


@app.delete("/conversations")
def delete_all_chat_history() -> dict[str, object]:
    try:
        deleted = delete_all_conversations()
        return {"deleted": deleted}
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail="Could not delete chat history.") from exc


@app.delete("/conversations/{conversation_id}")
def delete_chat_conversation(conversation_id: str) -> dict[str, str]:
    try:
        if not delete_conversation(conversation_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return {"status": "deleted", "id": conversation_id}
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail="Could not delete conversation.") from exc


@app.post("/chat")
async def chat(request: ChatRequest) -> dict[str, object]:
    conversation_id = request.conversation_id
    try:
        existing = (
            get_conversation(conversation_id) if conversation_id else None
        )
        stored_session_id = existing.get("session_id") if existing else None
        session_id = _session_or_422(stored_session_id or request.session_id)
        if conversation_id and existing and not stored_session_id:
            set_conversation_session_id(conversation_id, session_id)

        result = await run_in_threadpool(
            agent.chat,
            session_id,
            request.message,
            _sanitize_history(request.history),
            request.temperature,
        )
        try:
            if existing is None:
                existing = create_conversation(
                    title=_fallback_title(request.message),
                    mode=result["mode"],
                    session_id=session_id,
                )
                conversation_id = existing["id"]

            previous_messages = get_messages(conversation_id)
            add_message(
                conversation_id,
                "user",
                request.message,
                mode=result["mode"],
            )
            if not previous_messages:
                rename_conversation(
                    conversation_id,
                    _generate_conversation_title(request.message),
                )
            add_message(
                conversation_id,
                "assistant",
                to_text(result.get("answer")),
                sources=result.get("sources", []),
                mode=result["mode"],
            )
            result["conversation_id"] = conversation_id
        except sqlite3.Error as exc:
            logger.exception("Could not persist chat history.")
            result["history_error"] = "Could not save chat history."
        return result
    except Exception as exc:
        logger.exception("Chat request failed for session %s", session_id)
        raise HTTPException(
            status_code=_error_status_code(exc),
            detail=_readable_error(exc, "Chat request failed."),
        ) from exc


@app.get("/session/{session_id}")
def get_session(session_id: str) -> dict[str, object]:
    session_id = _session_or_422(session_id)
    try:
        return agent.session_info(session_id)
    except Exception as exc:
        logger.exception("Could not read session %s", session_id)
        raise HTTPException(status_code=500, detail="Could not read session.") from exc


@app.delete("/session/{session_id}")
def delete_session(session_id: str) -> dict[str, str]:
    session_id = _session_or_422(session_id)
    try:
        agent.clear_session(session_id)
        return {"status": "cleared", "session_id": session_id}
    except Exception as exc:
        logger.exception("Could not clear session %s", session_id)
        raise HTTPException(status_code=500, detail="Could not clear session.") from exc
