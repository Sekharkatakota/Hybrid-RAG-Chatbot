import ast
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").strip().rstrip("/")


def _normalize_saved_content(content: Any) -> str:
    """Convert saved model content blocks into displayable text."""
    if isinstance(content, str):
        if content.lstrip().startswith("[") and re.search(
            r"""['"]type['"]\s*:""", content
        ):
            try:
                try:
                    content = json.loads(content)
                except json.JSONDecodeError:
                    content = ast.literal_eval(content)
            except (SyntaxError, ValueError):
                return ""
            if not isinstance(content, list):
                return ""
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
    return content if isinstance(content, str) else ""


def _normalize_saved_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize saved messages and merge adjacent messages from one role."""
    normalized: list[dict[str, Any]] = []
    for item in messages:
        if not isinstance(item, dict):
            continue
        content = _normalize_saved_content(item.get("content"))
        if not content.strip():
            continue
        normalized_item = {**item, "content": content}
        if normalized and normalized[-1].get("role") == normalized_item.get("role"):
            normalized[-1] = normalized_item
        else:
            normalized.append(normalized_item)
    return normalized


def _request_error_detail(exc: requests.RequestException) -> str:
    """Extract a useful detail string from an HTTP request error."""
    response = exc.response
    if response is None:
        return str(exc)
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
        return payload["detail"]
    return response.text or str(exc)


st.set_page_config(page_title="Hybrid RAG Chatbot", page_icon="📚")

# --- Claude-inspired warm visual theme ---
# This block is UI-only. Existing session state, API endpoints, and upload/chat
# payloads below remain the source of truth for application behavior.
CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Libre+Caslon+Text:wght@400&display=swap');

:root {
    --page: #FAF9F5;
    --sidebar: #F0EEE6;
    --text: #1F1E1D;
    --muted: #706D67;
    --line: #DEDACE;
    --accent: #C96442;
    --accent-dark: #A95034;
    --beige: #F0EEE6;
}

html, body, [class*="css"] {
    font-family: "Inter", sans-serif;
    color: var(--text);
}

.stApp {
    background: var(--page);
}

/* Hide the native Streamlit chrome. */
header[data-testid="stHeader"],
#MainMenu,
footer,
[data-testid="stToolbar"] {
    display: none !important;
}

[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid var(--line);
    min-width: 260px;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 22px 18px 18px;
}

[data-testid="stSidebar"] h1 {
    display: flex;
    align-items: center;
    gap: 9px;
    margin: 2px 0 18px;
    font-size: 15px;
    font-weight: 600;
    line-height: 1.2;
}

[data-testid="stSidebar"] h1::before {
    content: "✻";
    color: var(--accent);
    font-size: 28px;
    font-weight: 400;
}

.chat-search input {
    border-radius: 10px !important;
}

.chat-group-title {
    color: var(--muted);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: .08em;
    text-transform: uppercase;
    margin: 12px 4px 5px;
}

.chat-row {
    display: flex;
    align-items: center;
    width: 100%;
    min-height: 34px;
}

.chat-row-active {
    background: rgba(201, 100, 66, .10) !important;
}

.chat-title {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.sidebar-section-title {
    color: var(--muted);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: .09em;
    text-transform: uppercase;
    margin: 18px 0 8px;
}

.new-chat {
    width: 100%;
    border: 1px solid var(--line) !important;
    background: rgba(255,255,255,.55) !important;
    color: var(--text) !important;
    border-radius: 12px !important;
    height: 42px;
    text-align: left;
    margin-bottom: 4px;
}

.mode-badge {
    display: inline-flex;
    align-items: center;
    width: fit-content;
    border-radius: 999px;
    padding: 7px 10px;
    font-size: 12px;
    font-weight: 600;
    margin-top: 10px;
}

.mode-genai {
    color: #3D648C;
    background: #DFEAF4;
}

.mode-rag {
    color: #397454;
    background: #DCEADF;
}

.file-chip {
    display: inline-flex;
    align-items: center;
    max-width: 100%;
    gap: 6px;
    margin: 4px 4px 4px 0;
    padding: 6px 9px;
    border: 1px solid var(--line);
    border-radius: 999px;
    background: rgba(255,255,255,.48);
    color: #57534E;
    font-size: 11px;
}

.file-chip span {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

/* Compact, warm Streamlit controls in the sidebar. */
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
    border-radius: 10px;
    border: 1px solid var(--line);
    color: var(--text);
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: rgba(255,255,255,.45);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 8px;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    border: 0;
    padding: 4px;
}

.settings-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
    margin-bottom: -4px;
}

.sidebar-bottom {
    position: absolute;
    left: 18px;
    right: 18px;
    bottom: 18px;
}

.clear-button button {
    background: transparent !important;
    color: #77736C !important;
}

/* Main chat column. */
.block-container {
    max-width: 860px;
    padding-top: 1.8rem;
    padding-bottom: 7rem;
}

.empty-state {
    min-height: calc(100vh - 230px);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding-bottom: 24px;
}

.empty-greeting {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    margin: 0 0 24px;
    font-family: "Libre Caslon Text", Georgia, serif;
    font-size: clamp(34px, 5vw, 48px);
    line-height: 1.15;
    letter-spacing: -.025em;
}

.greeting-star {
    color: var(--accent);
    font-family: "Inter", sans-serif;
    font-size: 44px;
    font-weight: 400;
}

.empty-help {
    color: var(--muted);
    font-size: 13px;
    margin-top: 12px;
}

/* Center the chat input as a wide card in the empty state. */
[data-testid="stChatInput"] {
    width: min(760px, calc(100vw - 320px));
    max-width: 760px;
    margin: 0 auto;
    border-radius: 16px;
    background: rgba(255,255,255,.92);
    border: 1px solid #DAD5C9;
    box-shadow: 0 8px 30px rgba(83,70,49,.07);
}

[data-testid="stChatInput"] textarea {
    min-height: 64px !important;
    font-size: 15px;
    padding: 16px 16px 44px 16px;
}

[data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"] {
    background: var(--accent) !important;
    color: white !important;
    border: 0;
    border-radius: 50% !important;
}

.main-chat-column {
    max-width: 760px;
    margin: 0 auto;
}

/* Chat message layout and bubbles. */
[data-testid="stChatMessage"] {
    max-width: 760px;
    margin: 0 auto 20px;
    padding: 8px 0;
}

[data-testid="stChatMessage"][data-testid*="user"] {
    justify-content: flex-end;
}

[data-testid="stChatMessage"] [data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessage"] [data-testid="stChatMessageAvatarAssistant"] {
    background: transparent !important;
}

[data-testid="stChatMessageAvatarAssistant"]::before {
    content: "✻";
    color: var(--accent);
    font-size: 19px;
}

[data-testid="stChatMessageAvatarUser"] {
    display: none;
}

div[data-testid="stChatMessage"] > div:last-child {
    min-width: 0;
}

div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    > div:last-child {
    max-width: 72%;
    background: var(--beige);
    border-radius: 16px 16px 4px 16px;
    padding: 12px 16px;
}

.assistant-avatar {
    color: var(--accent);
    font-size: 20px;
    margin-right: 8px;
}

.mode-caption {
    color: var(--muted);
    font-size: 11px;
    margin: 8px 0 6px;
}

.thinking {
    color: var(--muted);
    font-size: 13px;
    animation: thinking-pulse 1.4s ease-in-out infinite;
}

.thinking-dots::after {
    content: "";
    animation: thinking-dots 1.4s steps(4, end) infinite;
}

@keyframes thinking-dots {
    0% { content: ""; }
    25% { content: "."; }
    50% { content: ".."; }
    75%, 100% { content: "..."; }
}

@keyframes thinking-pulse {
    50% { opacity: .55; }
}

@media (max-width: 900px) {
    [data-testid="stSidebar"] {
        min-width: 220px;
    }
    [data-testid="stChatInput"] {
        width: calc(100vw - 250px);
    }
}

@media (max-width: 640px) {
    [data-testid="stSidebar"] {
        min-width: 86vw;
    }
    [data-testid="stChatInput"] {
        width: calc(100vw - 32px);
    }
    .empty-greeting {
        font-size: 32px;
    }
    .empty-state {
        min-height: calc(100vh - 180px);
    }
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
        > div:last-child {
        max-width: 88%;
    }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
st.session_state.messages = _normalize_saved_messages(st.session_state.messages)
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "file_uploader_key" not in st.session_state:
    st.session_state.file_uploader_key = str(uuid.uuid4())
if "temperature" not in st.session_state:
    try:
        st.session_state.temperature = float(os.getenv("TEMPERATURE", "0.2"))
    except ValueError:
        st.session_state.temperature = 0.2

session_id = st.session_state.session_id

if "current_conversation_id" not in st.session_state:
    st.session_state.current_conversation_id = None
if "new_chat_requested" not in st.session_state:
    st.session_state.new_chat_requested = False
if "conversation_mode" not in st.session_state:
    st.session_state.conversation_mode = "genai"


def _api_error(exc: requests.RequestException) -> str:
    """Return a user-facing detail for a backend request error."""
    return _request_error_detail(exc)


def _load_conversations(search: str = "") -> list[dict[str, Any]]:
    """Fetch saved conversations, optionally filtered by title search."""
    try:
        params = {"search": search} if search else None
        response = requests.get(
            f"{BACKEND_URL}/conversations",
            params=params,
            timeout=10,
        )
        response.raise_for_status()
        return response.json().get("conversations", [])
    except requests.RequestException as exc:
        st.error(f"Could not load chat history: {_api_error(exc)}")
        return []


def _load_conversation(conversation_id: str) -> None:
    """Load a saved conversation, including each assistant message's sources."""
    try:
        response = requests.get(
            f"{BACKEND_URL}/conversations/{conversation_id}",
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        conversation = payload["conversation"]
        st.session_state.current_conversation_id = conversation["id"]
        st.session_state.conversation_mode = conversation.get("mode", "genai")
        if conversation.get("session_id"):
            st.session_state.session_id = conversation["session_id"]
        else:
            st.session_state.session_id = str(uuid.uuid4())
        st.session_state.chunk_count = 0
        st.session_state.processed_files = []
        st.session_state.file_uploader_key = str(uuid.uuid4())
        st.session_state.messages = [
            {
                "role": message["role"],
                "content": message["content"],
                "mode": (
                    conversation.get("mode", "genai")
                    if message["role"] == "assistant"
                    else None
                ),
                "sources": message.get("sources", []),
            }
            for message in payload["messages"]
        ]
        st.session_state.messages = _normalize_saved_messages(
            st.session_state.messages
        )
        st.rerun()
    except requests.RequestException as exc:
        st.error(f"Could not open conversation: {_api_error(exc)}")


def display_sources(sources: list[dict[str, Any]]) -> None:
    """Render web links and document citations for an assistant response."""
    for source in sources:
        if not isinstance(source, dict):
            continue
        url = source.get("url") or source.get("link")
        if source.get("type") == "web" or url:
            title = source.get("title") or url or "Web source"
            if url:
                st.markdown(f"[{title}]({url})")
            else:
                st.markdown(str(title))
            snippet = source.get("snippet")
            if snippet:
                st.caption(str(snippet))
            continue

        filename = source.get("filename") or source.get("source") or "Unknown"
        citation = str(filename)
        page = source.get("page")
        if page is not None:
            citation += f" · p. {page}"
        st.markdown(f"📄 {citation}")


def _group_conversations(
    conversations: list[dict[str, Any]],
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Group conversations into recent date ranges for the sidebar."""
    now = datetime.now(timezone.utc)
    groups: dict[str, list[dict[str, Any]]] = {
        "Today": [],
        "Yesterday": [],
        "Previous 7 days": [],
        "Older": [],
    }
    for conversation in conversations:
        raw = conversation.get("updated_at") or conversation.get("created_at")
        try:
            updated = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            updated = now
        age = now.date() - updated.date()
        if age.days == 0:
            label = "Today"
        elif age.days == 1:
            label = "Yesterday"
        elif age.days < 7:
            label = "Previous 7 days"
        else:
            label = "Older"
        groups[label].append(conversation)
    return [(label, items) for label, items in groups.items() if items]


if (
    st.session_state.current_conversation_id is None
    and not st.session_state.new_chat_requested
):
    initial_conversations = _load_conversations()
    if initial_conversations:
        st.session_state.current_conversation_id = initial_conversations[0]["id"]
        st.session_state.conversation_mode = initial_conversations[0].get(
            "mode", "genai"
        )
        try:
            initial_response = requests.get(
                f"{BACKEND_URL}/conversations/"
                f"{st.session_state.current_conversation_id}",
                timeout=10,
            )
            initial_response.raise_for_status()
            initial_payload = initial_response.json()
            initial_conversation = initial_payload["conversation"]
            if initial_conversation.get("session_id"):
                st.session_state.session_id = initial_conversation["session_id"]
                session_id = st.session_state.session_id
            st.session_state.messages = [
                {
                    "role": message["role"],
                    "content": message["content"],
                    "mode": st.session_state.conversation_mode
                    if message["role"] == "assistant"
                    else None,
                    "sources": message.get("sources", []),
                }
                for message in initial_payload["messages"]
            ]
        except requests.RequestException as exc:
            st.error(f"Could not open conversation: {_api_error(exc)}")

with st.sidebar:
    st.title("Hybrid RAG Chatbot")
    st.caption("Chat with Gemini and ask questions about your documents")
    if os.getenv("DEBUG", "").strip().lower() in {"1", "true", "yes"}:
        st.caption(f"Session ID: `{session_id}`")
    if st.button("+ New chat", key="new_chat", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.chunk_count = 0
        st.session_state.processed_files = []
        st.session_state.file_uploader_key = str(uuid.uuid4())
        st.session_state.current_conversation_id = None
        st.session_state.new_chat_requested = True
        st.session_state.conversation_mode = "genai"
        st.rerun()

    st.markdown(
        '<div class="sidebar-section-title">Chats</div>',
        unsafe_allow_html=True,
    )
    chat_search = st.text_input(
        "Search chats",
        key="chat_search",
        placeholder="Search chats",
        label_visibility="collapsed",
    )
    conversations = _load_conversations(chat_search)
    for group, items in _group_conversations(conversations):
        st.markdown(
            f'<div class="chat-group-title">{group}</div>',
            unsafe_allow_html=True,
        )
        for conversation in items:
            active = (
                conversation["id"] == st.session_state.current_conversation_id
            )
            title = str(conversation.get("title") or "New chat")
            button_label = ("• " if active else "") + title
            if st.button(
                button_label,
                key=f"chat_{conversation['id']}",
                use_container_width=True,
            ):
                st.session_state.new_chat_requested = False
                _load_conversation(conversation["id"])
            with st.expander("...", expanded=False):
                rename_key = f"rename_{conversation['id']}"
                new_title = st.text_input(
                    "Rename",
                    value=title,
                    key=rename_key,
                    label_visibility="collapsed",
                )
                if st.button(
                    "Save name",
                    key=f"rename_save_{conversation['id']}",
                    use_container_width=True,
                ):
                    try:
                        response = requests.patch(
                            f"{BACKEND_URL}/conversations/{conversation['id']}",
                            json={"title": new_title.strip() or "New chat"},
                            timeout=10,
                        )
                        response.raise_for_status()
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(
                            f"Could not rename conversation: {_api_error(exc)}"
                        )
                delete_confirm = st.checkbox(
                    "Confirm delete",
                    key=f"delete_confirm_{conversation['id']}",
                )
                if st.button(
                    "Delete",
                    key=f"delete_{conversation['id']}",
                    disabled=not delete_confirm,
                    use_container_width=True,
                ):
                    try:
                        response = requests.delete(
                            f"{BACKEND_URL}/conversations/{conversation['id']}",
                            timeout=10,
                        )
                        response.raise_for_status()
                        if (
                            st.session_state.current_conversation_id
                            == conversation["id"]
                        ):
                            st.session_state.current_conversation_id = None
                            st.session_state.new_chat_requested = False
                            st.session_state.messages = []
                            st.session_state.conversation_mode = "genai"
                        st.rerun()
                    except requests.RequestException as exc:
                        st.error(
                            f"Could not delete conversation: {_api_error(exc)}"
                        )

    st.markdown(
        '<div class="sidebar-section-title">Documents</div>',
        unsafe_allow_html=True,
    )
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, MD, or DOCX files",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"document_uploader_{st.session_state.file_uploader_key}",
    )
    if st.button(
        "Process documents",
        disabled=not uploaded_files,
        use_container_width=True,
    ):
        try:
            multipart = [
                (
                    "files",
                    (
                        file.name,
                        file.getvalue(),
                        file.type or "application/octet-stream",
                    ),
                )
                for file in uploaded_files
            ]
            response = requests.post(
                f"{BACKEND_URL}/upload",
                data={"session_id": session_id},
                files=multipart,
                timeout=300,
            )
            response.raise_for_status()
            st.session_state.chunk_count = response.json()["chunks"]
            existing = set(st.session_state.processed_files)
            existing.update(file.name for file in uploaded_files)
            st.session_state.processed_files = sorted(existing)
            st.session_state.conversation_mode = "rag"
            if st.session_state.current_conversation_id:
                try:
                    requests.patch(
                        f"{BACKEND_URL}/conversations/"
                        f"{st.session_state.current_conversation_id}",
                        json={"mode": "rag"},
                        timeout=10,
                    ).raise_for_status()
                except requests.RequestException as exc:
                    st.error(
                        f"Could not update conversation mode: {_api_error(exc)}"
                    )
            st.success(
                f"Processed documents into {st.session_state.chunk_count} chunks."
            )
        except requests.RequestException as exc:
            st.error(f"Could not process documents: {_request_error_detail(exc)}")

    try:
        status_response = requests.get(
            f"{BACKEND_URL}/session/{session_id}", timeout=10
        )
        status_response.raise_for_status()
        st.session_state.chunk_count = status_response.json()["chunks"]
    except requests.RequestException as exc:
        st.error(f"Backend unavailable: {exc}")

    if st.session_state.processed_files:
        chips = ""
        for name in st.session_state.processed_files:
            icon = "📄" if Path(name).suffix.lower() == ".pdf" else "📝"
            chips += (
                f'<span class="file-chip"><span>{icon}</span>'
                f'<span>{name}</span></span>'
            )
        st.markdown(chips, unsafe_allow_html=True)

    if (
        st.session_state.chunk_count
        or st.session_state.conversation_mode == "rag"
    ):
        document_count = len(st.session_state.processed_files)
        st.markdown(
            f'<div class="mode-badge mode-rag">RAG mode'
            f'{" (" + str(document_count) + " docs)" if document_count else ""}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="mode-badge mode-genai">Gen AI mode</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="sidebar-section-title">Settings</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="settings-row"><span>Temperature</span>'
        f'<span>{st.session_state.temperature:.2f}</span></div>',
        unsafe_allow_html=True,
    )
    st.session_state.temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=float(st.session_state.temperature),
        step=0.05,
        label_visibility="collapsed",
    )

    st.markdown(
        '<div class="sidebar-section-title">History</div>',
        unsafe_allow_html=True,
    )
    delete_history_confirm = st.checkbox(
        "Confirm delete all history",
        key="delete_all_history_confirm",
    )
    if st.button(
        "Delete all history",
        disabled=not delete_history_confirm,
        use_container_width=True,
    ):
        try:
            response = requests.delete(
                f"{BACKEND_URL}/conversations",
                timeout=30,
            )
            response.raise_for_status()
            st.session_state.current_conversation_id = None
            st.session_state.new_chat_requested = False
            st.session_state.messages = []
            st.session_state.conversation_mode = "genai"
            st.rerun()
        except requests.RequestException as exc:
            st.error(f"Could not delete chat history: {_api_error(exc)}")

    st.markdown('<div class="sidebar-bottom">', unsafe_allow_html=True)
    st.markdown('<div class="clear-button">', unsafe_allow_html=True)

    if st.button("Clear documents & chat", use_container_width=True):
        try:
            response = requests.delete(
                f"{BACKEND_URL}/session/{session_id}", timeout=30
            )
            response.raise_for_status()
            st.session_state.messages = []
            st.session_state.chunk_count = 0
            st.session_state.processed_files = []
            st.session_state.conversation_mode = "genai"
            if st.session_state.current_conversation_id:
                try:
                    requests.patch(
                        f"{BACKEND_URL}/conversations/"
                        f"{st.session_state.current_conversation_id}",
                        json={"mode": "genai"},
                        timeout=10,
                    ).raise_for_status()
                except requests.RequestException as exc:
                    st.error(
                        f"Could not update conversation mode: {_api_error(exc)}"
                    )
            st.rerun()
        except requests.RequestException as exc:
            st.error(f"Could not clear session: {_request_error_detail(exc)}")
    st.markdown("</div></div>", unsafe_allow_html=True)

if not st.session_state.messages:
    st.markdown(
        '<div class="empty-state">'
        '<div class="empty-greeting"><span class="greeting-star">✻</span>'
        '<span>How can I help you today?</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )

main_chat_placeholder = st.container()
with main_chat_placeholder:
    st.markdown('<div class="main-chat-column">', unsafe_allow_html=True)
    for item in st.session_state.messages:
        with st.chat_message(item["role"]):
            if item.get("error"):
                st.error(item["content"])
                continue
            st.markdown(item["content"])
            if item["role"] == "assistant":
                badge = (
                    "Answered from your documents"
                    if item.get("mode") == "rag"
                    else "Gen AI answer"
                )
                st.markdown(
                    f'<div class="mode-caption">{badge}</div>',
                    unsafe_allow_html=True,
                )
                sources = item.get("sources", [])
                if sources:
                    display_sources(sources)
    st.markdown("</div>", unsafe_allow_html=True)

if question := st.chat_input("How can I help you today?"):
    if st.session_state.current_conversation_id is None:
        try:
            create_response = requests.post(
                f"{BACKEND_URL}/conversations",
                json={
                    "title": "New chat",
                    "mode": "genai",
                    "session_id": session_id,
                },
                timeout=10,
            )
            create_response.raise_for_status()
            st.session_state.current_conversation_id = create_response.json()["id"]
            st.session_state.new_chat_requested = False
        except requests.RequestException as exc:
            st.error(f"Could not create conversation: {_api_error(exc)}")
            st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    history = [
        {"role": item["role"], "content": item["content"]}
        for item in st.session_state.messages[:-1]
    ]
    with st.chat_message("assistant"):
        thinking = st.empty()
        thinking.markdown(
            '<div class="thinking">thinking<span class="thinking-dots"></span></div>',
            unsafe_allow_html=True,
        )
        try:
            response = requests.post(
                f"{BACKEND_URL}/chat",
                json={
                    "session_id": session_id,
                    "message": question,
                    "history": history,
                    "temperature": st.session_state.temperature,
                    "conversation_id": st.session_state.current_conversation_id,
                },
                timeout=180,
            )
            response.raise_for_status()
            result = response.json()
            if result.get("conversation_id"):
                st.session_state.current_conversation_id = result["conversation_id"]
            st.session_state.conversation_mode = result["mode"]
            if result.get("history_error"):
                st.error(result["history_error"])
            answer = _normalize_saved_content(result.get("answer"))
            thinking.empty()
            if answer.strip():
                st.markdown(answer)
            else:
                st.error("The model response contained no readable text.")
            badge = (
                "Answered from your documents"
                if result["mode"] == "rag"
                else "Gen AI answer"
            )
            st.markdown(
                f'<div class="mode-caption">{badge}</div>',
                unsafe_allow_html=True,
            )
            if result.get("sources"):
                display_sources(result["sources"])
            if answer.strip():
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "mode": result["mode"],
                        "sources": result.get("sources", []),
                    }
                )
        except requests.RequestException as exc:
            thinking.empty()
            error_message = f"Chat request failed: {_request_error_detail(exc)}"
            st.error(error_message)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_message, "error": True}
            )
