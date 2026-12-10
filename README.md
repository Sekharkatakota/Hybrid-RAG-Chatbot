# Hybrid RAG Chatbot

A session-isolated document chatbot. It uses Gemini-backed retrieval when a
session has indexed documents and ordinary Gemini chat when it does not.

## Requirements

- Python 3.12
- A Google AI Studio API key. You may set one shared `GOOGLE_API_KEY`, or use
  separate `RAG_GOOGLE_API_KEY` and `GENAI_GOOGLE_API_KEY` values.
- `uv` for local setup, or Docker Compose.

The RAG key is used for embeddings, query rewriting, reranking, and grounded
answers. The Gen AI key is used only for the no-document chat path. Each key
falls back to `GOOGLE_API_KEY`.

## Run locally with uv

1. Copy `.env.example` to `.env` and add your API key(s).
2. Install/sync the Python 3.12 environment:

   ```powershell
   uv sync
   ```

3. Start the API in one terminal:

   ```powershell
   uv run uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
   ```

4. Start Streamlit in another terminal:

   ```powershell
   uv run streamlit run frontend/app.py --server.port 8501
   ```

5. Open <http://localhost:8501>. The API health check is at
   <http://localhost:8000/health>.

## Run with Docker Compose

1. Copy `.env.example` to `.env` and add your API key(s).
2. Build and start both services:

   ```powershell
   docker compose up --build
   ```

3. Open <http://localhost:8501>. The backend is available at
   <http://localhost:8000>.

Uploaded files and Chroma data persist in the local `uploaded_files/` and
`chroma_db/` folders. Docker Compose stores chat history in its named
`chat_history` volume; `docker compose down -v` removes that history.

## Tracing with LangSmith

1. Create a LangSmith account and copy an API key from the LangSmith settings.
2. Set `LANGSMITH_TRACING=true`, a valid `LANGSMITH_API_KEY`, and
   `LANGSMITH_PROJECT=hybrid-rag-chatbot` in `.env`. Tracing is enabled only
   when both tracing and a key are configured; otherwise it stays disabled.
   Never commit the API key.
3. Restart the backend so it loads the environment variables.
4. Send a chat message or upload a document. In LangSmith, open the
   `hybrid-rag-chatbot` project and find runs tagged `hybrid-rag`. Chat runs
   are named `hybrid_rag_chat` and include `session_id` and `mode` metadata
   (`rag` or `genai`); ingestion appears as `ingest_file` runs.

## API

- `POST /upload` — multipart form fields `session_id` and `files` (one or more).
- `POST /chat` — JSON `{ "session_id": "...", "message": "...", "history": [], "temperature": 0.2 }`.
  `temperature` is optional and must be between 0 and 1.
  Returns `{ "answer": "...", "sources": [], "mode": "rag" | "genai" }`.
- `POST /conversations` — create a saved conversation, optionally associating
  it with a `session_id` so its indexed documents remain available when reopened.
- `GET /conversations` — list or search saved conversations.
- `GET /conversations/{id}` — load a conversation and its messages.
- `PATCH /conversations/{id}` — rename a conversation or update its mode.
- `DELETE /conversations/{id}` — delete one conversation.
- `DELETE /conversations` — delete all chat history.
- `GET /session/{id}` — returns the session ID and indexed chunk count.
- `DELETE /session/{id}` — deletes that session's Chroma collection and uploads.
- `GET /health` — service health.

## Chat history

Chats are persisted in `chat_history.db` at the project root using SQLite. The
sidebar provides search, Today/Yesterday/Previous 7 days/Older grouping,
rename and delete controls, and automatic loading of the latest conversation
after restart. User and assistant messages, including RAG source citations,
are saved automatically.

Local runs store chat history in `chat_history.db` at the project root. Docker
Compose stores it in the named `chat_history` volume so a fresh checkout does
not need a pre-created database file. Existing Docker history stored in the
project-root database is not moved into the named volume automatically. Back
up the database or Docker volume as needed.

New conversations retain their document session ID, so reopening a chat
continues to use its indexed documents. Older conversations have no saved
session association and cannot recover one if it was already lost.

## Project structure

- `backend/main.py` - FastAPI routes and request handling
- `backend/agent.py` - Hybrid RAG and Gen AI agent
- `backend/history.py` - SQLite chat-history storage
- `frontend/app.py` - Streamlit Claude-style interface
- `chroma_db/` - persistent document embeddings
- `uploaded_files/` - persistent uploaded documents
- `chat_history.db` - persistent chat conversations and messages

Session IDs must be 1–64 letters, digits, underscores, or hyphens. Supported
uploads are text-based PDF, TXT, Markdown, and DOCX. Scanned PDFs without
extractable text are rejected with an actionable error. Documents are split
into 800-character chunks with 120-character overlap. Sessions use separate
Chroma collections.

## Manual test plan

1. Start the app and open a fresh session. Ask “What is photosynthesis?” with
   no files. Confirm the response is marked **Gen AI answer** and the sidebar
   says **Gen AI mode**.
2. Upload a text-based PDF containing a distinctive fact (for example,
   “The sample project code is ORCHID-731”) and select **Process documents**.
   Confirm the sidebar reports **RAG mode - N chunks**.
3. Ask “What is the sample project code?” Confirm the answer states
   `ORCHID-731`, is marked **Answered from your documents**, and the Sources
   expander lists the PDF. Ask an unrelated question and confirm the assistant
   says it was not found in the uploaded documents rather than guessing.
4. Start a second browser session and verify its sidebar initially reports
   **Gen AI mode**. Clear the first session and verify its document count and
   chat are cleared.
5. Optionally upload a scanned/image-only PDF and confirm upload is rejected
   with the “no extractable text” message.
