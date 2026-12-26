# PDF RAG Chatbot

Ask questions about PDFs through a small FastAPI web app. The app extracts PDF
text, splits it into overlapping chunks, creates local sentence-transformer
embeddings, stores the chunks and vectors in PostgreSQL with pgvector, then
retrieves relevant chunks for a question. A local Ollama model generates an
answer from the retrieved excerpts.

> **Scope:** This is a local demo/learning project, not a production-ready or
> public hosting service. It has no user authentication or document ownership:
> every question searches across all documents in the shared database.

## How it works

```text
PDF upload ──> PyPDF text extraction ──> chunking ──> local embeddings
                                                       │
                                                       ▼
Question ──> local embedding ──> pgvector nearest chunks ──> Ollama answer
```

1. `POST /upload` accepts a PDF and extracts text with PyPDF.
2. `RecursiveCharacterTextSplitter` makes 1,000-character chunks with 150
   characters of overlap.
3. `sentence-transformers/all-MiniLM-L6-v2` embeds each chunk locally into a
   normalized 384-dimensional vector.
4. SQLAlchemy stores document metadata, chunk text, and vectors in PostgreSQL.
5. `POST /ask` embeds the question with the same model and uses pgvector cosine
   distance to retrieve the five nearest chunks.
6. Ollama receives those excerpts and is instructed to answer from them, or say
   it does not know when they do not contain the answer. The response includes
   the answer and source chunks.

All inference is local; no hosted AI API key is required. The embedding model
is downloaded on first startup unless a local model directory is configured.

## Stack

- **FastAPI** and **Uvicorn** — HTTP API and the included browser UI
- **PyPDF** — PDF text extraction
- **LangChain text splitters** — chunking
- **Sentence Transformers** — local text embeddings
- **PostgreSQL 16 + pgvector** — persistent text/vector storage and similarity
  search
- **Ollama** — local answer-generation model
- **Docker Compose** — app, database, and Ollama services

## Quick start (Docker Compose)

### Prerequisites

- Docker Engine
- Docker Compose plugin
- Enough disk space for container images and local AI models

### 1. Configure the database

```sh
cp .env.example .env
```

Edit `.env` and replace `POSTGRES_PASSWORD` with a private, strong password.
Do not commit `.env`; it is ignored by Git.

### 2. Start the services

```sh
docker compose up --build
```

Compose starts PostgreSQL, Ollama, and FastAPI. On first use, the embedding
model may need to download, so app startup can take a while.

### 3. Download the chat model

The Ollama container starts the model server but does not automatically pull
the configured chat model. In another terminal, run:

```sh
docker compose exec ollama ollama pull qwen2.5:1.5b
```

If the app started before the model was available and exited, start it again:

```sh
docker compose up -d app
```

### 4. Open and check the app

- Web UI: <http://localhost:8000>
- API docs: <http://localhost:8000/docs>
- Database health: <http://localhost:8000/health>

The UI can ask questions. Upload PDFs using the `/upload` endpoint in the API
docs or with the command-line example below.

To stop the stack, press `Ctrl+C` or run `docker compose down`. This preserves
database and model volumes. **Do not run `docker compose down --volumes` unless
you intend to delete persisted PDF text/vectors and downloaded models.** The
Makefile's `remove` target runs the volume-deleting form of `down`.

## Upload and ask with curl

Upload a PDF (replace the path with your own text-based PDF):

```sh
curl -F 'file=@./document.pdf' http://localhost:8000/upload
```

Ask a question:

```sh
curl -H 'Content-Type: application/json' \
  -d '{"question":"What is this document about?"}' \
  http://localhost:8000/ask
```

The upload response includes a document ID, filename, page count, and chunk
count. The answer response includes `answer` plus `sources` with document ID,
chunk ID, chunk content, and cosine distance.

## API reference

### `GET /`

Serves the minimal browser-based question UI in `app/index.html`.

### `GET /health`

Checks PostgreSQL connectivity. Returns a healthy status when the database can
be reached. This endpoint does not test answer generation.

### `POST /upload`

- Content type: `multipart/form-data`
- Field: `file`
- Limit: 10 MiB
- Accepts PDF files with extractable text. Scanned/image-only PDFs are not OCR'd.

The original PDF is processed in memory and is not retained by the app. Its
extracted text and embeddings are stored in PostgreSQL.

### `POST /ask`

Request JSON:

```json
{"question": "What technologies are mentioned?"}
```

Questions must contain 1–2,000 characters. The response is shaped like:

```json
{
  "answer": "...",
  "sources": [
    {
      "document_id": 1,
      "chunk_id": 1,
      "content": "Retrieved PDF text...",
      "cosine_distance": 0.24
    }
  ]
}
```

Smaller cosine distance means a closer vector match. When no chunks are
indexed, the endpoint responds that no PDF content has been indexed and returns
an empty `sources` array.

## Configuration

The Compose file reads settings from `.env` or the shell environment:

| Variable | Purpose | Default |
| --- | --- | --- |
| `POSTGRES_DB` | PostgreSQL database | `pdf_chatbot` |
| `POSTGRES_USER` | PostgreSQL user | `pdf_chatbot` |
| `POSTGRES_PASSWORD` | PostgreSQL password | Required; set privately in `.env` |
| `POSTGRES_PORT` | Host port for PostgreSQL | `5432` |
| `APP_PORT` | Host port for FastAPI | `8000` |
| `OLLAMA_CHAT_MODEL` | Ollama model name; must be pulled into the Ollama service | `qwen2.5:1.5b` |
| `OLLAMA_TIMEOUT_SECONDS` | Timeout for answer generation requests | `180` |
| `LOCAL_EMBEDDING_MODEL` | Sentence Transformers model identifier | `sentence-transformers/all-MiniLM-L6-v2` |
| `LOCAL_EMBEDDING_MODEL_PATH` | Optional path to an already-present local embedding model | Empty (download model by ID) |

Compose sets `DATABASE_URL` and `OLLAMA_BASE_URL` for the app container. For a
standalone Python run, set `DATABASE_URL` to a SQLAlchemy async PostgreSQL URL
and configure `OLLAMA_BASE_URL` to the Ollama API base URL.

## Run the FastAPI app outside Docker

You need a PostgreSQL instance with pgvector and a reachable Ollama server.
Configure the required environment variables, then:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

The app creates the pgvector extension and tables on startup. It checks that
the configured Ollama model is available before serving requests.

## Persistence

Compose uses named volumes:

- `postgres_data` stores document metadata, extracted text chunks, and vectors.
- `ollama_data` stores downloaded Ollama models.
- `model_cache` stores the downloaded Sentence Transformers model/cache.

`docker compose down` keeps these volumes. `docker compose down --volumes`
deletes them. The app does not provide a document-delete endpoint.

## Security and known limitations

- **No authentication:** anyone who can reach the app can upload and query.
- **Shared corpus:** all users/documents share one database; retrieval is not
  scoped to an owner or session.
- **Local demo only:** do not expose it to an untrusted network or upload
  sensitive PDFs. Localhost port binding is a convenience, not app-level auth.
- **No OCR:** image-only/scanned PDFs may produce no usable text.
- **No upload deduplication or deletion UI:** repeated uploads create additional
  database records.
- **Prompt injection:** retrieved PDF text is treated as untrusted context, but
  prompting alone is not a complete defense against malicious documents.

Before turning this into a hosted service, add authentication, per-user access
controls and document-scoped retrieval, abuse protection/rate limits, safe
document lifecycle management, and an HTTPS deployment boundary.

## Repository hygiene

Do not commit `.env`, local PDFs, model files, virtual environments, or database
data. `.env.example` contains configuration names and safe placeholders only.
Review repository history before publication if it has ever contained private
documents or credentials; deleting a file in the current tree does not remove
it from Git history.
