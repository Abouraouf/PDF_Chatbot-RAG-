# PDF RAG Chatbot

A local PDF question-answering app built with FastAPI, PostgreSQL/pgvector,
Sentence Transformers, and Ollama. Upload a text-based PDF, then ask questions;
the app retrieves the five nearest text chunks and asks the configured local
chat model to answer from those excerpts.

## What Compose runs

- **app** — FastAPI on `http://localhost:8000`
- **db** — PostgreSQL 16 with pgvector
- **ollama** — local Ollama model server

The PDF text and vectors are stored in PostgreSQL. The original PDF is not
retained by the app. The embedding model defaults to
`sentence-transformers/all-MiniLM-L6-v2` and downloads on first startup. The
Ollama chat model defaults to `qwen2.5:1.5b`.

## Run with Docker Compose

Requirements: Docker Engine and the Docker Compose plugin.

1. Create a local environment file and set a private database password:

   ```sh
   cp .env.example .env
   ```

   Change `POSTGRES_PASSWORD` from the placeholder. `.env` is ignored by Git;
   do not commit it.

2. Start the services:

   ```sh
   docker compose up --build
   ```

   The Compose file starts Ollama, but it does not automatically download the
   chat model. In another terminal, pull it into the running Ollama service:

   ```sh
   docker compose exec ollama ollama pull qwen2.5:1.5b
   ```

   If the app exits before the model is ready, run the pull command first, then
   start/restart the app with `docker compose up -d app`.

3. Open <http://localhost:8000>. Check database connectivity at
   <http://localhost:8000/health>.

Stop services with `Ctrl+C` or `docker compose down`. This preserves named
volumes. **Do not use `docker compose down --volumes`** unless you intend to
delete stored PDF text/vectors, downloaded Ollama models, and cached embedding
model data. The Makefile's `remove` target runs this volume-deleting command.

## Configuration

Compose reads these settings from `.env` (or the shell environment):

| Variable | Meaning | Default |
| --- | --- | --- |
| `POSTGRES_DB` | PostgreSQL database name | `pdf_chatbot` |
| `POSTGRES_USER` | PostgreSQL user | `pdf_chatbot` |
| `POSTGRES_PASSWORD` | PostgreSQL password | Required; set in `.env` |
| `POSTGRES_PORT` | Host port for PostgreSQL | `5432` |
| `APP_PORT` | Host port for FastAPI | `8000` |
| `OLLAMA_CHAT_MODEL` | Ollama model to use (must be pulled) | `qwen2.5:1.5b` |
| `OLLAMA_TIMEOUT_SECONDS` | Chat request timeout | `180` |
| `LOCAL_EMBEDDING_MODEL` | Sentence Transformers model ID | `sentence-transformers/all-MiniLM-L6-v2` |
| `LOCAL_EMBEDDING_MODEL_PATH` | Optional local embedding-model directory; prevents downloading when set | Empty |

Compose sets `DATABASE_URL` and `OLLAMA_BASE_URL` for the app automatically.
For non-Compose runs, set `DATABASE_URL` to a SQLAlchemy async PostgreSQL URL
and set `OLLAMA_BASE_URL` to the Ollama server URL yourself.

## API

- `POST /upload` — multipart upload field `file`; accepts PDFs up to 10 MiB.
  Extracted text is split into 1,000-character chunks with 150-character
  overlap; each chunk is embedded locally and saved in PostgreSQL.
- `POST /ask` — JSON body `{"question": "..."}`. Returns an `answer` and up to
  five `sources` containing retrieved chunk text and cosine distance.
- `GET /health` — checks the database connection.

The included UI at `/` submits questions to `/ask`; upload PDFs through the API
(for example with the FastAPI docs at <http://localhost:8000/docs>).

## Local Python development

To run the app outside Docker, first provide a PostgreSQL/pgvector database and
an Ollama server, configure `DATABASE_URL` and the Ollama variables, then:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Security and limitations

This is a local-development/demo project, not a production service. It has no
authentication or per-user document isolation: all uploaded documents share a
database and all questions search across every stored document. Do not expose
it to an untrusted network or upload sensitive documents. A hosted deployment
would need authentication, ownership-aware retrieval, rate limits, HTTPS, and
appropriate operational protections.

The Docker ports bind to host loopback by default. This limits direct network
access from other machines but does not add application authentication.
