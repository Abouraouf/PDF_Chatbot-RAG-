# PDF RAG Chatbot

Upload PDFs and ask questions about them. Answers come from the text of your
documents, and each one shows the passages it was based on. Everything runs
locally: no API key, and no document leaves your machine.

![A question answered from an uploaded PDF, with its sources](docs/screenshot.png)

> This is a local learning project, not a hosted service. It has no user
> accounts, and every question searches all uploaded documents.

## How it works

```text
PDF ──> extract text ──> split into chunks ──> embed ──> PostgreSQL + pgvector
                                                              │
Question ──> embed ──> find the 5 closest chunks <────────────┘
                              │
                              └──> Ollama writes an answer from those chunks
```

| Part | Technology |
| --- | --- |
| Web UI | React, Vite |
| API | FastAPI |
| PDF text and chunking | pypdf, LangChain text splitters |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Storage and vector search | PostgreSQL 16, pgvector |
| Answers | Ollama (`qwen2.5:1.5b` by default) |

## Quick start

You need Docker with Docker Compose, and about 10 GB of free disk space. If you
have the older standalone Compose, type `docker-compose` instead of
`docker compose`.

1. Get the code and create your settings file:

   ```sh
   git clone https://github.com/Abouraouf/PDF_Chatbot-RAG-.git
   cd PDF_Chatbot-RAG-
   cp .env.example .env
   ```

   Open `.env` and set `POSTGRES_PASSWORD`. Use only letters and numbers, because
   the password becomes part of a URL.

2. Start the app. The first start downloads images and the embedding model, so
   it can take a while.

   ```sh
   docker compose up -d --build
   ```

3. Download the chat model (about 1 GB, first time only):

   ```sh
   docker compose exec ollama ollama pull qwen2.5:1.5b
   ```

4. Open <http://localhost:8000>, upload a PDF, and ask a question.

To stop the app, run `docker compose down`. Your documents and models are kept.
Adding `--volumes` permanently deletes them.

If something goes wrong, check `docker compose logs app`.

## Configuration

Set these in `.env`:

| Variable | Purpose | Default |
| --- | --- | --- |
| `POSTGRES_PASSWORD` | Database password | Required |
| `POSTGRES_DB`, `POSTGRES_USER` | Database name and user | `pdf_chatbot` |
| `POSTGRES_PORT` | Database port on your machine | `5432` |
| `APP_PORT` | App port on your machine | `8000` |
| `OLLAMA_CHAT_MODEL` | Chat model; pull it into Ollama first | `qwen2.5:1.5b` |
| `OLLAMA_TIMEOUT_SECONDS` | Longest wait for an answer | `180` |
| `LOCAL_EMBEDDING_MODEL` | Embedding model; must output 384 dimensions | `sentence-transformers/all-MiniLM-L6-v2` |
| `LOCAL_EMBEDDING_MODEL_PATH` | Embedding model folder to use instead of downloading. With Docker, it must be mounted into the `app` container | Empty |

The default embedding model is trained mainly on English. For other languages,
try `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Vectors from
different models cannot be compared, so start with an empty database after
changing it.

## API

Interactive documentation is at <http://localhost:8000/docs>.

| Endpoint | Purpose |
| --- | --- |
| `POST /upload` | Index a PDF of up to 10 MB, sent as the form field `file` |
| `POST /ask` | Answer a question of up to 2,000 characters |
| `GET /health` | Check the database connection |

```sh
curl -F 'file=@./document.pdf' http://localhost:8000/upload

curl -H 'Content-Type: application/json' \
  -d '{"question":"What is this document about?"}' \
  http://localhost:8000/ask
```

`/ask` returns the answer and its sources. A smaller distance is a closer match.

```json
{
  "answer": "...",
  "sources": [
    {
      "document_id": 1,
      "filename": "document.pdf",
      "chunk_id": 1,
      "content": "Text from the PDF...",
      "cosine_distance": 0.24
    }
  ]
}
```

## Development

```text
app/         FastAPI app and database models
frontend/    React UI
tests/       API tests
```

To run the app outside Docker, you need Python 3.11, Node.js 22.12 or newer,
PostgreSQL with pgvector, and Ollama. Set `DATABASE_URL` and `OLLAMA_BASE_URL`
in `.env`, then:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
# Linux: install the smaller CPU build of torch first
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
(cd frontend && npm ci && npm run build)
uvicorn app.main:app --reload
```

For live reload while editing the UI, also run `npm run dev` in `frontend/`.

### Tests

The tests use a real database and **drop its tables**, so give them a temporary
one. The embedding and chat models are faked.

```sh
docker run -d --rm --name pdf-rag-test -p 127.0.0.1:55432:5432 \
  -e POSTGRES_PASSWORD=test -e POSTGRES_DB=rag_test pgvector/pgvector:pg16
TEST_DATABASE_URL=postgresql+asyncpg://postgres:test@localhost:55432/rag_test \
  python -m pytest
docker stop pdf-rag-test
```

## Limitations

- **No login:** anyone who can reach the app can upload and ask. Do not expose it
  to an untrusted network.
- **No OCR:** scanned PDFs without a text layer are rejected.
- **No delete or duplicate check:** uploading a PDF twice stores it twice.
- **No chat memory:** each question is answered on its own.
- **Answers can be wrong:** the default model is small, and text inside a PDF can
  try to mislead it. Check the sources.
