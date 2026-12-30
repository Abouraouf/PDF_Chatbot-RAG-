"""API tests against a real pgvector database, with fake embeddings and Ollama.

Set TEST_DATABASE_URL to a throwaway database whose name ends in `_test`: its
tables are dropped before every test.
"""

import asyncio
import json
import os

import httpx
import pytest
from sqlalchemy.engine import make_url

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL", "")
if not TEST_DATABASE_URL or not make_url(TEST_DATABASE_URL).database.endswith("_test"):
    pytest.exit("Set TEST_DATABASE_URL to a database whose name ends in _test.", 1)
os.environ["DATABASE_URL"] = TEST_DATABASE_URL

from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402
from app.models import Base  # noqa: E402

RealAsyncClient = httpx.AsyncClient


def make_pdf(text: str) -> bytes:
    """Build a one-page PDF; an empty string gives a page without text."""
    escaped = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1") if text else b""
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica/Encoding/WinAnsiEncoding>>",
    ]
    pdf, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj%s endobj\n" % (number, body)
    xref = len(pdf)
    pdf += b"xref\n0 6\n0000000000 65535 f \n"
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return pdf + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % xref


class FakeEmbeddingModel:
    """One token per character. Texts about leave share a direction."""

    max_seq_length = 256

    class tokenizer:
        tokenize = staticmethod(list)

    def encode(self, texts, **_):
        import numpy as np

        vectors = np.zeros((len(texts), main.EMBEDDING_DIMENSIONS))
        for row, value in enumerate(texts):
            vectors[row, 0 if "leave" in value.lower() else 1] = 1
        return vectors


@pytest.fixture
def ollama(monkeypatch):
    """Fake Ollama. Tests change `state` to simulate problems."""
    state = {"status": 200, "error": None, "prompts": []}

    def handle(request):
        if state["error"]:
            raise state["error"]
        if request.url.path == "/api/chat":
            state["prompts"].append(json.loads(request.content)["messages"][0]["content"])
        return httpx.Response(state["status"], json={"message": {"content": "25 days."}})

    monkeypatch.setattr(
        main.httpx,
        "AsyncClient",
        lambda **options: RealAsyncClient(transport=httpx.MockTransport(handle), **options),
    )
    return state


@pytest.fixture
def client(monkeypatch, ollama):
    monkeypatch.setattr(main, "get_embedding_model", FakeEmbeddingModel)

    async def drop_tables():
        async with main.engine.begin() as connection:
            await connection.run_sync(Base.metadata.drop_all)
        await main.engine.dispose()

    asyncio.run(drop_tables())
    with TestClient(main.app) as test_client:
        yield test_client


def upload(client, content, name="handbook.pdf"):
    return client.post("/upload", files={"file": (name, content, "application/pdf")})


def ask(client, question="How much leave do I get?"):
    return client.post("/ask", json={"question": question})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "database": "connected"}


def test_upload_then_ask_returns_answer_with_closest_source_first(client, ollama):
    assert upload(client, make_pdf("Parking is free."), "parking.pdf").status_code == 200
    response = upload(client, make_pdf("Annual leave is 25 days."))
    assert response.status_code == 200
    assert response.json()["page_count"] == 1
    assert response.json()["chunk_count"] == 1

    body = ask(client).json()
    assert body["answer"] == "25 days."
    assert [s["filename"] for s in body["sources"]] == ["handbook.pdf", "parking.pdf"]
    assert body["sources"][0]["content"] == "Annual leave is 25 days."
    assert "Annual leave is 25 days." in ollama["prompts"][0]


def test_long_text_is_split_within_the_model_token_limit(client):
    chunks = main.split_text("word " * 500)
    assert len(chunks) > 1
    # The fake tokenizer counts characters; two tokens are added per chunk.
    assert max(map(len, chunks)) + 2 <= FakeEmbeddingModel.max_seq_length


def test_nul_characters_are_removed(client, monkeypatch):
    class Page:
        def extract_text(self):
            return "Annual\x00 leave \ud800is 25 days."

    class Reader:
        pages = [Page()]

    monkeypatch.setattr(main, "PdfReader", lambda _: Reader())
    assert upload(client, b"%PDF-fake").status_code == 200
    assert ask(client).json()["sources"][0]["content"] == "Annual leave is 25 days."


@pytest.mark.parametrize(
    ("content", "name", "status"),
    [
        (b"hello", "notes.txt", 400),
        (b"hello", "fake.pdf", 400),
        (b"", "empty.pdf", 400),
        (b"%PDF-broken", "broken.pdf", 400),
        (b"%PDF-" + b"x" * main.MAX_FILE_SIZE, "big.pdf", 413),
        (make_pdf(""), "scan.pdf", 422),
    ],
)
def test_bad_uploads_are_rejected(client, content, name, status):
    assert upload(client, content, name).status_code == status
    assert ask(client).json()["sources"] == []


def test_ask_without_documents_does_not_call_ollama(client, ollama):
    assert ask(client).json() == {
        "answer": "No PDF content has been indexed yet.",
        "sources": [],
    }
    assert ollama["prompts"] == []


@pytest.mark.parametrize("question", ["", "   \n", "x" * 2001])
def test_invalid_questions_are_rejected(client, question):
    assert ask(client, question).status_code == 422


@pytest.mark.parametrize(
    ("problem", "status", "message"),
    [
        ({"status": 404}, 503, "ollama pull"),
        ({"status": 500}, 502, "could not generate"),
        ({"error": httpx.ConnectError("down")}, 503, "Could not connect"),
        ({"error": httpx.ReadTimeout("slow")}, 504, "timed out"),
    ],
)
def test_ollama_problems_are_reported(client, ollama, problem, status, message):
    upload(client, make_pdf("Annual leave is 25 days."))
    ollama.update(problem)
    response = ask(client)
    assert response.status_code == status
    assert message in response.json()["detail"]


@pytest.mark.parametrize(
    "problem", [{"status": 404}, {"error": httpx.ConnectError("down")}]
)
def test_app_starts_when_ollama_is_not_ready(monkeypatch, ollama, problem):
    monkeypatch.setattr(main, "get_embedding_model", FakeEmbeddingModel)
    ollama.update(problem)
    with TestClient(main.app) as test_client:
        assert test_client.get("/health").status_code == 200
