import os
from contextlib import asynccontextmanager
from io import BytesIO

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.models import Base

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
MAX_FILE_SIZE = 10 * 1024 * 1024

engine: AsyncEngine | None = (
    create_async_engine(DATABASE_URL) if DATABASE_URL else None
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if engine is None:
        raise RuntimeError("DATABASE_URL is not set. Copy .env.example to .env.")

    # CREATE EXTENSION needs autocommit in PostgreSQL.
    async with engine.connect() as connection:
        await connection.execution_options(isolation_level="AUTOCOMMIT")
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    yield
    await engine.dispose()


app = FastAPI(title="PDF Chatbot API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Check that the API is running and can connect to PostgreSQL."""
    try:
        if engine is None:
            raise RuntimeError("DATABASE_URL is not set")
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}
    except (SQLAlchemyError, RuntimeError) as error:
        raise HTTPException(
            status_code=503,
            detail=f"Database connection failed: {error}",
        ) from error


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Read PDF text page by page and return a short preview."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    pdf_bytes = await file.read(MAX_FILE_SIZE + 1)
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(pdf_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="PDF must be 10 MB or smaller.")

    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        page_text = [page.extract_text() or "" for page in reader.pages]
    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail="Could not read this PDF. Make sure it is a valid PDF file.",
        ) from error

    text = "\n".join(page_text).strip()
    if not text:
        raise HTTPException(
            status_code=422,
            detail="This PDF has no extractable text. It may be a scanned document.",
        )

    return {
        "page_count": len(reader.pages),
        "preview": text[:500],
    }
