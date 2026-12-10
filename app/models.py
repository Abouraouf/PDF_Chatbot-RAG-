# Learning note: Document represents an uploaded PDF; each Chunk belongs to one
# Document. Read the model fields and relationships before building upload/storage
# logic so you understand how persisted PDF text is organized.

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for the project's SQLAlchemy models."""


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # gemini-embedding-001 returns 3072 dimensions by default; keep this pgvector
    # column aligned with the embedding output used for both documents and queries.
    embedding: Mapped[list[float] | None] = mapped_column(Vector(3072), nullable=True)

    document: Mapped["Document"] = relationship(back_populates="chunks")
