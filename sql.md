# SQLAlchemy Concepts Used in This Project

This guide explains the SQLAlchemy features used by the PDF RAG API. It focuses
on mapping Python classes to database structures and on how the application
creates and writes database records. It assumes you already understand engines,
sessions, and session factories.

Each topic covers **what it is**, **how it works**, and **why it is used here**.

## 1. Declarative mapping and `DeclarativeBase`

### What is it?

Declarative mapping is SQLAlchemy's way to describe database tables using Python
classes. A mapped class represents a table, and its mapped attributes represent
columns or relationships.

`DeclarativeBase` is the common base from which this project's mapped classes
inherit:

```python
class Base(DeclarativeBase):
    pass
```

`Document` and `Chunk` inherit from `Base`, so SQLAlchemy recognizes them as
models and records their table definitions in `Base.metadata`.

### How does it work?

When Python imports each model class, SQLAlchemy's declarative system reads its
table name, mapped attributes, column types, and relationships. It constructs a
`Table` description and registers it in the metadata collection belonging to
`Base`.

The metadata is a Python representation of the schema. It lets SQLAlchemy
generate SQL for operations such as creating tables, but it is not itself the
database and does not automatically keep an existing database schema updated.

### Why use it here?

It keeps the schema definition close to the Python objects used by the upload
route. The route can create `Document` and `Chunk` objects instead of manually
writing every insert statement.

## 2. `__tablename__`

### What is it?

`__tablename__` sets the exact database table name for a mapped class:

```python
class Document(Base):
    __tablename__ = "documents"
```

### How does it work?

SQLAlchemy uses the value to name the table it registers in metadata and refers
to when generating SQL. In this project, `Document` maps to `documents`, and
`Chunk` maps to `chunks`.

### Why use it here?

Explicit names make the database schema predictable and make references such as
`ForeignKey("documents.id")` clear. Python class names and SQL table names do
not have to follow the same naming convention.

## 3. `Mapped`, `mapped_column`, and Python type annotations

### What are they?

`Mapped[T]` marks a class attribute as part of SQLAlchemy's ORM mapping and
indicates the expected Python-side type. `mapped_column()` configures the
corresponding database column.

For example:

```python
filename: Mapped[str] = mapped_column(String(255), nullable=False)
```

### How do they work?

SQLAlchemy uses both the type annotation and the `mapped_column()` arguments to
understand the mapping. `String(255)` describes the SQL column type and length;
`nullable=False` means the database must have a value for this column.

Some column settings can be inferred from annotations, but this project states
important details explicitly. For instance:

```python
embedding: Mapped[list[float] | None] = mapped_column(
    Vector(3072), nullable=True
)
```

The Python annotation says the value is either a list of floats or `None`. The
database type is pgvector's `vector` with 3072 dimensions, and `nullable=True`
allows the database value to be `NULL` while embeddings have not yet been
generated.

### Why use them here?

The annotations help editors, type checkers, and readers understand the expected
Python values. The column configuration documents and enforces database rules.
Keeping these aligned reduces errors between application objects and stored
data.

## 4. SQL column types and constraints

### What are they?

SQLAlchemy column types describe how values are represented in the database.
This project uses `Integer`, `String`, `Text`, `DateTime`, and pgvector's
`Vector`. Column options such as `primary_key`, `nullable`, `index`, and
`server_default` describe additional database behavior or constraints.

### How do they work?

- `Integer` stores integer values, used for IDs.
- `String(255)` stores bounded-length text, used for the uploaded filename.
- `Text` stores longer text, used for each extracted passage.
- `DateTime(timezone=True)` represents a timestamp with timezone support.
- `Vector(3072)` is provided by the pgvector SQLAlchemy integration and stores
  3072 numeric values in PostgreSQL. The project currently targets Gemini's
  `gemini-embedding-001` default output size.
- `primary_key=True` marks a column as the row's primary key.
- `nullable=False` adds a not-null requirement.
- `nullable=True` permits SQL `NULL`.
- `index=True` asks SQLAlchemy to include an index for that column when creating
  the table. An index can speed lookups, at the cost of additional storage and
  write work.

### Why use them here?

The types and constraints make the database reflect the data the application
expects. For example, `document_id` must always identify a document, while an
embedding can be absent until a later processing step.

The vector dimension must match the output dimension of the embedding model.
Changing embedding models or configuring a different output size may require a
schema change and re-embedding stored text.

## 5. Primary keys and generated identifiers

### What are they?

A primary key uniquely identifies a row. Here, `id` is the primary key for both
documents and chunks:

```python
id: Mapped[int] = mapped_column(Integer, primary_key=True)
```

### How do they work?

Because no explicit value is supplied when the route constructs a new model,
SQLAlchemy and PostgreSQL use the database's generated integer-key behavior.
After the row is inserted, the generated key becomes available on the Python
object.

The upload route calls `await session.flush()` before reading `document.id`.
That sends pending SQL to the database and retrieves generated values without
committing the transaction.

### Why use them here?

The document ID lets every chunk point to its source PDF. It is also returned by
the upload endpoint so a later endpoint can identify or manage that document.

## 6. Foreign keys and referential integrity

### What is a foreign key?

A foreign key is a database constraint that requires a value in one table to
refer to a valid row in another table. In this project:

```python
document_id: Mapped[int] = mapped_column(
    ForeignKey("documents.id", ondelete="CASCADE"),
    nullable=False,
    index=True,
)
```

The `chunks.document_id` column references `documents.id`.

### How does it work?

PostgreSQL checks the foreign-key constraint when rows are inserted or changed.
A chunk cannot refer to a nonexistent document. `ondelete="CASCADE"` configures
the database to delete a document's chunks when that document row is deleted.

The `index=True` option creates an index on `document_id`, which is useful when
querying all chunks for one document or joining chunks to their document.

### Why use it here?

The relationship between a PDF and its passages is essential to RAG. The
constraint prevents orphaned chunks and lets the application reliably find the
source document for retrieved text.

## 7. ORM relationships and `back_populates`

### What is a relationship?

`relationship()` describes how mapped Python objects are connected. It is an
ORM-level association; unlike a foreign key, it is not itself a database column.

The project defines both sides:

```python
# On Document
chunks: Mapped[list["Chunk"]] = relationship(
    back_populates="document",
    cascade="all, delete-orphan",
)

# On Chunk
document: Mapped["Document"] = relationship(back_populates="chunks")
```

### How does it work?

The foreign key stores the actual link in the database. SQLAlchemy uses the
foreign key and the relationship configuration to load or synchronize the
associated Python objects. `back_populates` tells SQLAlchemy that `Document.chunks`
and `Chunk.document` are the two directions of the same association.

`Document.chunks` is a collection because one document can have many chunks.
`Chunk.document` refers to one document.

The ORM cascade option `all, delete-orphan` means that when a document is deleted
through the ORM, its associated chunks are also marked for deletion; removing a
chunk from the document's collection also makes it an orphan eligible for
deletion. This ORM behavior complements, but is distinct from, the database
foreign-key `ON DELETE CASCADE` behavior.

### Why use it here?

Relationships make common operations and navigation natural, such as accessing
`document.chunks` or `chunk.document`. They also express that chunks belong to a
document and should not be left behind when that document is removed.

## 8. Defaults: `server_default` and `func.now()`

### What are they?

The upload timestamp is defined as:

```python
uploaded_at: Mapped[datetime] = mapped_column(
    DateTime(timezone=True),
    server_default=func.now(),
    nullable=False,
)
```

`func.now()` represents a SQL function call, not a Python call to `datetime.now()`.
`server_default` tells SQLAlchemy to put the default expression in the database
schema.

### How does it work?

When an insert omits `uploaded_at`, PostgreSQL evaluates `now()` and supplies the
timestamp. The database is responsible for the value, rather than the application
server's Python code.

### Why use it here?

The database-generated default applies consistently to inserts from this app
and from other clients. It also avoids requiring every code path that creates a
document to set the timestamp itself.

## 9. `Base.metadata` and `create_all()`

### What are they?

`Base.metadata` is the collection of table definitions gathered from all model
classes inheriting from `Base`. `Base.metadata.create_all()` asks SQLAlchemy to
create tables described by that metadata if they do not already exist.

### How does it work in this project?

At application startup, the code runs:

```python
async with engine.begin() as connection:
    await connection.run_sync(Base.metadata.create_all)
```

`create_all()` is a synchronous schema operation. `run_sync()` adapts that
operation for use through SQLAlchemy's async connection.

### Why use it here, and what are its limits?

It is convenient during early development because a fresh database can acquire
the tables defined by the models automatically. However, `create_all()` is not
a migration system. It creates missing tables but does not reliably alter
existing tables when a model changes. For example, adding `document_id` to the
`Chunk` model does not automatically add that column to an existing `chunks`
table. Use a migration tool such as Alembic for evolving schemas in a database
that contains data.

## 10. Async database operations and `run_sync()`

### What are they?

The app uses SQLAlchemy's async API for database I/O. Calls that may wait on the
database are awaited. Some SQLAlchemy metadata operations remain synchronous;
`run_sync()` provides a bridge for running one of those operations using the
async connection.

### How does it work?

The app uses `await connection.execute(...)` for SQL execution and
`await session.flush()` for pending ORM writes. For metadata creation, it passes
the synchronous `Base.metadata.create_all` function to
`await connection.run_sync(...)`.

### Why use it here?

The API can use asynchronous database I/O without blocking the event loop while
waiting for PostgreSQL. `run_sync()` is used only where SQLAlchemy's schema API
expects a synchronous connection interface.

## 11. Transactions, `session.begin()`, and rollback

### What is a transaction?

A transaction groups database operations into one logical unit. In this upload
flow, creating a document and inserting all of its chunks are one unit: either
all of them persist, or none do.

### How does it work?

The route uses a transaction context:

```python
async with session.begin():
    session.add(document)
    await session.flush()
    session.add_all(chunks)
```

If the block exits normally, SQLAlchemy commits the transaction. If an exception
escapes the block, SQLAlchemy rolls it back. This is why the route does not need
an explicit `session.commit()` inside this block.

### Why use it here?

Without a transaction, a failure after inserting the document or some chunks
could leave incomplete data. The transaction preserves consistency between the
document record and its chunks.

## 12. `add()`, `add_all()`, and `flush()`

### What are they?

- `session.add(object)` marks one ORM object for insertion or tracking.
- `session.add_all(objects)` does the same for multiple objects.
- `session.flush()` sends pending changes to the database inside the current
  transaction without committing that transaction.

### How do they work in the upload flow?

The route adds a `Document`, flushes so its generated `id` is available, then
constructs and adds `Chunk` objects using that ID. The chunks are committed only
when the surrounding transaction completes successfully.

### Why flush before adding chunks?

The code assigns the document ID explicitly to each `Chunk`. Flushing ensures
the database has generated that ID. An alternative ORM approach can append
`Chunk` objects to `document.chunks` and let the relationship coordinate the
foreign key, but the current route uses the explicit ID to illustrate the
document-to-chunk link.

## 13. SQL expressions: `text()` and `func`

### What are they?

`text()` marks a literal SQL statement for SQLAlchemy execution. The project uses
it for PostgreSQL commands such as:

```python
text("CREATE EXTENSION IF NOT EXISTS vector")
text("SELECT 1")
```

`func` builds SQL function expressions, such as `func.now()` for the timestamp
default.

### How do they work?

SQLAlchemy sends a `text()` statement to the database through a connection.
`func` expressions are incorporated into generated SQL rather than evaluated as
ordinary Python functions.

### Why use them here?

`text()` is useful for a small amount of database-specific SQL that is not
represented by an ORM model operation. `func.now()` lets the schema use the
database's clock for the upload timestamp.

Avoid building `text()` statements by concatenating untrusted user input; use
bound parameters for values to avoid SQL injection.

## 14. Connection execution options and PostgreSQL autocommit

### What is it?

An execution option changes how SQLAlchemy executes statements on a connection.
The app sets:

```python
await connection.execution_options(isolation_level="AUTOCOMMIT")
```

before running `CREATE EXTENSION IF NOT EXISTS vector`.

### How does it work?

The isolation-level option configures the DBAPI connection's transaction mode.
In `AUTOCOMMIT` mode, the statement is executed without SQLAlchemy managing it
inside a normal transaction block. PostgreSQL requires certain administrative
statements, depending on the operation and server configuration, to run outside
a transaction block. The code uses this mode for creating the pgvector
extension.

The `async with engine.connect()` context still controls connection checkout
and cleanup. Autocommit does not mean every later session operation in the app
commits automatically; it is specific to this configured connection. The upload
route's writes use a separate transaction context.

### Why use it here?

The vector extension must be available before PostgreSQL can create or use the
`Vector(3072)` column. Configuring autocommit for extension creation avoids
running that command inside an ordinary transaction where PostgreSQL may reject
it.

## 15. `expire_on_commit=False`

### What is it?

`expire_on_commit` is a session configuration that controls whether ORM object
attributes are expired after a transaction commits. This project configures its
session factory with `expire_on_commit=False`.

### How does it work?

Normally, after a commit, SQLAlchemy may mark loaded attributes as expired so
their values are reloaded from the database when accessed again. With
`expire_on_commit=False`, already-loaded values remain available on the Python
objects after commit.

### Why use it here?

The upload route can retain values such as `document.id` and use them in the
response after the transaction completes, without triggering an implicit reload.
Implicit reloads are especially undesirable in async code because attribute
access is not written with an `await`.

## Important project note: model changes and the database schema

The models describe the desired schema, but the database may have been created
before the current model definitions. `create_all()` does not migrate an older
`chunks` table to add the required `document_id` column or change its nullability.
Before testing the new upload flow against an existing database, use a proper
schema migration or intentionally recreate local development data. Recreating
the database volume permanently deletes its contents.
