#!/usr/bin/env python3
"""
kb_ingest.py

Ingest all PDFs in ./knowledge_base into the Postgres+pgvector table kb_chunks.

- Expects pgvector extension to be installed (already done via db_init.py).
- Uses sentence-transformers/all-MiniLM-L6-v2 (384-dim embeddings).
- Safe to re-run: it deletes existing rows for a given doc_id before re-inserting.
"""

import os
import sys
from pathlib import Path
from typing import List

import psycopg2
from psycopg2.extras import execute_values

from sentence_transformers import SentenceTransformer

try:
    from pypdf import PdfReader
except ImportError as e:
    print(
        "pypdf is not installed. Install it inside your venv:\n"
        "  pip install pypdf",
        file=sys.stderr,
    )
    raise


# ---------- Config ----------

ROOT_DIR = Path(__file__).resolve().parent
KB_DIR = ROOT_DIR / "knowledge_base"

# same embedding model as used in sql_embed_store.py
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384  # MiniLM-L6-v2 output dimension


# ---------- Helpers ----------

def get_pg_conn():
    """Connect to Postgres using env vars (with sensible defaults)."""
    host = os.getenv("PGHOST", "localhost")
    port = int(os.getenv("PGPORT", "5432"))
    db = os.getenv("PGDATABASE", os.getenv("POSTGRES_DB", "airgpt"))
    user = os.getenv("PGUSER", os.getenv("POSTGRES_USER", "airgpt"))
    password = os.getenv("PGPASSWORD", os.getenv("POSTGRES_PASSWORD", "airgpt"))

    conn = psycopg2.connect(
        host=host,
        port=port,
        dbname=db,
        user=user,
        password=password,
    )
    conn.autocommit = False
    return conn


def ensure_kb_table(conn):
    """Create kb_chunks table if it doesn't exist."""
    ddl = f"""
    CREATE TABLE IF NOT EXISTS kb_chunks (
        id SERIAL PRIMARY KEY,
        doc_id TEXT NOT NULL,
        chunk_index INTEGER NOT NULL,
        content TEXT NOT NULL,
        embedding VECTOR({EMBED_DIM})
    );
    """
    with conn.cursor() as cur:
        cur.execute(ddl)
    conn.commit()
    print("kb_chunks table ensured.")


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract all text from a PDF using pypdf."""
    reader = PdfReader(str(pdf_path))
    parts: List[str] = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            parts.append(text)
    full_text = "\n\n".join(parts)
    return full_text


def chunk_text(text: str, max_chars: int = 1000, overlap: int = 200) -> List[str]:
    """
    Simple character-based chunking with overlap.
    You can later replace this with a token-based chunker if needed.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = end - overlap  # move back a bit for overlap
        if start < 0:
            start = 0
    return chunks


# ---------- Main ingest logic ----------

def ingest_pdf(pdf_path: Path, model: SentenceTransformer, conn):
    """Embed and store one PDF into kb_chunks."""
    doc_id = pdf_path.name  # use filename as doc_id
    print(f"\n=== Ingesting: {doc_id} ===")

    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        print(f"  [SKIP] No extractable text in {doc_id}")
        return

    chunks = chunk_text(text, max_chars=1000, overlap=200)
    print(f"  Extracted {len(chunks)} chunks from {doc_id}")

    if not chunks:
        print(f"  [SKIP] No chunks generated for {doc_id}")
        return

    # Compute embeddings
    print("  Computing embeddings...")
    embeddings = model.encode(chunks, batch_size=32, show_progress_bar=True)
    if embeddings.shape[1] != EMBED_DIM:
        raise RuntimeError(
            f"Embedding dimension mismatch: expected {EMBED_DIM}, got {embeddings.shape[1]}"
        )

    # Delete existing rows for this doc_id (so re-running overwrites)
    with conn.cursor() as cur:
        cur.execute("DELETE FROM kb_chunks WHERE doc_id = %s;", (doc_id,))
        print(f"  Deleted {cur.rowcount} existing rows for {doc_id} (if any).")

    # Insert new rows
    rows = [
        (doc_id, idx, chunk, emb.tolist())
        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings))
    ]

    insert_sql = """
        INSERT INTO kb_chunks (doc_id, chunk_index, content, embedding)
        VALUES %s;
    """
    with conn.cursor() as cur:
        execute_values(
            cur,
            insert_sql,
            rows,
            template="(%s, %s, %s, %s::vector)",
        )
    conn.commit()
    print(f"  Inserted {len(rows)} rows for {doc_id}")


def main():
    print("Working directory:", os.getcwd())
    print("KB directory:", KB_DIR)

    if not KB_DIR.exists():
        print("knowledge_base directory does not exist. Expected at:", KB_DIR, file=sys.stderr)
        sys.exit(1)

    pdf_files = sorted([p for p in KB_DIR.iterdir() if p.suffix.lower() == ".pdf"])

    print(f"Found {len(pdf_files)} PDF(s) in knowledge_base.")
    if not pdf_files:
        print("No PDFs found — put your Delhi / policy PDFs into knowledge_base/ and re-run.")
        return

    print("Loading embedding model:", EMBED_MODEL_NAME)
    model = SentenceTransformer(EMBED_MODEL_NAME)

    conn = get_pg_conn()
    try:
        ensure_kb_table(conn)

        for pdf_path in pdf_files:
            ingest_pdf(pdf_path, model, conn)

        print("\nKnowledge base ingest complete ✅")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
