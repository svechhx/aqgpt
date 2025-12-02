# sql_embed_store.py
"""
Create embedding columns if missing, compute embeddings for rows in your SQL-loaded tables,
and store them as pgvector vectors using sentence-transformers.
"""

import os
import psycopg2
from psycopg2.extras import Json
from sentence_transformers import SentenceTransformer
import numpy as np

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "airgpt")
DB_USER = os.getenv("DB_USER", "airgpt")
DB_PASS = os.getenv("DB_PASS", "airgpt")

# embedding model and vector dim
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
VECTOR_DIM = 384  # all-MiniLM-L6-v2 => 384

TABLES = [
    "hourly_weather",
    "hourly_city_air_quality",
    "hourly_station_air_quality",
    "daily_city_air_quality",
]

def connect():
    return psycopg2.connect(host=DB_HOST, port=DB_PORT, dbname=DB_NAME, user=DB_USER, password=DB_PASS)

def ensure_embedding_column(cur, table):
    # Add column if not exists (pgvector extension must be present)
    q = f"""
    DO $$
    BEGIN
        IF NOT EXISTS (
            SELECT 1 FROM information_schema.columns
            WHERE table_name = %s AND column_name = 'embedding'
        ) THEN
            ALTER TABLE {table} ADD COLUMN embedding vector({VECTOR_DIM});
        END IF;
    END$$;
    """
    cur.execute(q, (table,))

def fetch_rows(cur, table, limit=None):
    # Choose a small set of textual columns to build a text representation.
    # We try to pick commonly used columns; fallback to all columns concatenated.
    # Use a safe SELECT (use LIMIT optionally)
    # First get column names
    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_name = %s
        ORDER BY ordinal_position
    """, (table,))
    cols = [r[0] for r in cur.fetchall()]
    # prefer columns that usually exist in your SQL dumps
    prefer = ["city", "station", "date", "datetime", "timestamp", "time", "pm25", "pm10", "no2", "so2", "temperature", "condition"]
    selected = [c for c in prefer if c in cols]
    if not selected:
        # pick first 4 columns (excluding id)
        selected = [c for c in cols if c not in ("id",)][:4]
    sel_expr = " || ' | ' || ".join([f"COALESCE(CAST({c} AS text),'')" for c in selected])
    sql = f"SELECT id, {sel_expr} as doc FROM {table}"
    if limit:
        sql += f" LIMIT {int(limit)}"
    cur.execute(sql)
    return cur.fetchall()

def store_embedding(cur, table, row_id, emb):
    # PostgreSQL expects list/array; psycopg2 will handle python list -> SQL vector
    cur.execute(f"UPDATE {table} SET embedding = %s WHERE id = %s", (emb, row_id))

def main():
    print("Loading embedding model:", EMBED_MODEL)
    model = SentenceTransformer(EMBED_MODEL)
    conn = connect()
    cur = conn.cursor()
    for table in TABLES:
        try:
            print("Processing table:", table)
            # ensure column exists
            ensure_embedding_column(cur, table)
            conn.commit()
            rows = fetch_rows(cur, table)
            print(f"Found {len(rows)} rows in {table}")
            # chunk processing
            batch = []
            ids = []
            for i, (rid, doc) in enumerate(rows):
                text = doc or ""
                batch.append(text)
                ids.append(rid)
                # process in batches of 64
                if len(batch) >= 64:
                    embs = model.encode(batch, show_progress_bar=False)
                    for _id, e in zip(ids, embs):
                        vec = list(map(float, np.asarray(e)))
                        store_embedding(cur, table, _id, vec)
                    conn.commit()
                    batch, ids = [], []
            # final batch
            if batch:
                embs = model.encode(batch, show_progress_bar=False)
                for _id, e in zip(ids, embs):
                    vec = list(map(float, np.asarray(e)))
                    store_embedding(cur, table, _id, vec)
                conn.commit()
            print("Embeddings stored for table:", table)
        except Exception as e:
            print("Skipping table (error):", table, "->", e)
            conn.rollback()
    cur.close()
    conn.close()
    print("All done.")

if __name__ == "__main__":
    main()
