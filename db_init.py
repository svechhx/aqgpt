import psycopg2
import os

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "airgpt")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")

conn = psycopg2.connect(
    host=DB_HOST,
    port=DB_PORT,
    dbname=DB_NAME,
    user=DB_USER,
    password=DB_PASSWORD
)
cur = conn.cursor()

# -----------------------------
# 1. Enable pgvector
# -----------------------------
cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
print("pgvector extension ensured.")

# -----------------------------
# 2. Weather Table
# -----------------------------
cur.execute("""
CREATE TABLE IF NOT EXISTS weather (
    id SERIAL PRIMARY KEY,
    station_id TEXT,
    city TEXT,
    datetime TIMESTAMP,
    temperature REAL,
    humidity REAL,
    wind_speed REAL,
    rainfall REAL,
    raw JSONB
);
""")
print("Created table: weather")

# -----------------------------
# 3. Air Quality Table
# -----------------------------
cur.execute("""
CREATE TABLE IF NOT EXISTS air_quality (
    id SERIAL PRIMARY KEY,
    station_id TEXT,
    city TEXT,
    datetime TIMESTAMP,
    pm25 REAL,
    pm10 REAL,
    no2 REAL,
    so2 REAL,
    o3 REAL,
    co REAL,
    aqi REAL,
    raw JSONB
);
""")
print("Created table: air_quality")

# -----------------------------
# 4. Knowledge Base Embeddings Table (RAG)
# -----------------------------
cur.execute("""
CREATE TABLE IF NOT EXISTS knowledge_base (
    id SERIAL PRIMARY KEY,
    chunk TEXT,
    embedding vector(384),   -- dimension matches MiniLM-L6 (384)
    source TEXT
);
""")
print("Created table: knowledge_base")

conn.commit()
cur.close()
conn.close()

# --- Add the following block to db_init.py (use the same connection 'cur' and 'conn' used already) ---

# Ensure pgvector extension exists
cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

# Choose embedding dimension matching your embedding model (all-MiniLM-L6-v2 -> 384)
EMBED_DIM = 384

# Create knowledge base table
cur.execute(f"""
CREATE TABLE IF NOT EXISTS kb (
    id SERIAL PRIMARY KEY,
    source TEXT NOT NULL,
    chunk TEXT NOT NULL,
    embedding vector({EMBED_DIM}),
    created_at TIMESTAMPTZ DEFAULT NOW()
);
""")

# Create an index for vector search.
# Note: the ivfflat index needs the vector extension and to specify "lists" tuned for your data size.
# If pgvector version doesn't support ivfflat on your image, fallback to plain index or use sequential scan.
try:
    cur.execute(f"""
    CREATE INDEX IF NOT EXISTS idx_kb_embedding ON kb USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
    """)
except Exception as e:
    # ivfflat might not be available; fall back to no index (still usable)
    print("Could not create ivfflat index (maybe unsupported). Continuing without it:", e)

conn.commit()
# --- end block ----


print("DB init complete.")
