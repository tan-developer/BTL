"""PostgreSQL connection và CRUD operations."""
import os
from contextlib import contextmanager
import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv

load_dotenv()


def get_conn():
    kwargs = dict(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME", "btl_audio"),
    )
    user = os.getenv("DB_USER")
    password = os.getenv("DB_PASSWORD")
    if user:
        kwargs["user"] = user
    if password:
        kwargs["password"] = password
    conn = psycopg2.connect(**kwargs)
    register_vector(conn)
    return conn


@contextmanager
def connection():
    conn = get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def truncate_data():
    """Xoá toàn bộ audio_files, features, feature_stats để re-index."""
    with connection() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE features, audio_files, feature_stats RESTART IDENTITY CASCADE;")


def get_instrument_id(name: str) -> int:
    with connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT id FROM instruments WHERE name = %s", (name,))
        row = cur.fetchone()
        if not row:
            raise ValueError(f"Instrument '{name}' không tồn tại trong DB")
        return row[0]


def insert_audio_file(meta: dict) -> int:
    """meta keys: instrument_id, filename, filepath, pitch, duration_label,
       dynamics, technique, duration_sec, sample_rate."""
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO audio_files
                (instrument_id, filename, filepath, pitch, duration_label,
                 dynamics, technique, duration_sec, sample_rate)
            VALUES (%(instrument_id)s, %(filename)s, %(filepath)s, %(pitch)s,
                    %(duration_label)s, %(dynamics)s, %(technique)s,
                    %(duration_sec)s, %(sample_rate)s)
            RETURNING id
            """,
            meta,
        )
        return cur.fetchone()[0]


def insert_features(audio_file_id: int, features_dict: dict, feature_order: list, embedding: np.ndarray):
    """Insert 60 features + embedding vector(60) cho 1 audio file."""
    cols = ["audio_file_id"] + list(feature_order) + ["embedding"]
    placeholders = ", ".join(["%s"] * len(cols))
    values = [audio_file_id] + [features_dict[k] for k in feature_order] + [embedding]
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            f"INSERT INTO features ({', '.join(cols)}) VALUES ({placeholders})",
            values,
        )


def save_stats(stats: list):
    """stats = list of dicts with keys: feature_name, feature_index,
       mean_value, std_value, group_name, group_weight."""
    with connection() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE feature_stats;")
        execute_values(
            cur,
            """
            INSERT INTO feature_stats
                (feature_name, feature_index, mean_value, std_value, group_name, group_weight)
            VALUES %s
            """,
            [
                (s["feature_name"], s["feature_index"], s["mean_value"],
                 s["std_value"], s["group_name"], s["group_weight"])
                for s in stats
            ],
        )


def load_stats() -> dict:
    """Load μ, σ, weight cho 60 features. Returns dict with arrays:
        {names, means, stds, weights, index_map, groups}."""
    with connection() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("""
            SELECT feature_name, feature_index, mean_value, std_value, group_name, group_weight
            FROM feature_stats
            ORDER BY feature_index
        """)
        rows = cur.fetchall()
    if len(rows) != 60:
        raise RuntimeError(f"Cần 60 feature_stats rows, hiện có {len(rows)}. Hãy chạy indexer.")
    names = [r["feature_name"] for r in rows]
    means = np.array([r["mean_value"] for r in rows])
    stds = np.array([r["std_value"] for r in rows])
    weights = np.array([r["group_weight"] for r in rows])
    index_map = {name: i for i, name in enumerate(names)}
    groups = {r["feature_name"]: r["group_name"] for r in rows}
    return {
        "names": names,
        "means": means,
        "stds": stds,
        "weights": weights,
        "index_map": index_map,
        "groups": groups,
    }


def query_topk(embedding: np.ndarray, top_k: int = 5) -> list:
    """Cosine similarity query qua pgvector. Trả về list dict đã xếp hạng."""
    emb_list = embedding.tolist() if isinstance(embedding, np.ndarray) else list(embedding)
    with connection() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            """
            SELECT a.id, a.filename, a.filepath, i.name AS instrument,
                   a.pitch, a.dynamics, a.technique, a.duration_sec,
                   1 - (f.embedding <=> %s::vector) AS similarity
            FROM features f
            JOIN audio_files a ON f.audio_file_id = a.id
            JOIN instruments i ON a.instrument_id = i.id
            ORDER BY f.embedding <=> %s::vector
            LIMIT %s
            """,
            (emb_list, emb_list, top_k),
        )
        return list(cur.fetchall())
