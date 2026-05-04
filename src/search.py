"""Pipeline online: file query → preprocess → extract → z-score+weight → top-K từ DB."""
import numpy as np
from src import audio_io, features, db


def _build_query_embedding(audio: np.ndarray, stats: dict):
    """Trả về (embedding, raw_features, z_vector) — z_vector trước khi weight để debug."""
    raw = features.extract(audio)
    vec = np.array([raw[name] for name in features.FEATURE_ORDER], dtype=np.float32)
    z = (vec - stats["means"]) / stats["stds"]
    weights = np.array(
        [features.GROUP_WEIGHTS[stats["groups"][name]] for name in features.FEATURE_ORDER],
        dtype=np.float32,
    )
    embedding = (z * weights).astype(np.float32)
    return embedding, raw, z


def search(query_path: str, top_k: int = 5) -> dict:
    """Trả về dict {audio, results, raw_features, z_vector, embedding} cho UI hiển thị."""
    audio = audio_io.preprocess(query_path)
    stats = db.load_stats()
    embedding, raw, z = _build_query_embedding(audio, stats)
    results = db.query_topk(embedding, top_k=top_k)
    return {
        "audio": audio,
        "results": results,
        "raw_features": raw,
        "z_vector": z,
        "embedding": embedding,
        "feature_order": features.FEATURE_ORDER,
        "feature_groups": features.FEATURE_GROUPS,
    }
