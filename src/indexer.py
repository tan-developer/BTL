"""Pipeline offline: scan data/ → preprocess → extract features →
fit z-score → build embedding → bulk insert vào PostgreSQL."""
import os
import sys
import time
from pathlib import Path
import numpy as np
from dotenv import load_dotenv

from src import audio_io, features, db
from src.filename_parser import parse

load_dotenv()
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))

# Map tên instrument từ filename → tên trong DB instruments table
INSTRUMENT_NAME_MAP = {
    "double-bass": "Double Bass",
    "guitar": "Guitar",
    "banjo": "banjo",
    "cello": "cello",
    "mandolin": "mandolin",
    "viola": "viola",
    "violin": "violin",
}


def collect_files() -> list:
    return sorted(DATA_DIR.rglob("*.wav"))


def extract_one(path: Path) -> tuple:
    """Trả về (raw_features, file_metadata)."""
    audio = audio_io.preprocess(str(path))
    raw = features.extract(audio)
    meta = parse(path.name)
    duration_sec = audio.size / audio_io.SAMPLE_RATE
    return raw, {**meta, "filepath": str(path), "filename": path.name,
                 "duration_sec": duration_sec, "sample_rate": audio_io.SAMPLE_RATE}


def fit_zscore(raw_list: list) -> dict:
    """Tính μ, σ cho mỗi feature trên toàn dataset."""
    matrix = np.array([[r[name] for name in features.FEATURE_ORDER] for r in raw_list])
    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0)
    stds[stds < 1e-8] = 1.0
    return {"means": means, "stds": stds}


def build_embedding(raw: dict, stats: dict) -> np.ndarray:
    """z-score → nhân group_weight."""
    vec = np.array([raw[name] for name in features.FEATURE_ORDER], dtype=np.float32)
    z = (vec - stats["means"]) / stats["stds"]
    weights = np.array(
        [features.GROUP_WEIGHTS[features.FEATURE_GROUPS[name]] for name in features.FEATURE_ORDER],
        dtype=np.float32,
    )
    return (z * weights).astype(np.float32)


def run():
    print("=" * 60)
    print("BTL Indexer — bắt đầu")
    print("=" * 60)
    t0 = time.time()

    db.truncate_data()
    paths = collect_files()
    print(f"Tìm thấy {len(paths)} file .wav")

    raw_list = []
    meta_list = []
    failed = []
    for i, p in enumerate(paths, 1):
        try:
            raw, meta = extract_one(p)
            raw_list.append(raw)
            meta_list.append(meta)
            if i % 50 == 0:
                print(f"  Trích xuất {i}/{len(paths)}")
        except Exception as e:
            failed.append((p.name, str(e)))
            print(f"  X {p.name}: {e}", file=sys.stderr)

    print(f"\nTrích xuất thành công: {len(raw_list)}/{len(paths)}")
    if failed:
        print(f"Lỗi: {len(failed)} file")

    print("\nFitting z-score statistics...")
    stats = fit_zscore(raw_list)

    print("Saving feature_stats...")
    stats_rows = [
        {
            "feature_name": name,
            "feature_index": i,
            "mean_value": float(stats["means"][i]),
            "std_value": float(stats["stds"][i]),
            "group_name": features.FEATURE_GROUPS[name],
            "group_weight": features.GROUP_WEIGHTS[features.FEATURE_GROUPS[name]],
        }
        for i, name in enumerate(features.FEATURE_ORDER)
    ]
    db.save_stats(stats_rows)

    print("Inserting audio_files + features...")
    insert_failed = 0
    for i, (raw, meta) in enumerate(zip(raw_list, meta_list), 1):
        try:
            inst_name = INSTRUMENT_NAME_MAP.get(meta["instrument"], meta["instrument"])
            inst_id = db.get_instrument_id(inst_name)
            af_id = db.insert_audio_file({
                "instrument_id": inst_id,
                "filename": meta["filename"],
                "filepath": meta["filepath"],
                "pitch": meta["pitch"],
                "duration_label": meta["duration_label"],
                "dynamics": meta["dynamics"],
                "technique": meta["technique"],
                "duration_sec": meta["duration_sec"],
                "sample_rate": meta["sample_rate"],
            })
            embedding = build_embedding(raw, stats)
            raw_float = {k: float(v) for k, v in raw.items()}
            db.insert_features(af_id, raw_float, features.FEATURE_ORDER, embedding)
            if i % 50 == 0:
                print(f"  Inserted {i}/{len(raw_list)}")
        except Exception as e:
            print(f"  X Insert {meta['filename']}: {e}", file=sys.stderr)
            insert_failed += 1

    elapsed = time.time() - t0
    print(f"\n[OK] Indexing hoàn tất trong {elapsed:.1f}s")
    print(f"  Extract failed: {len(failed)}")
    print(f"  Insert failed: {insert_failed}")


if __name__ == "__main__":
    run()
