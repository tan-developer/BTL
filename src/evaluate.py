"""Đánh giá hệ thống: 80/20 split, Precision@5, Top-1, MRR, confusion matrix,
held-out instrument test."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from src import audio_io, features, db, indexer
from src.filename_parser import parse

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
INSTRUMENTS = ["violin", "viola", "cello", "Double Bass", "Guitar", "mandolin", "banjo"]


def _normalize_instrument_name(name: str) -> str:
    """Map filename token -> DB instrument name. Mirror logic from indexer if applicable."""
    name_map = getattr(indexer, "INSTRUMENT_NAME_MAP", None)
    if name_map and name in name_map:
        return name_map[name]
    return name


def collect_all():
    """Trả về list[(path, instrument_db_name)]."""
    items = []
    for p in indexer.collect_files():
        try:
            inst_raw = parse(p.name)["instrument"]
            inst = _normalize_instrument_name(inst_raw)
            items.append((p, inst))
        except Exception:
            pass
    return items


def split_train_test(items, test_size=0.2, random_state=42):
    paths = [p for p, _ in items]
    labels = [i for _, i in items]
    return train_test_split(paths, labels, test_size=test_size,
                            stratify=labels, random_state=random_state)


def index_subset(paths, labels):
    """Re-index DB chỉ với train subset."""
    db.truncate_data()
    raw_list, meta_list = [], []
    for p, lbl in zip(paths, labels):
        try:
            raw, meta = indexer.extract_one(p)
            raw_list.append(raw)
            meta_list.append(meta)
        except Exception as e:
            print(f"skip {p.name}: {e}")
    if not raw_list:
        raise RuntimeError("No files indexed in subset")
    stats = indexer.fit_zscore(raw_list)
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
    for raw, meta in zip(raw_list, meta_list):
        try:
            inst_name = _normalize_instrument_name(meta["instrument"])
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
            embedding = indexer.build_embedding(raw, stats)
            raw_float = {k: float(v) for k, v in raw.items()}
            db.insert_features(af_id, raw_float, features.FEATURE_ORDER, embedding)
        except Exception as e:
            print(f"insert failed {meta['filename']}: {e}")


def query_one(path):
    """Trả về list các instrument xếp hạng top-K (K=5)."""
    from src.search import search
    out = search(str(path), top_k=5)
    return [r["instrument"] for r in out["results"]]


def compute_metrics(test_paths, test_labels, k=5):
    p_at_k_sum = 0.0
    top1_correct = 0
    mrr_sum = 0.0
    confusion = defaultdict(lambda: defaultdict(int))

    for path, true_inst in zip(test_paths, test_labels):
        ranked = query_one(path)
        if not ranked:
            continue
        p_at_k_sum += sum(1 for inst in ranked[:k] if inst == true_inst) / k
        if ranked[0] == true_inst:
            top1_correct += 1
        rr = 0.0
        for i, inst in enumerate(ranked, 1):
            if inst == true_inst:
                rr = 1.0 / i
                break
        mrr_sum += rr
        confusion[true_inst][ranked[0]] += 1

    n = len(test_paths)
    return {
        "n_test": n,
        "precision_at_5": p_at_k_sum / n,
        "top1_accuracy": top1_correct / n,
        "mrr": mrr_sum / n,
        "confusion": {k: dict(v) for k, v in confusion.items()},
    }


def plot_confusion(confusion, path):
    df = pd.DataFrame(0, index=INSTRUMENTS, columns=INSTRUMENTS)
    for true_inst, preds in confusion.items():
        for pred_inst, count in preds.items():
            if true_inst in df.index and pred_inst in df.columns:
                df.loc[true_inst, pred_inst] = count
    plt.figure(figsize=(9, 7))
    sns.heatmap(df, annot=True, fmt="d", cmap="Blues", cbar=True)
    plt.title("Confusion Matrix (true -> top-1 predicted)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def held_out_test():
    """Cho mỗi nhạc cụ: tách ra → query bằng file của nó → xem top-5 trả về gì."""
    items = collect_all()
    rows = []
    for held in INSTRUMENTS:
        train = [(p, l) for p, l in items if l != held]
        test = [(p, l) for p, l in items if l == held]
        if not test or not train:
            continue
        print(f"  Held-out: {held} ({len(test)} test files, {len(train)} train)")
        train_paths = [p for p, _ in train]
        train_labels = [l for _, l in train]
        index_subset(train_paths, train_labels)

        sample_test = test[:5]
        for tpath, _ in sample_test:
            try:
                ranked = query_one(tpath)
            except Exception as e:
                print(f"    query failed {tpath.name}: {e}")
                continue
            rows.append({
                "held_out": held,
                "query_file": tpath.name,
                "top1": ranked[0] if len(ranked) > 0 else "",
                "top2": ranked[1] if len(ranked) > 1 else "",
                "top3": ranked[2] if len(ranked) > 2 else "",
                "top4": ranked[3] if len(ranked) > 3 else "",
                "top5": ranked[4] if len(ranked) > 4 else "",
            })
    return pd.DataFrame(rows)


def main():
    print("=" * 60)
    print("ĐÁNH GIÁ — Test 1: 80/20 stratified split")
    print("=" * 60)
    items = collect_all()
    train_paths, test_paths, train_labels, test_labels = split_train_test(items)
    print(f"Train: {len(train_paths)} | Test: {len(test_paths)}")

    print("Re-indexing với 80% train subset...")
    index_subset(train_paths, train_labels)

    print("Querying test set...")
    metrics = compute_metrics(test_paths, test_labels)
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion"}, indent=2))

    plot_confusion(metrics["confusion"], RESULTS_DIR / "confusion_matrix.png")
    print(f"Confusion matrix saved -> {RESULTS_DIR / 'confusion_matrix.png'}")

    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("ĐÁNH GIÁ — Test 2: Held-out instrument")
    print("=" * 60)
    df = held_out_test()
    df.to_csv(RESULTS_DIR / "held_out_results.csv", index=False)
    print(df.to_string())

    print("\n" + "=" * 60)
    print("Re-indexing toàn bộ dataset cho demo...")
    print("=" * 60)
    indexer.run()


if __name__ == "__main__":
    main()
