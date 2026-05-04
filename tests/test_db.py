import numpy as np
import pytest
from src import db
from src.features import FEATURE_ORDER, FEATURE_GROUPS, GROUP_WEIGHTS


@pytest.fixture(autouse=True)
def reset_db():
    """Truncate trước mỗi test để cô lập (chỉ trong file này)."""
    db.truncate_data()
    yield
    # Không truncate sau test để không phá data cho tests khác


def test_get_instrument_id_for_violin():
    iid = db.get_instrument_id("violin")
    assert iid > 0


def test_get_instrument_id_unknown_raises():
    with pytest.raises(ValueError):
        db.get_instrument_id("kazoo")


def test_insert_and_query_topk():
    iid = db.get_instrument_id("violin")
    af_id = db.insert_audio_file({
        "instrument_id": iid,
        "filename": "test.wav",
        "filepath": "/tmp/test.wav",
        "pitch": "A4",
        "duration_label": "05",
        "dynamics": "forte",
        "technique": "arco-normal",
        "duration_sec": 0.5,
        "sample_rate": 22050,
    })
    assert af_id > 0

    feats = {name: float(i) for i, name in enumerate(FEATURE_ORDER)}
    embedding = np.array([float(i) for i in range(60)], dtype=np.float32)
    db.insert_features(af_id, feats, FEATURE_ORDER, embedding)

    results = db.query_topk(embedding, top_k=1)
    assert len(results) == 1
    assert results[0]["filename"] == "test.wav"
    assert results[0]["similarity"] > 0.99


def test_save_and_load_stats():
    stats = [
        {
            "feature_name": name,
            "feature_index": i,
            "mean_value": float(i),
            "std_value": 1.0,
            "group_name": FEATURE_GROUPS[name],
            "group_weight": GROUP_WEIGHTS[FEATURE_GROUPS[name]],
        }
        for i, name in enumerate(FEATURE_ORDER)
    ]
    db.save_stats(stats)
    loaded = db.load_stats()
    assert len(loaded["names"]) == 60
    assert loaded["names"] == list(FEATURE_ORDER)
    assert loaded["index_map"]["mfcc_1_mean"] == 0
