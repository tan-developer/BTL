import pytest
from src import search, db
import subprocess
import sys


@pytest.fixture(autouse=True, scope="session")
def ensure_db_populated():
    """Đảm bảo DB có data trước khi chạy search tests. Re-index nếu cần."""
    with db.connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM features")
        count = cur.fetchone()[0]
    if count < 100:
        subprocess.run(
            [sys.executable, "-m", "src.indexer"],
            cwd=str(__import__("pathlib").Path(__file__).parent.parent),
            check=True,
        )


def test_search_returns_top5(sample_violin):
    out = search.search(str(sample_violin), top_k=5)
    assert len(out["results"]) == 5
    assert "similarity" in out["results"][0]


def test_search_top1_is_self_or_same_instrument(sample_violin):
    """Vì violin đã có trong DB, top-1 phải là chính file đó hoặc cùng instrument."""
    out = search.search(str(sample_violin), top_k=1)
    top1 = out["results"][0]
    assert top1["similarity"] > 0.95 or top1["instrument"] == "violin"


def test_search_returns_raw_and_z_vector(sample_cello):
    out = search.search(str(sample_cello), top_k=3)
    assert len(out["raw_features"]) == 60
    assert len(out["z_vector"]) == 60


def test_search_decreasing_similarity(sample_violin):
    out = search.search(str(sample_violin), top_k=5)
    sims = [r["similarity"] for r in out["results"]]
    assert all(sims[i] >= sims[i + 1] for i in range(len(sims) - 1))
