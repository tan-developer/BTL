import os
from pathlib import Path
import pytest

@pytest.fixture
def data_dir():
    return Path(__file__).parent.parent / "data"

@pytest.fixture
def sample_violin(data_dir):
    """Một file violin bất kỳ."""
    files = sorted((data_dir / "violin").glob("*.wav"))
    assert len(files) > 0, "Cần dataset trong data/violin/"
    return files[0]

@pytest.fixture
def sample_cello(data_dir):
    files = sorted((data_dir / "cello").glob("*.wav"))
    assert len(files) > 0
    return files[0]
