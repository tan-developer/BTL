import numpy as np
from src import audio_io

TARGET_SR = 22050
TARGET_LEN = 3.0
EXPECTED_SAMPLES = int(TARGET_SR * TARGET_LEN)  # 66150

def test_preprocess_returns_mono_1d_array(sample_violin):
    audio = audio_io.preprocess(str(sample_violin))
    assert audio.ndim == 1
    assert audio.dtype == np.float32 or audio.dtype == np.float64

def test_preprocess_returns_exact_length(sample_violin):
    audio = audio_io.preprocess(str(sample_violin))
    assert audio.shape[0] == EXPECTED_SAMPLES

def test_preprocess_normalized_amplitude(sample_violin):
    """Peak amplitude phải gần -1 dBFS (≈0.891)."""
    audio = audio_io.preprocess(str(sample_violin))
    peak = np.abs(audio).max()
    assert 0.85 <= peak <= 1.0

def test_preprocess_handles_short_file(data_dir):
    """File ngắn (note 0.25s) phải pad đủ 3s."""
    short_files = list(data_dir.glob("*/*_025_*.wav"))
    if not short_files:
        return
    audio = audio_io.preprocess(str(short_files[0]))
    assert audio.shape[0] == EXPECTED_SAMPLES

def test_preprocess_handles_long_file(data_dir):
    """File phrase dài >3s phải cắt còn 3s."""
    long_files = list(data_dir.glob("*/*_phrase_*.wav"))
    if not long_files:
        return
    audio = audio_io.preprocess(str(long_files[0]))
    assert audio.shape[0] == EXPECTED_SAMPLES
