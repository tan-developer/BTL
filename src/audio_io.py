"""Audio loading and preprocessing.

Pipeline: load → mono → resample 22050 → trim silence → normalize → pad/cut 3s.
"""
import os
import numpy as np
import librosa

SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "22050"))
TARGET_DURATION_SEC = float(os.getenv("TARGET_DURATION_SEC", "3.0"))
TARGET_SAMPLES = int(SAMPLE_RATE * TARGET_DURATION_SEC)
PEAK_TARGET = 10 ** (-1.0 / 20.0)  # -1 dBFS ≈ 0.891
TRIM_TOP_DB = 30


def preprocess(path: str) -> np.ndarray:
    """Load và chuẩn hoá audio thành mảng 1D 22050 Hz, 3.0 giây.

    Returns: np.ndarray shape (66150,) dtype float32.
    """
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)

    audio, _ = librosa.effects.trim(audio, top_db=TRIM_TOP_DB)

    if audio.size == 0:
        return np.zeros(TARGET_SAMPLES, dtype=np.float32)

    peak = np.abs(audio).max()
    if peak > 1e-8:
        audio = audio * (PEAK_TARGET / peak)

    if audio.shape[0] >= TARGET_SAMPLES:
        start = (audio.shape[0] - TARGET_SAMPLES) // 2
        audio = audio[start : start + TARGET_SAMPLES]
    else:
        if audio.shape[0] < SAMPLE_RATE // 2:
            n_repeats = (TARGET_SAMPLES // audio.shape[0]) + 1
            audio = np.tile(audio, n_repeats)[:TARGET_SAMPLES]
        else:
            pad_total = TARGET_SAMPLES - audio.shape[0]
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            audio = np.pad(audio, (pad_left, pad_right), mode="constant")

    return audio.astype(np.float32)
