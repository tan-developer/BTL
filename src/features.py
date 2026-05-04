"""Trích xuất 60 đặc trưng âm thanh chia 3 nhóm.

Timbre (36 dims, weight 0.60): MFCC, spectral_*
Harmony (16 dims, weight 0.25): chroma, F0, HNR
Dynamics (8 dims, weight 0.15): ZCR, RMS, attack/decay, tempo, onset
"""
import numpy as np
import librosa

SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MFCC = 13
N_MELS = 128

# Tên đặc trưng theo thứ tự cố định trong vector embedding
FEATURE_ORDER = (
    [f"mfcc_{i}_mean" for i in range(1, 14)]
    + [f"mfcc_{i}_std" for i in range(1, 14)]
    + [
        "spectral_centroid_mean", "spectral_centroid_std",
        "spectral_bandwidth_mean", "spectral_bandwidth_std",
        "spectral_rolloff_mean", "spectral_rolloff_std",
        "spectral_contrast_mean", "spectral_contrast_std",
        "spectral_flatness_mean", "spectral_flatness_std",
    ]
    + [f"chroma_{i}_mean" for i in range(1, 13)]
    + ["f0_mean", "f0_std", "hnr_mean", "hnr_std"]
    + [
        "zcr_mean", "zcr_std",
        "rms_mean", "rms_std",
        "attack_time", "decay_time",
        "tempo", "onset_rate",
    ]
)
assert len(FEATURE_ORDER) == 60

# Phân nhóm
TIMBRE_FEATURES = set(FEATURE_ORDER[:36])
HARMONY_FEATURES = set(FEATURE_ORDER[36:52])
DYNAMICS_FEATURES = set(FEATURE_ORDER[52:60])

FEATURE_GROUPS = {}
for f in TIMBRE_FEATURES:
    FEATURE_GROUPS[f] = "timbre"
for f in HARMONY_FEATURES:
    FEATURE_GROUPS[f] = "harmony"
for f in DYNAMICS_FEATURES:
    FEATURE_GROUPS[f] = "dynamics"

GROUP_WEIGHTS = {
    "timbre": 0.60,
    "harmony": 0.25,
    "dynamics": 0.15,
}


def extract(audio: np.ndarray) -> dict:
    """Trích 60 đặc trưng từ audio array (1D, 22050 Hz, 3s)."""
    raise NotImplementedError("Implement in next task")
