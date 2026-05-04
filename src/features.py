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


def _safe_stat(arr: np.ndarray, fn) -> float:
    """Wrapper an toàn: NaN/inf → 0.0."""
    try:
        v = float(fn(arr))
        return v if np.isfinite(v) else 0.0
    except Exception:
        return 0.0


def _attack_decay(audio: np.ndarray, sr: int) -> tuple[float, float]:
    """Tính attack time (silence → 90% peak) và decay time (peak → 50%)."""
    envelope = np.abs(audio)
    if envelope.size == 0 or envelope.max() < 1e-6:
        return 0.0, 0.0
    peak_idx = int(np.argmax(envelope))
    peak = envelope[peak_idx]

    threshold_attack_lo = 0.1 * peak
    pre = envelope[:peak_idx]
    if pre.size == 0:
        attack_time = 0.0
    else:
        below = np.where(pre < threshold_attack_lo)[0]
        start = below[-1] if below.size > 0 else 0
        attack_time = (peak_idx - start) / sr

    threshold_decay = 0.5 * peak
    post = envelope[peak_idx:]
    below = np.where(post < threshold_decay)[0]
    if below.size > 0:
        decay_time = below[0] / sr
    else:
        decay_time = (audio.size - peak_idx) / sr

    return attack_time, decay_time


def _hnr(audio: np.ndarray, sr: int) -> tuple[float, float]:
    """Harmonic-to-Noise Ratio (mean, std) qua framewise harmonic/percussive split."""
    try:
        y_harm, y_perc = librosa.effects.hpss(audio)
        frame_len = N_FFT
        hop = HOP_LENGTH
        n_frames = 1 + (audio.size - frame_len) // hop
        if n_frames <= 1:
            return 0.0, 0.0
        ratios = []
        for i in range(n_frames):
            s = i * hop
            e = s + frame_len
            h = np.sum(y_harm[s:e] ** 2) + 1e-10
            p = np.sum(y_perc[s:e] ** 2) + 1e-10
            ratios.append(10 * np.log10(h / p))
        ratios = np.array(ratios)
        return _safe_stat(ratios, np.mean), _safe_stat(ratios, np.std)
    except Exception:
        return 0.0, 0.0


def extract(audio: np.ndarray) -> dict:
    """Trích 60 đặc trưng từ audio array (1D, 22050 Hz, 3s)."""
    sr = SAMPLE_RATE
    result: dict = {}

    # === Timbre ===
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC,
                                n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    for i in range(N_MFCC):
        result[f"mfcc_{i+1}_mean"] = _safe_stat(mfcc[i], np.mean)
        result[f"mfcc_{i+1}_std"] = _safe_stat(mfcc[i], np.std)

    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr,
                                                 n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    result["spectral_centroid_mean"] = _safe_stat(centroid, np.mean)
    result["spectral_centroid_std"] = _safe_stat(centroid, np.std)

    bw = librosa.feature.spectral_bandwidth(y=audio, sr=sr,
                                            n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    result["spectral_bandwidth_mean"] = _safe_stat(bw, np.mean)
    result["spectral_bandwidth_std"] = _safe_stat(bw, np.std)

    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, roll_percent=0.85,
                                               n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    result["spectral_rolloff_mean"] = _safe_stat(rolloff, np.mean)
    result["spectral_rolloff_std"] = _safe_stat(rolloff, np.std)

    contrast = librosa.feature.spectral_contrast(y=audio, sr=sr,
                                                 n_fft=N_FFT, hop_length=HOP_LENGTH)
    contrast_mean_band = contrast.mean(axis=0)
    result["spectral_contrast_mean"] = _safe_stat(contrast_mean_band, np.mean)
    result["spectral_contrast_std"] = _safe_stat(contrast_mean_band, np.std)

    flatness = librosa.feature.spectral_flatness(y=audio,
                                                 n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    result["spectral_flatness_mean"] = _safe_stat(flatness, np.mean)
    result["spectral_flatness_std"] = _safe_stat(flatness, np.std)

    # === Harmony ===
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr,
                                         n_fft=N_FFT, hop_length=HOP_LENGTH)
    for i in range(12):
        result[f"chroma_{i+1}_mean"] = _safe_stat(chroma[i], np.mean)

    try:
        f0 = librosa.yin(audio, fmin=27.5, fmax=4186, sr=sr,
                         frame_length=N_FFT, hop_length=HOP_LENGTH)
        f0_valid = f0[np.isfinite(f0) & (f0 > 0)]
        if f0_valid.size > 0:
            result["f0_mean"] = float(np.mean(f0_valid))
            result["f0_std"] = float(np.std(f0_valid))
        else:
            result["f0_mean"] = 0.0
            result["f0_std"] = 0.0
    except Exception:
        result["f0_mean"] = 0.0
        result["f0_std"] = 0.0

    hnr_mean, hnr_std = _hnr(audio, sr)
    result["hnr_mean"] = hnr_mean
    result["hnr_std"] = hnr_std

    # === Dynamics ===
    zcr = librosa.feature.zero_crossing_rate(audio,
                                             frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    result["zcr_mean"] = _safe_stat(zcr, np.mean)
    result["zcr_std"] = _safe_stat(zcr, np.std)

    rms = librosa.feature.rms(y=audio, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    result["rms_mean"] = _safe_stat(rms, np.mean)
    result["rms_std"] = _safe_stat(rms, np.std)

    attack, decay = _attack_decay(audio, sr)
    result["attack_time"] = attack
    result["decay_time"] = decay

    try:
        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr, hop_length=HOP_LENGTH)
        result["tempo"] = float(tempo) if np.isfinite(tempo) else 0.0
    except Exception:
        result["tempo"] = 0.0

    try:
        onsets = librosa.onset.onset_detect(y=audio, sr=sr, hop_length=HOP_LENGTH, units="time")
        duration = audio.size / sr
        result["onset_rate"] = float(len(onsets) / duration) if duration > 0 else 0.0
    except Exception:
        result["onset_rate"] = 0.0

    return result
