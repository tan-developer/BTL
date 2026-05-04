"""Streamlit UI cho hệ thống tìm kiếm tiếng nhạc cụ bộ dây."""
import sys
import tempfile
from pathlib import Path

# Streamlit run app.py từ thư mục src/, cần thêm project root vào sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa
import librosa.display
import streamlit as st

from src import audio_io, features
from src.search import search

st.set_page_config(page_title="BTL CSDLDPT — String Instrument Search",
                   page_icon="🎻", layout="wide")
st.title("🎻 Tìm kiếm tiếng nhạc cụ bộ dây")
st.caption("Upload 1 file âm thanh → trả về 5 file giống nhất trong dataset")

with st.sidebar:
    st.header("Cấu hình")
    uploaded = st.file_uploader("File âm thanh", type=["wav", "mp3", "flac", "ogg"])
    top_k = st.slider("Top-K", min_value=1, max_value=10, value=5)
    run = st.button("🔍 Search", type="primary", use_container_width=True)

if not run or uploaded is None:
    st.info("Upload file ở sidebar và bấm Search để bắt đầu.")
    st.stop()

with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False) as tmp:
    tmp.write(uploaded.getvalue())
    query_path = tmp.name

# === Section 1: Query info ===
st.header("1. File query")
col1, col2 = st.columns([1, 2])
with col1:
    st.metric("Filename", uploaded.name)
with col2:
    st.audio(uploaded.getvalue())

with st.spinner("Đang trích xuất đặc trưng và tìm kiếm..."):
    out = search(query_path, top_k=top_k)

audio = out["audio"]
raw = out["raw_features"]
z = out["z_vector"]
results = out["results"]

# === Section 2: Kết quả trung gian ===
st.header("2. Kết quả trung gian")

st.subheader("2.1 Waveform (sau khi chuẩn hoá 3s, mono 22050Hz)")
fig, ax = plt.subplots(figsize=(10, 2))
librosa.display.waveshow(audio, sr=audio_io.SAMPLE_RATE, ax=ax)
ax.set_xlabel("Time (s)")
st.pyplot(fig)
plt.close(fig)

st.subheader("2.2 Mel-spectrogram (dB)")
fig, ax = plt.subplots(figsize=(10, 3))
S = librosa.feature.melspectrogram(y=audio, sr=audio_io.SAMPLE_RATE,
                                   n_fft=2048, hop_length=512, n_mels=128)
S_db = librosa.power_to_db(S, ref=np.max)
img = librosa.display.specshow(S_db, sr=audio_io.SAMPLE_RATE, hop_length=512,
                                x_axis="time", y_axis="mel", ax=ax)
fig.colorbar(img, ax=ax, format="%+2.0f dB")
st.pyplot(fig)
plt.close(fig)

st.subheader("2.3 Bảng 60 đặc trưng (raw → z-score → group)")
df = pd.DataFrame({
    "feature": features.FEATURE_ORDER,
    "raw": [raw[n] for n in features.FEATURE_ORDER],
    "z_score": z,
    "group": [features.FEATURE_GROUPS[n] for n in features.FEATURE_ORDER],
    "group_weight": [features.GROUP_WEIGHTS[features.FEATURE_GROUPS[n]] for n in features.FEATURE_ORDER],
})
st.dataframe(df, use_container_width=True, height=400)

# === Section 3: Top-K results ===
st.header(f"3. Top-{top_k} kết quả")
res_df = pd.DataFrame([
    {
        "rank": i + 1,
        "instrument": r["instrument"],
        "filename": r["filename"],
        "pitch": r["pitch"],
        "technique": r["technique"],
        "similarity": f"{r['similarity']:.4f}",
        "similarity_pct": f"{r['similarity']*100:.1f}%",
    }
    for i, r in enumerate(results)
])
st.dataframe(res_df, use_container_width=True, hide_index=True)

st.subheader("3.1 Audio player cho từng kết quả")
for i, r in enumerate(results, 1):
    cols = st.columns([1, 4, 2])
    cols[0].markdown(f"**#{i}**")
    cols[1].markdown(f"`{r['filename']}` — **{r['instrument']}** — sim **{r['similarity']*100:.1f}%**")
    try:
        cols[2].audio(r["filepath"])
    except Exception as e:
        cols[2].caption(f"(không đọc được file: {e})")

# === Section 4: So sánh query vs top-1 ===
st.header("4. So sánh spectrogram: query vs top-1")
top1 = results[0]
try:
    top1_audio = audio_io.preprocess(top1["filepath"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 3))
    for ax, a, title in [(axes[0], audio, "Query"),
                         (axes[1], top1_audio, f"Top-1: {top1['instrument']}")]:
        S = librosa.feature.melspectrogram(y=a, sr=audio_io.SAMPLE_RATE,
                                          n_fft=2048, hop_length=512, n_mels=128)
        S_db = librosa.power_to_db(S, ref=np.max)
        librosa.display.specshow(S_db, sr=audio_io.SAMPLE_RATE, hop_length=512,
                                 x_axis="time", y_axis="mel", ax=ax)
        ax.set_title(title)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
except Exception as e:
    st.warning(f"Không thể so sánh: {e}")
