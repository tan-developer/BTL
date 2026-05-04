# Hệ thống tìm kiếm tiếng nhạc cụ bộ dây — Design Spec

**Project:** BTL CSDLDPT — Multimedia Database
**Date:** 2026-05-05
**Status:** Approved by user, ready for planning

---

## 1. Bối cảnh & Mục tiêu

Xây dựng hệ thống tìm kiếm tiếng nhạc cụ bộ dây dựa trên độ tương đồng âm thanh:
- **Đầu vào:** một file âm thanh đơn tấu nhạc cụ bộ dây (đã có hoặc chưa có trong dataset).
- **Đầu ra:** 5 file giống nhất trong dataset, xếp theo độ tương đồng giảm dần.
- **Demo:** Streamlit web app hiển thị waveform, spectrogram, bảng đặc trưng, audio player của top-5.
- **Đánh giá:** Precision@5, Top-1 Accuracy, MRR, confusion matrix, held-out instrument test.

## 2. Dataset

- **580 file `.wav`** (đã có sẵn ở `data/`), 7 nhạc cụ bộ dây:
  - violin (100), Guitar (100), viola (80), mandolin (80), Double Bass (80), cello (80), banjo (60).
- Naming convention (Philharmonia Orchestra style):
  `<instrument>_<pitch>_<duration>_<dynamics>_<technique>.wav`
  ví dụ `cello_A5_05_mezzo-piano_arco-normal.wav`.
- Phân nhóm họ:
  - **Bowed (kéo cung):** violin, viola, cello, Double Bass.
  - **Plucked (gảy):** Guitar, mandolin, banjo.

## 3. Tech Stack

| Tầng | Công nghệ |
|---|---|
| Ngôn ngữ | Python 3.10+ |
| Audio | librosa, soundfile, numpy, scipy |
| ML / metrics | scikit-learn |
| DBMS | PostgreSQL 14+ với extension `pgvector` |
| DB driver | psycopg2-binary, pgvector-python |
| UI | Streamlit |
| Visualization | matplotlib, seaborn |
| Testing | pytest |
| Config | python-dotenv (`.env`) |

## 4. Kiến trúc — Sơ đồ khối

### 4.1 Offline pipeline (chạy 1 lần khi khởi tạo dataset)

```
data/*.wav (580)
   │
   ▼
[audio_io.preprocess]  → mono 22050Hz, trim silence, normalize -1dBFS, pad/cut → 3.0s
   │
   ▼
[features.extract] → dict 60 features (raw values)
   │
   ├── parse filename → instrument, pitch, duration_label, dynamics, technique
   │
   ▼
[indexer.fit_zscore] → tính μ, σ cho mỗi feature trên toàn dataset
   │
   ▼
[indexer.build_embedding] → z-score normalize → nhân group_weight
   │                                  (timbre 0.6, harmony 0.25, dynamics 0.15)
   ▼
PostgreSQL:
   - instruments
   - audio_files  (metadata từ filename + duration thực tế)
   - features     (60 cột raw + cột embedding vector(60))
   - feature_stats (μ, σ, group, weight)
```

### 4.2 Online pipeline (mỗi query từ UI)

```
new audio file (upload)
   │
   ▼
[audio_io.preprocess] (giống offline)
   │
   ▼
[features.extract] → 60 features
   │
   ▼
[search.zscore_with_db_stats] → load μ,σ từ feature_stats
   │
   ▼
[search.apply_weights] → vector(60) đã weighted
   │
   ▼
PostgreSQL pgvector query:
   SELECT ... ORDER BY embedding <=> $1 LIMIT 5
   │
   ▼
Top-5 results với similarity = 1 - cosine_distance
   │
   ▼
Streamlit UI:
   - Waveform (query)
   - Mel-spectrogram (query)
   - Bảng 60 features (raw + z-score)
   - Top-5: rank, filename, instrument, similarity %, audio player
   - Spectrogram so sánh query vs top-1
```

## 5. Bộ đặc trưng — 60 chiều, 3 nhóm

### 5.1 Nhóm A — TIMBRE (36 chiều, weight 0.60)

Lý do trọng số cao nhất: âm sắc là yếu tố phân biệt nhạc cụ mạnh nhất (cùng note, cùng dynamics, khác nhạc cụ → timbre khác hoàn toàn).

| Feature | Số chiều | Ý nghĩa | Phân biệt nhạc cụ thế nào |
|---|---|---|---|
| MFCC[1..13] mean | 13 | Hệ số cepstral mô phỏng cảm nhận tai người | MFCC1 ≈ năng lượng, MFCC2-5 độ sáng/tối, MFCC6-13 formant thân nhạc cụ |
| MFCC[1..13] std | 13 | Độ ổn định âm sắc theo thời gian | Vibrato (violin) → std cao; gảy ổn định → std thấp |
| Spectral Centroid mean+std | 2 | "Tâm phổ" (Hz) | violin > viola > cello > Double Bass theo thứ tự giảm |
| Spectral Bandwidth mean+std | 2 | Độ rộng phổ quanh centroid | Phổ tập trung (bowed) vs trải rộng (banjo) |
| Spectral Rolloff (85%) mean+std | 2 | Tần số chứa 85% năng lượng | Tổng quát vùng cao/thấp |
| Spectral Contrast mean, std | 2 | Chênh lệch peak–valley trong từng octave | Plucked có contrast cao (peaks rõ); bowed thấp hơn |
| Spectral Flatness mean+std | 2 | Geometric/arithmetic mean ratio | Tonal (arco) ≈ thấp; noise-like (col-legno) ≈ cao |

### 5.2 Nhóm B — HARMONY (16 chiều, weight 0.25)

Lý do trọng số trung bình: cao độ giúp phân biệt khoảng âm vực (Double Bass vs violin) nhưng cùng nhạc cụ chơi nhiều note khác nhau → không phải dấu hiệu chính.

| Feature | Số chiều | Ý nghĩa |
|---|---|---|
| Chroma[1..12] mean | 12 | Phân bố năng lượng trên 12 nốt nhạc (C, C#, ..., B), không phụ thuộc octave |
| F0 mean+std (Hz) | 2 | Cao độ cơ bản qua `librosa.yin`. Std cao = vibrato/glissando |
| Harmonic-to-Noise Ratio mean+std | 2 | Tỉ lệ năng lượng harmonic vs noise. Bowed cao; pizzicato/gảy thấp |

### 5.3 Nhóm C — DYNAMICS (8 chiều, weight 0.15)

Lý do trọng số thấp nhất: dynamics phụ thuộc cách chơi nhiều hơn nhạc cụ; nhưng vẫn quan trọng để phân biệt bowed (sustained) vs plucked (decay nhanh).

| Feature | Số chiều | Ý nghĩa |
|---|---|---|
| Zero-Crossing Rate mean+std | 2 | Số lần waveform đổi dấu/giây. Cao = noisy/percussive; thấp = tonal |
| RMS energy mean+std | 2 | Mức to trung bình + độ ổn định envelope |
| Attack time | 1 | Thời gian từ silence → 90% peak. Plucked ngắn; bowed dài |
| Decay time | 1 | Thời gian từ peak → 50%. Plucked decay nhanh; bowed sustained |
| Tempo (BPM) | 1 | Cho file `phrase`. Đơn note → ≈0 |
| Onset rate (onsets/sec) | 1 | Số onset/giây. Một note vs nhiều note |

**Tổng: 36 + 16 + 8 = 60 chiều.**

### 5.4 Tham số trích xuất (cố định)

- Sample rate: 22050 Hz (mono)
- Frame size: `n_fft=2048`, `hop_length=512`
- MFCC: `n_mfcc=13`
- Mel: `n_mels=128`
- Pitch: `librosa.yin(fmin=27.5, fmax=4186)` (toàn bộ khoảng âm vực piano)
- Trim: `top_db=30`
- Length: 3.0 giây ± padding silence

## 6. Database Schema

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE instruments (
    id SERIAL PRIMARY KEY,
    name VARCHAR(50) UNIQUE NOT NULL,
    family VARCHAR(20) NOT NULL,                   -- 'bowed' | 'plucked'
    description TEXT
);

CREATE TABLE audio_files (
    id SERIAL PRIMARY KEY,
    instrument_id INT REFERENCES instruments(id),
    filename VARCHAR(255) NOT NULL,
    filepath TEXT NOT NULL,
    pitch VARCHAR(10),                             -- 'A4', 'phrase'
    duration_label VARCHAR(20),                    -- '025','05','1','phrase'
    dynamics VARCHAR(20),                          -- 'forte','mezzo-piano'
    technique VARCHAR(50),                         -- 'arco-normal','pizz'
    duration_sec FLOAT,
    sample_rate INT,
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE features (
    audio_file_id INT PRIMARY KEY REFERENCES audio_files(id) ON DELETE CASCADE,

    -- Timbre group (36 cols)
    mfcc_1_mean FLOAT, mfcc_2_mean FLOAT, mfcc_3_mean FLOAT, mfcc_4_mean FLOAT,
    mfcc_5_mean FLOAT, mfcc_6_mean FLOAT, mfcc_7_mean FLOAT, mfcc_8_mean FLOAT,
    mfcc_9_mean FLOAT, mfcc_10_mean FLOAT, mfcc_11_mean FLOAT, mfcc_12_mean FLOAT, mfcc_13_mean FLOAT,
    mfcc_1_std FLOAT, mfcc_2_std FLOAT, mfcc_3_std FLOAT, mfcc_4_std FLOAT,
    mfcc_5_std FLOAT, mfcc_6_std FLOAT, mfcc_7_std FLOAT, mfcc_8_std FLOAT,
    mfcc_9_std FLOAT, mfcc_10_std FLOAT, mfcc_11_std FLOAT, mfcc_12_std FLOAT, mfcc_13_std FLOAT,
    spectral_centroid_mean FLOAT, spectral_centroid_std FLOAT,
    spectral_bandwidth_mean FLOAT, spectral_bandwidth_std FLOAT,
    spectral_rolloff_mean FLOAT, spectral_rolloff_std FLOAT,
    spectral_contrast_mean FLOAT, spectral_contrast_std FLOAT,
    spectral_flatness_mean FLOAT, spectral_flatness_std FLOAT,

    -- Harmony group (16 cols)
    chroma_1_mean FLOAT, chroma_2_mean FLOAT, chroma_3_mean FLOAT, chroma_4_mean FLOAT,
    chroma_5_mean FLOAT, chroma_6_mean FLOAT, chroma_7_mean FLOAT, chroma_8_mean FLOAT,
    chroma_9_mean FLOAT, chroma_10_mean FLOAT, chroma_11_mean FLOAT, chroma_12_mean FLOAT,
    f0_mean FLOAT, f0_std FLOAT,
    hnr_mean FLOAT, hnr_std FLOAT,

    -- Dynamics group (8 cols)
    zcr_mean FLOAT, zcr_std FLOAT,
    rms_mean FLOAT, rms_std FLOAT,
    attack_time FLOAT, decay_time FLOAT,
    tempo FLOAT, onset_rate FLOAT,

    -- Vector đã z-score + weighted để pgvector tìm kiếm
    embedding vector(60) NOT NULL
);

CREATE INDEX features_embedding_idx ON features
    USING ivfflat (embedding vector_cosine_ops) WITH (lists = 10);

CREATE TABLE feature_stats (
    feature_name VARCHAR(50) PRIMARY KEY,
    feature_index INT NOT NULL,                    -- 0..59 cho thứ tự trong embedding
    mean_value FLOAT NOT NULL,
    std_value FLOAT NOT NULL,
    group_name VARCHAR(20) NOT NULL,               -- 'timbre','harmony','dynamics'
    group_weight FLOAT NOT NULL
);
```

## 7. Module Design

| Module | File | Trách nhiệm | Public API |
|---|---|---|---|
| Audio I/O | `src/audio_io.py` | Load + preprocess audio | `preprocess(path) -> np.ndarray` (mono, 22050, 3s) |
| Feature extraction | `src/features.py` | Trích xuất 60 features từ audio array | `extract(audio: np.ndarray) -> dict[str, float]`; `FEATURE_ORDER: list[str]`; `FEATURE_GROUPS: dict[str, str]` |
| Database | `src/db.py` | Connection + CRUD operations | `get_conn()`, `init_schema()`, `insert_audio_file()`, `insert_features()`, `query_topk()`, `load_stats()`, `save_stats()` |
| Indexer (offline) | `src/indexer.py` | Pipeline khởi tạo dataset | `run(data_dir)`; `parse_filename(filename) -> dict` |
| Search (online) | `src/search.py` | Pipeline truy vấn | `search(query_path, top_k=5) -> list[Result]` |
| Evaluator | `src/evaluate.py` | Tính metric, confusion matrix | `evaluate(test_split=0.2) -> dict`; `held_out_test(instrument)` |
| UI | `src/app.py` | Streamlit frontend | `streamlit run src/app.py` |

## 8. Cơ chế tìm kiếm (chi tiết)

```python
def search(query_wav_path: str, top_k: int = 5) -> list[dict]:
    audio = audio_io.preprocess(query_wav_path)
    raw = features.extract(audio)                              # dict[str, float]

    stats = db.load_stats()                                     # 60 rows from feature_stats
    z_vec = np.zeros(60)
    for name, idx in stats.index_map.items():
        z_vec[idx] = (raw[name] - stats.mean[name]) / stats.std[name]

    weighted = z_vec.copy()
    for name, idx in stats.index_map.items():
        weighted[idx] *= stats.weight[name]

    return db.query_topk(weighted.tolist(), top_k)
```

Trong `db.query_topk`:
```sql
SELECT a.id, a.filename, a.filepath, i.name AS instrument,
       a.pitch, a.dynamics, a.technique,
       1 - (f.embedding <=> %s::vector) AS similarity
FROM features f
JOIN audio_files a ON f.audio_file_id = a.id
JOIN instruments i ON a.instrument_id = i.id
ORDER BY f.embedding <=> %s::vector
LIMIT %s;
```

## 9. Streamlit UI

### Layout
1. **Header:** title + project description.
2. **Sidebar:**
   - File uploader (`.wav`, `.mp3`, `.flac`).
   - Slider top-K (default 5).
   - Nút "Search".
3. **Main area khi có kết quả:**
   - **Section 1 — Query info:** filename, duration, sample rate, audio player.
   - **Section 2 — Kết quả trung gian:** waveform plot, mel-spectrogram, bảng 60 đặc trưng (DataFrame: feature_name | raw | z-score | group).
   - **Section 3 — Top-5 results:** bảng (rank, filename, instrument, pitch, technique, similarity %); cho mỗi kết quả có audio player + spectrogram thu nhỏ.
   - **Section 4 — Compare:** spectrogram side-by-side query vs top-1.

## 10. Đánh giá

### Test 1: 80/20 stratified split
- `train_test_split` với `stratify=instrument`, `random_state=42`.
- Index 80% (≈464 files), query với 20% (≈116 files).
- Metric:
  - **Precision@5** = (số file trong top-5 cùng instrument) / 5, trung bình trên test set.
  - **Top-1 Accuracy** = tỉ lệ file #1 cùng instrument với query.
  - **MRR** = mean(1 / rank của kết quả đúng đầu tiên).
  - **Confusion matrix 7×7** (predicted = instrument của top-1).

### Test 2: Held-out instrument
- Tách hẳn 1 nhạc cụ ra khỏi index (ví dụ banjo) → query bằng file banjo → kỳ vọng top-5 trả về mandolin/Guitar (cùng họ plucked).
- Chạy cho mỗi nhạc cụ → bảng "instrument bị giấu → top-1 nhạc cụ thay thế".

## 11. Cấu trúc thư mục

```
BTL/
├── data/                                  (đã có 580 .wav)
├── src/
│   ├── __init__.py
│   ├── audio_io.py
│   ├── features.py
│   ├── db.py
│   ├── indexer.py
│   ├── search.py
│   ├── evaluate.py
│   └── app.py
├── sql/
│   └── schema.sql
├── tests/
│   ├── test_audio_io.py
│   ├── test_features.py
│   └── test_indexer.py
├── docs/
│   ├── superpowers/specs/                 (design docs)
│   └── report/                            (báo cáo BTL)
├── results/
│   ├── confusion_matrix.png
│   ├── metrics.json
│   └── held_out_results.csv
├── requirements.txt
├── .env.example                           (DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD)
├── .gitignore
└── README.md
```

## 12. Dependencies (requirements.txt)

```
librosa>=0.10
soundfile>=0.12
numpy>=1.24
scipy>=1.11
pandas>=2.0
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
psycopg2-binary>=2.9
pgvector>=0.2
streamlit>=1.30
python-dotenv>=1.0
pytest>=7.4
```

## 13. Error handling — chỉ ở biên hệ thống

- **UI boundary (Streamlit):** validate file extension, kích thước < 50 MB, sample rate hợp lệ → show error message, không crash.
- **Audio decoding:** `try/except` khi `librosa.load` → user-friendly error.
- **DB:** retry 1 lần khi mất kết nối; nếu vẫn fail → throw lên UI hiển thị.
- **Internal code (audio_io ↔ features ↔ search):** không thêm validation thừa; tin tưởng input.

## 14. Phạm vi loại trừ (YAGNI)

- ❌ Không dùng deep learning embeddings (VGGish, OpenL3).
- ❌ Không xây user authentication/login.
- ❌ Không build REST API riêng (Streamlit gọi trực tiếp `search.py`).
- ❌ Không cache feature extraction online (mỗi query tính lại từ đầu — đủ nhanh < 1s).
- ❌ Không hỗ trợ stream audio realtime — chỉ upload file.

## 15. Rủi ro & Giảm thiểu

| Rủi ro | Giảm thiểu |
|---|---|
| File 0.25s pad ra 3s → 92% silence làm méo features | Dùng `librosa.effects.trim` trước khi pad; nếu sau trim còn < 0.5s thì loop audio thay vì pad silence |
| F0 detection fail trên file noise (col-legno) | Wrap trong try/except, fallback = 0; HNR = 0 |
| pgvector ivfflat index cần tối thiểu N rows để cải thiện | Với N=580, dùng `lists=10` (sqrt(N) ≈ 24, làm tròn xuống 10 cho an toàn) |
| Z-score với feature có std=0 | Replace std=0 bằng 1.0, log warning |
| Tempo trên file đơn note vô nghĩa | Chấp nhận, đặt = 0 nếu detect fail |

## 16. Tiêu chí thành công

- Index thành công ≥ 95% file (cho phép vài file lỗi do format đặc biệt).
- Indexing time < 5 phút trên 580 files.
- Query time < 2 giây (preprocess + extract + DB query).
- **Precision@5 ≥ 0.70** trên test set.
- **Top-1 Accuracy ≥ 0.75**.
- Held-out test: top-1 cùng họ (bowed/plucked) ≥ 80% trường hợp.
- Demo Streamlit chạy được trên máy giáo viên với `streamlit run`.
