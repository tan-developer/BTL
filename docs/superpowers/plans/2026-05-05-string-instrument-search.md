# String Instrument Audio Search — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây dựng hệ thống tìm kiếm tiếng nhạc cụ bộ dây trả về top-5 file giống nhất cho 1 file query mới.

**Architecture:** Pipeline 2 giai đoạn — offline indexer (scan 580 .wav → trích 60 đặc trưng → z-score + weight → lưu vào PostgreSQL+pgvector); online search (query → cùng pipeline → cosine similarity top-K via SQL). Streamlit UI cho upload + hiển thị kết quả trung gian + audio player top-5.

**Tech Stack:** Python 3.10+, librosa, scikit-learn, PostgreSQL 14+ với extension `pgvector`, Streamlit, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-05-05-string-instrument-search-design.md`

---

## File Structure

**Create:**

| Path | Trách nhiệm |
|---|---|
| `.gitignore` | Bỏ qua venv, __pycache__, .env, results/* |
| `.env.example` | Template DB credentials |
| `requirements.txt` | Dependencies |
| `README.md` | Setup + run instructions |
| `sql/schema.sql` | DDL: instruments, audio_files, features, feature_stats |
| `src/__init__.py` | Empty marker |
| `src/audio_io.py` | `preprocess(path) -> np.ndarray` (mono 22050Hz, 3s) |
| `src/features.py` | `extract(audio) -> dict[str, float]`; constants `FEATURE_ORDER`, `FEATURE_GROUPS`, `GROUP_WEIGHTS` |
| `src/filename_parser.py` | `parse(filename) -> dict` từ tên file Philharmonia |
| `src/db.py` | `get_conn()`, `init_schema()`, `insert_*`, `query_topk()`, `load_stats()`, `save_stats()` |
| `src/indexer.py` | Pipeline offline: scan data → extract → fit zscore → bulk insert |
| `src/search.py` | `search(path, k) -> list[Result]` (online) |
| `src/evaluate.py` | `evaluate()`, `held_out_test()` |
| `src/app.py` | Streamlit UI |
| `tests/__init__.py` | Empty marker |
| `tests/conftest.py` | Pytest fixtures (sample audio path, tmp DB) |
| `tests/test_audio_io.py` | |
| `tests/test_features.py` | |
| `tests/test_filename_parser.py` | |
| `tests/test_db.py` | |
| `tests/test_search.py` | |

**Already exists:** `data/` (580 .wav files).

---

## Task 1: Project Bootstrap

**Files:**
- Create: `.gitignore`, `.env.example`, `requirements.txt`, `README.md`
- Create: `src/__init__.py`, `tests/__init__.py`
- Create directories: `src/`, `tests/`, `sql/`, `results/`

- [ ] **Step 1: Init git repo**

```bash
cd /Users/TanPN/Documents/BTL
git init
git add docs/
git commit -m "chore: add design spec and plan"
```

- [ ] **Step 2: Create directory structure**

```bash
mkdir -p src tests sql results
touch src/__init__.py tests/__init__.py
```

- [ ] **Step 3: Write `.gitignore`**

```
__pycache__/
*.pyc
*.pyo
.venv/
venv/
.env
.DS_Store
results/*.png
results/*.csv
results/*.json
*.zip
.pytest_cache/
.streamlit/
```

- [ ] **Step 4: Write `.env.example`**

```
DB_HOST=localhost
DB_PORT=5432
DB_NAME=btl_audio
DB_USER=postgres
DB_PASSWORD=postgres
DATA_DIR=./data
SAMPLE_RATE=22050
TARGET_DURATION_SEC=3.0
```

- [ ] **Step 5: Write `requirements.txt`**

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

- [ ] **Step 6: Write `README.md`**

```markdown
# BTL CSDLDPT — String Instrument Audio Search

Hệ thống tìm kiếm tiếng nhạc cụ bộ dây dựa trên độ tương đồng âm thanh.

## Setup

### 1. Python env

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. PostgreSQL + pgvector

Yêu cầu PostgreSQL 14+. Cài pgvector:

**macOS (Homebrew):**
```bash
brew install postgresql@14
brew install pgvector
brew services start postgresql@14
```

Tạo database:
```bash
createdb btl_audio
psql btl_audio -c "CREATE EXTENSION vector;"
```

### 3. Cấu hình

```bash
cp .env.example .env
# Sửa .env với credentials của bạn
```

### 4. Khởi tạo schema và index dataset

```bash
psql btl_audio -f sql/schema.sql
python -m src.indexer
```

### 5. Chạy demo

```bash
streamlit run src/app.py
```

### 6. Đánh giá

```bash
python -m src.evaluate
```

## Cấu trúc

- `src/` — source code modules
- `tests/` — pytest tests
- `sql/schema.sql` — DDL PostgreSQL
- `data/` — 580 file .wav nhạc cụ bộ dây
- `docs/superpowers/specs/` — design spec
- `docs/superpowers/plans/` — implementation plan
- `results/` — confusion matrix, metrics
```

- [ ] **Step 7: Install dependencies**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Expected: install thành công, không lỗi.

- [ ] **Step 8: Commit**

```bash
git add .gitignore .env.example requirements.txt README.md src/__init__.py tests/__init__.py
git commit -m "chore: bootstrap project structure"
```

---

## Task 2: SQL Schema

**Files:**
- Create: `sql/schema.sql`

- [ ] **Step 1: Write `sql/schema.sql`**

```sql
-- Extension cho vector similarity
CREATE EXTENSION IF NOT EXISTS vector;

-- Drop tables nếu tồn tại (cho phép re-init)
DROP TABLE IF EXISTS features CASCADE;
DROP TABLE IF EXISTS audio_files CASCADE;
DROP TABLE IF EXISTS instruments CASCADE;
DROP TABLE IF EXISTS feature_stats CASCADE;

-- Bảng nhạc cụ
CREATE TABLE instruments (
    id SERIAL PRIMARY KEY,
    name VARCHAR(50) UNIQUE NOT NULL,
    family VARCHAR(20) NOT NULL,
    description TEXT
);

-- Seed 7 nhạc cụ
INSERT INTO instruments (name, family, description) VALUES
    ('violin',      'bowed',   'Đàn violin (vĩ cầm)'),
    ('viola',       'bowed',   'Đàn viola (vĩ cầm trung)'),
    ('cello',       'bowed',   'Đàn cello (vĩ cầm trầm)'),
    ('Double Bass', 'bowed',   'Đàn contrabass'),
    ('Guitar',      'plucked', 'Đàn guitar cổ điển'),
    ('mandolin',    'plucked', 'Đàn mandolin'),
    ('banjo',       'plucked', 'Đàn banjo');

-- Bảng metadata file
CREATE TABLE audio_files (
    id SERIAL PRIMARY KEY,
    instrument_id INT REFERENCES instruments(id),
    filename VARCHAR(255) NOT NULL,
    filepath TEXT NOT NULL,
    pitch VARCHAR(20),
    duration_label VARCHAR(20),
    dynamics VARCHAR(30),
    technique VARCHAR(80),
    duration_sec FLOAT,
    sample_rate INT,
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX audio_files_instrument_idx ON audio_files(instrument_id);

-- Bảng đặc trưng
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

    -- Vector embedding (z-score + weighted)
    embedding vector(60) NOT NULL
);

CREATE INDEX features_embedding_idx ON features
    USING ivfflat (embedding vector_cosine_ops) WITH (lists = 10);

-- Bảng thống kê đặc trưng (μ, σ, group, weight)
CREATE TABLE feature_stats (
    feature_name VARCHAR(50) PRIMARY KEY,
    feature_index INT NOT NULL,
    mean_value FLOAT NOT NULL,
    std_value FLOAT NOT NULL,
    group_name VARCHAR(20) NOT NULL,
    group_weight FLOAT NOT NULL
);

CREATE INDEX feature_stats_index_idx ON feature_stats(feature_index);
```

- [ ] **Step 2: Tạo database và load schema**

```bash
createdb btl_audio
psql btl_audio -f sql/schema.sql
```

Expected: thấy `CREATE EXTENSION`, `CREATE TABLE` × 4, `INSERT 0 7`, `CREATE INDEX` × 3.

- [ ] **Step 3: Verify schema**

```bash
psql btl_audio -c "\dt"
psql btl_audio -c "SELECT * FROM instruments;"
```

Expected: 4 tables (instruments, audio_files, features, feature_stats); 7 rows trong instruments.

- [ ] **Step 4: Commit**

```bash
git add sql/schema.sql
git commit -m "feat: add PostgreSQL schema with pgvector"
```

---

## Task 3: Audio I/O Module (TDD)

**Files:**
- Create: `src/audio_io.py`
- Create: `tests/conftest.py`
- Create: `tests/test_audio_io.py`

- [ ] **Step 1: Write `tests/conftest.py`**

```python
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
```

- [ ] **Step 2: Write `tests/test_audio_io.py` — failing tests**

```python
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
```

- [ ] **Step 3: Run tests — verify FAIL**

```bash
source .venv/bin/activate
pytest tests/test_audio_io.py -v
```

Expected: FAIL với "ModuleNotFoundError: No module named 'src.audio_io'".

- [ ] **Step 4: Write `src/audio_io.py`**

```python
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
        # Toàn silence → trả về zeros
        return np.zeros(TARGET_SAMPLES, dtype=np.float32)

    peak = np.abs(audio).max()
    if peak > 1e-8:
        audio = audio * (PEAK_TARGET / peak)

    if audio.shape[0] >= TARGET_SAMPLES:
        # Cắt phần giữa
        start = (audio.shape[0] - TARGET_SAMPLES) // 2
        audio = audio[start : start + TARGET_SAMPLES]
    else:
        # Pad: nếu audio quá ngắn (< 0.5s sau trim), loop để giữ nội dung
        if audio.shape[0] < SAMPLE_RATE // 2:
            n_repeats = (TARGET_SAMPLES // audio.shape[0]) + 1
            audio = np.tile(audio, n_repeats)[:TARGET_SAMPLES]
        else:
            pad_total = TARGET_SAMPLES - audio.shape[0]
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            audio = np.pad(audio, (pad_left, pad_right), mode="constant")

    return audio.astype(np.float32)
```

- [ ] **Step 5: Run tests — verify PASS**

```bash
pytest tests/test_audio_io.py -v
```

Expected: 5 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/audio_io.py tests/conftest.py tests/test_audio_io.py
git commit -m "feat: audio preprocessing module"
```

---

## Task 4: Filename Parser (TDD)

**Files:**
- Create: `src/filename_parser.py`
- Create: `tests/test_filename_parser.py`

- [ ] **Step 1: Write `tests/test_filename_parser.py`**

```python
from src.filename_parser import parse

def test_parse_cello_simple():
    result = parse("cello_A5_05_mezzo-piano_arco-normal.wav")
    assert result == {
        "instrument": "cello",
        "pitch": "A5",
        "duration_label": "05",
        "dynamics": "mezzo-piano",
        "technique": "arco-normal",
    }

def test_parse_phrase():
    result = parse("cello_A4_phrase_mezzo-forte_arco-legato.wav")
    assert result["duration_label"] == "phrase"
    assert result["technique"] == "arco-legato"

def test_parse_double_bass():
    """Double Bass có space trong tên thư mục, nhưng filename dùng underscore."""
    result = parse("Double Bass_E2_05_forte_arco-normal.wav")
    assert result["instrument"] == "Double Bass"

def test_parse_guitar():
    result = parse("Guitar_C4_very-long_forte_normal.wav")
    assert result["instrument"] == "Guitar"
    assert result["pitch"] == "C4"

def test_parse_with_path():
    result = parse("/path/to/violin/violin_G3_1_pianissimo_arco-normal.wav")
    assert result["instrument"] == "violin"
    assert result["pitch"] == "G3"
```

- [ ] **Step 2: Run tests — verify FAIL**

```bash
pytest tests/test_filename_parser.py -v
```

Expected: FAIL với ModuleNotFoundError.

- [ ] **Step 3: Write `src/filename_parser.py`**

```python
"""Parse Philharmonia-style audio filename.

Format: <instrument>_<pitch>_<duration>_<dynamics>_<technique>.wav
Note: 'Double Bass' chứa space → cần xử lý tách 5 phần từ phải sang trái.
"""
import os


def parse(filename: str) -> dict:
    """Parse filename hoặc path. Trả về dict với 5 keys."""
    basename = os.path.basename(filename)
    name = os.path.splitext(basename)[0]

    parts = name.rsplit("_", 4)
    if len(parts) != 5:
        raise ValueError(f"Filename không đúng format Philharmonia: {basename}")

    instrument, pitch, duration_label, dynamics, technique = parts
    return {
        "instrument": instrument,
        "pitch": pitch,
        "duration_label": duration_label,
        "dynamics": dynamics,
        "technique": technique,
    }
```

- [ ] **Step 4: Run tests — verify PASS**

```bash
pytest tests/test_filename_parser.py -v
```

Expected: 5 PASS.

- [ ] **Step 5: Commit**

```bash
git add src/filename_parser.py tests/test_filename_parser.py
git commit -m "feat: parse Philharmonia filename convention"
```

---

## Task 5: Feature Extraction — Constants & Skeleton

**Files:**
- Create: `src/features.py` (skeleton + constants)
- Create: `tests/test_features.py`

- [ ] **Step 1: Write `src/features.py` — chỉ constants và skeleton**

```python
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
    raise NotImplementedError("Implement in next tasks")
```

- [ ] **Step 2: Write tests cho constants**

```python
# tests/test_features.py
import numpy as np
import pytest
from src import features
from src.audio_io import preprocess

def test_feature_order_has_60_elements():
    assert len(features.FEATURE_ORDER) == 60

def test_feature_order_no_duplicates():
    assert len(set(features.FEATURE_ORDER)) == 60

def test_groups_partition_features():
    all_grouped = (
        features.TIMBRE_FEATURES
        | features.HARMONY_FEATURES
        | features.DYNAMICS_FEATURES
    )
    assert all_grouped == set(features.FEATURE_ORDER)
    assert features.TIMBRE_FEATURES.isdisjoint(features.HARMONY_FEATURES)
    assert features.TIMBRE_FEATURES.isdisjoint(features.DYNAMICS_FEATURES)
    assert features.HARMONY_FEATURES.isdisjoint(features.DYNAMICS_FEATURES)

def test_group_weights_sum_to_one():
    total = sum(features.GROUP_WEIGHTS.values())
    assert abs(total - 1.0) < 1e-6

def test_group_sizes():
    assert len(features.TIMBRE_FEATURES) == 36
    assert len(features.HARMONY_FEATURES) == 16
    assert len(features.DYNAMICS_FEATURES) == 8
```

- [ ] **Step 3: Run — verify PASS**

```bash
pytest tests/test_features.py -v
```

Expected: 5 PASS.

- [ ] **Step 4: Commit**

```bash
git add src/features.py tests/test_features.py
git commit -m "feat: feature extraction skeleton with constants"
```

---

## Task 6: Feature Extraction — Implementation

**Files:**
- Modify: `src/features.py` (implement `extract`)
- Modify: `tests/test_features.py` (add extraction tests)

- [ ] **Step 1: Add tests cho `extract()`**

Append vào `tests/test_features.py`:

```python
@pytest.fixture
def violin_audio(sample_violin):
    return preprocess(str(sample_violin))

def test_extract_returns_60_keys(violin_audio):
    result = features.extract(violin_audio)
    assert len(result) == 60
    assert set(result.keys()) == set(features.FEATURE_ORDER)

def test_extract_all_finite(violin_audio):
    result = features.extract(violin_audio)
    for name, value in result.items():
        assert np.isfinite(value), f"{name} = {value} không finite"

def test_extract_rms_positive(violin_audio):
    result = features.extract(violin_audio)
    assert result["rms_mean"] > 0

def test_extract_centroid_in_audio_range(violin_audio):
    result = features.extract(violin_audio)
    # Centroid phải trong khoảng 0..Nyquist
    assert 0 < result["spectral_centroid_mean"] < 11025

def test_extract_zcr_in_unit_range(violin_audio):
    result = features.extract(violin_audio)
    assert 0 <= result["zcr_mean"] <= 1

def test_extract_consistent_across_calls(violin_audio):
    """Cùng input → cùng output."""
    r1 = features.extract(violin_audio)
    r2 = features.extract(violin_audio)
    for name in features.FEATURE_ORDER:
        assert r1[name] == r2[name]
```

- [ ] **Step 2: Run — verify FAIL**

```bash
pytest tests/test_features.py -v
```

Expected: 6 mới FAIL với NotImplementedError.

- [ ] **Step 3: Implement `extract()` trong `src/features.py`**

Replace `def extract(...): raise NotImplementedError(...)` bằng:

```python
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

    # Attack: từ điểm trước peak gần nhất có biên độ < 10% peak
    threshold_attack_lo = 0.1 * peak
    pre = envelope[:peak_idx]
    if pre.size == 0:
        attack_time = 0.0
    else:
        below = np.where(pre < threshold_attack_lo)[0]
        start = below[-1] if below.size > 0 else 0
        attack_time = (peak_idx - start) / sr

    # Decay: từ peak đến điểm sau peak đầu tiên có biên độ < 50% peak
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
        # Frame-wise energy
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
    # contrast shape (7, T) — lấy mean cross-band rồi mean/std cross-time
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
        # Loại NaN/0 trước khi tính stat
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
```

- [ ] **Step 4: Run tests — verify PASS**

```bash
pytest tests/test_features.py -v
```

Expected: 11 PASS.

- [ ] **Step 5: Smoke test trên 3 nhạc cụ**

```bash
python -c "
from pathlib import Path
from src.audio_io import preprocess
from src.features import extract, FEATURE_ORDER
data = Path('data')
for inst in ['violin', 'cello', 'Guitar']:
    f = sorted((data / inst).glob('*.wav'))[0]
    audio = preprocess(str(f))
    feats = extract(audio)
    print(f'{inst:15s} centroid={feats[\"spectral_centroid_mean\"]:8.1f}Hz  f0={feats[\"f0_mean\"]:7.1f}Hz  rms={feats[\"rms_mean\"]:.4f}')
"
```

Expected: 3 dòng với centroid, f0, rms hợp lý (violin centroid > cello > Guitar; f0 phù hợp với pitch trong tên file).

- [ ] **Step 6: Commit**

```bash
git add src/features.py tests/test_features.py
git commit -m "feat: extract 60 audio features in 3 groups"
```

---

## Task 7: Database Module

**Files:**
- Create: `src/db.py`
- Create: `tests/test_db.py`

- [ ] **Step 1: Write `src/db.py`**

```python
"""PostgreSQL connection và CRUD operations."""
import os
import json
from contextlib import contextmanager
import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv

load_dotenv()


def get_conn():
    conn = psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME", "btl_audio"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD", "postgres"),
    )
    register_vector(conn)
    return conn


@contextmanager
def connection():
    conn = get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def truncate_data():
    """Xoá toàn bộ audio_files, features, feature_stats để re-index."""
    with connection() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE features, audio_files, feature_stats RESTART IDENTITY CASCADE;")


def get_instrument_id(name: str) -> int:
    with connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT id FROM instruments WHERE name = %s", (name,))
        row = cur.fetchone()
        if not row:
            raise ValueError(f"Instrument '{name}' không tồn tại trong DB")
        return row[0]


def insert_audio_file(meta: dict) -> int:
    """meta = {instrument_id, filename, filepath, pitch, duration_label, dynamics, technique, duration_sec, sample_rate}"""
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO audio_files
                (instrument_id, filename, filepath, pitch, duration_label,
                 dynamics, technique, duration_sec, sample_rate)
            VALUES (%(instrument_id)s, %(filename)s, %(filepath)s, %(pitch)s,
                    %(duration_label)s, %(dynamics)s, %(technique)s,
                    %(duration_sec)s, %(sample_rate)s)
            RETURNING id
            """,
            meta,
        )
        return cur.fetchone()[0]


def insert_features(audio_file_id: int, features_dict: dict, feature_order: list[str], embedding: np.ndarray):
    """Insert 60 features + embedding vector(60) cho 1 audio file."""
    cols = ["audio_file_id"] + feature_order + ["embedding"]
    placeholders = ", ".join(["%s"] * len(cols))
    values = [audio_file_id] + [features_dict[k] for k in feature_order] + [embedding]
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            f"INSERT INTO features ({', '.join(cols)}) VALUES ({placeholders})",
            values,
        )


def save_stats(stats: list[dict]):
    """stats = [{feature_name, feature_index, mean_value, std_value, group_name, group_weight}]"""
    with connection() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE feature_stats;")
        execute_values(
            cur,
            """
            INSERT INTO feature_stats
                (feature_name, feature_index, mean_value, std_value, group_name, group_weight)
            VALUES %s
            """,
            [
                (s["feature_name"], s["feature_index"], s["mean_value"],
                 s["std_value"], s["group_name"], s["group_weight"])
                for s in stats
            ],
        )


def load_stats() -> dict:
    """Load μ, σ, weight cho 60 features. Trả về dict với arrays:
        {names, means, stds, weights, index_map}"""
    with connection() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("""
            SELECT feature_name, feature_index, mean_value, std_value, group_name, group_weight
            FROM feature_stats
            ORDER BY feature_index
        """)
        rows = cur.fetchall()
    if len(rows) != 60:
        raise RuntimeError(f"Cần 60 feature_stats rows, hiện có {len(rows)}. Hãy chạy indexer.")
    names = [r["feature_name"] for r in rows]
    means = np.array([r["mean_value"] for r in rows])
    stds = np.array([r["std_value"] for r in rows])
    weights = np.array([r["group_weight"] for r in rows])
    index_map = {name: i for i, name in enumerate(names)}
    groups = {r["feature_name"]: r["group_name"] for r in rows}
    return {
        "names": names,
        "means": means,
        "stds": stds,
        "weights": weights,
        "index_map": index_map,
        "groups": groups,
    }


def query_topk(embedding: np.ndarray, top_k: int = 5) -> list[dict]:
    """Cosine similarity query qua pgvector. Trả về list dict đã xếp hạng."""
    with connection() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            """
            SELECT a.id, a.filename, a.filepath, i.name AS instrument,
                   a.pitch, a.dynamics, a.technique, a.duration_sec,
                   1 - (f.embedding <=> %s::vector) AS similarity
            FROM features f
            JOIN audio_files a ON f.audio_file_id = a.id
            JOIN instruments i ON a.instrument_id = i.id
            ORDER BY f.embedding <=> %s::vector
            LIMIT %s
            """,
            (embedding.tolist(), embedding.tolist(), top_k),
        )
        return list(cur.fetchall())
```

- [ ] **Step 2: Write `tests/test_db.py`**

```python
import numpy as np
import pytest
from src import db

@pytest.fixture(autouse=True)
def reset_db():
    """Truncate trước mỗi test để cô lập."""
    db.truncate_data()
    yield
    db.truncate_data()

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

    feature_order = ["mfcc_1_mean"] * 60  # placeholder; real test uses real order
    # Simplified: use 60 distinct names
    feature_order = [f"feat_{i}" for i in range(60)]
    feats = {f"feat_{i}": float(i) for i in range(60)}
    embedding = np.array([float(i) for i in range(60)], dtype=np.float32)

    # Để test này hoạt động, tạm thời bỏ qua — feature_order phải khớp DB columns thật.
    # Ta sẽ dùng feature_order thật từ src.features
    from src.features import FEATURE_ORDER
    feats = {name: float(i) for i, name in enumerate(FEATURE_ORDER)}
    embedding = np.array([float(i) for i in range(60)], dtype=np.float32)
    db.insert_features(af_id, feats, FEATURE_ORDER, embedding)

    results = db.query_topk(embedding, top_k=1)
    assert len(results) == 1
    assert results[0]["filename"] == "test.wav"
    assert results[0]["similarity"] > 0.99

def test_save_and_load_stats():
    from src.features import FEATURE_ORDER, FEATURE_GROUPS, GROUP_WEIGHTS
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
    assert loaded["names"] == FEATURE_ORDER
    assert loaded["index_map"]["mfcc_1_mean"] == 0
```

- [ ] **Step 3: Run tests — verify PASS**

```bash
pytest tests/test_db.py -v
```

Expected: 4 PASS. Yêu cầu: PostgreSQL đang chạy, schema đã load.

- [ ] **Step 4: Commit**

```bash
git add src/db.py tests/test_db.py
git commit -m "feat: PostgreSQL+pgvector data access layer"
```

---

## Task 8: Indexer (Offline Pipeline)

**Files:**
- Create: `src/indexer.py`

- [ ] **Step 1: Write `src/indexer.py`**

```python
"""Pipeline offline: scan data/ → preprocess → extract features →
fit z-score → build embedding → bulk insert vào PostgreSQL."""
import os
import sys
import time
from pathlib import Path
import numpy as np
from dotenv import load_dotenv

from src import audio_io, features, db
from src.filename_parser import parse

load_dotenv()
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))


def collect_files() -> list[Path]:
    return sorted(DATA_DIR.rglob("*.wav"))


def extract_one(path: Path) -> tuple[dict, dict]:
    """Trả về (raw_features, file_metadata)."""
    audio = audio_io.preprocess(str(path))
    raw = features.extract(audio)
    meta = parse(path.name)
    duration_sec = audio.size / audio_io.SAMPLE_RATE
    return raw, {**meta, "filepath": str(path), "filename": path.name,
                 "duration_sec": duration_sec, "sample_rate": audio_io.SAMPLE_RATE}


def fit_zscore(raw_list: list[dict]) -> dict:
    """Tính μ, σ cho mỗi feature trên toàn dataset."""
    matrix = np.array([[r[name] for name in features.FEATURE_ORDER] for r in raw_list])
    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0)
    stds[stds < 1e-8] = 1.0  # tránh chia 0
    return {"means": means, "stds": stds}


def build_embedding(raw: dict, stats: dict) -> np.ndarray:
    """z-score → nhân group_weight."""
    vec = np.array([raw[name] for name in features.FEATURE_ORDER], dtype=np.float32)
    z = (vec - stats["means"]) / stats["stds"]
    weights = np.array(
        [features.GROUP_WEIGHTS[features.FEATURE_GROUPS[name]] for name in features.FEATURE_ORDER],
        dtype=np.float32,
    )
    return (z * weights).astype(np.float32)


def run():
    print("=" * 60)
    print("BTL Indexer — bắt đầu")
    print("=" * 60)
    t0 = time.time()

    db.truncate_data()
    paths = collect_files()
    print(f"Tìm thấy {len(paths)} file .wav")

    raw_list = []
    meta_list = []
    failed = []
    for i, p in enumerate(paths, 1):
        try:
            raw, meta = extract_one(p)
            raw_list.append(raw)
            meta_list.append(meta)
            if i % 50 == 0:
                print(f"  Trích xuất {i}/{len(paths)}")
        except Exception as e:
            failed.append((p.name, str(e)))
            print(f"  ✗ {p.name}: {e}", file=sys.stderr)

    print(f"\nTrích xuất thành công: {len(raw_list)}/{len(paths)}")
    if failed:
        print(f"Lỗi: {len(failed)} file")

    print("\nFitting z-score statistics...")
    stats = fit_zscore(raw_list)

    print("Saving feature_stats...")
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

    print("Inserting audio_files + features...")
    for i, (raw, meta) in enumerate(zip(raw_list, meta_list), 1):
        try:
            inst_id = db.get_instrument_id(meta["instrument"])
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
            embedding = build_embedding(raw, stats)
            db.insert_features(af_id, raw, features.FEATURE_ORDER, embedding)
            if i % 50 == 0:
                print(f"  Inserted {i}/{len(raw_list)}")
        except Exception as e:
            print(f"  ✗ Insert {meta['filename']}: {e}", file=sys.stderr)
            failed.append((meta["filename"], str(e)))

    elapsed = time.time() - t0
    print(f"\n✓ Indexing hoàn tất trong {elapsed:.1f}s")
    print(f"  Successful: {len(raw_list) - sum(1 for f in failed if f[0] in {m['filename'] for m in meta_list})}")
    print(f"  Failed: {len(failed)}")


if __name__ == "__main__":
    run()
```

- [ ] **Step 2: Run indexer trên dataset thật**

```bash
source .venv/bin/activate
python -m src.indexer
```

Expected output:
```
Tìm thấy 580 file .wav
  Trích xuất 50/580
  ...
Trích xuất thành công: ≥570/580
Fitting z-score statistics...
Saving feature_stats...
Inserting audio_files + features...
  ...
✓ Indexing hoàn tất trong <300s
```

- [ ] **Step 3: Verify trong DB**

```bash
psql btl_audio -c "SELECT i.name, COUNT(*) FROM audio_files a JOIN instruments i ON a.instrument_id = i.id GROUP BY i.name ORDER BY i.name;"
psql btl_audio -c "SELECT COUNT(*) FROM features;"
psql btl_audio -c "SELECT COUNT(*) FROM feature_stats;"
```

Expected: 7 rows trong instruments groupby (mỗi nhạc cụ ~60-100), features ≈ audio_files count, feature_stats = 60.

- [ ] **Step 4: Commit**

```bash
git add src/indexer.py
git commit -m "feat: offline indexing pipeline"
```

---

## Task 9: Search (Online Pipeline)

**Files:**
- Create: `src/search.py`
- Create: `tests/test_search.py`

- [ ] **Step 1: Write `src/search.py`**

```python
"""Pipeline online: file query → preprocess → extract → z-score+weight → top-K từ DB."""
import numpy as np
from src import audio_io, features, db


def _build_query_embedding(audio: np.ndarray, stats: dict) -> tuple[np.ndarray, dict, np.ndarray]:
    """Trả về (embedding, raw_features, z_vector) — z_vector trước khi weight để debug."""
    raw = features.extract(audio)
    vec = np.array([raw[name] for name in features.FEATURE_ORDER], dtype=np.float32)
    z = (vec - stats["means"]) / stats["stds"]
    weights = np.array(
        [features.GROUP_WEIGHTS[stats["groups"][name]] for name in features.FEATURE_ORDER],
        dtype=np.float32,
    )
    embedding = (z * weights).astype(np.float32)
    return embedding, raw, z


def search(query_path: str, top_k: int = 5) -> dict:
    """Trả về dict {results, raw_features, z_vector, embedding} cho UI hiển thị."""
    audio = audio_io.preprocess(query_path)
    stats = db.load_stats()
    embedding, raw, z = _build_query_embedding(audio, stats)
    results = db.query_topk(embedding, top_k=top_k)
    return {
        "audio": audio,
        "results": results,
        "raw_features": raw,
        "z_vector": z,
        "embedding": embedding,
        "feature_order": features.FEATURE_ORDER,
        "feature_groups": features.FEATURE_GROUPS,
    }
```

- [ ] **Step 2: Write `tests/test_search.py`**

```python
from pathlib import Path
import pytest
from src import search


def test_search_returns_top5(sample_violin):
    out = search.search(str(sample_violin), top_k=5)
    assert len(out["results"]) == 5
    assert "similarity" in out["results"][0]


def test_search_top1_is_self_or_same_instrument(sample_violin):
    """Vì violin đã có trong DB, top-1 phải là chính file đó hoặc cùng instrument."""
    out = search.search(str(sample_violin), top_k=1)
    top1 = out["results"][0]
    # Self-match similarity ~1.0
    assert top1["similarity"] > 0.95 or top1["instrument"] == "violin"


def test_search_returns_raw_and_z_vector(sample_cello):
    out = search.search(str(sample_cello), top_k=3)
    assert len(out["raw_features"]) == 60
    assert len(out["z_vector"]) == 60


def test_search_decreasing_similarity(sample_violin):
    out = search.search(str(sample_violin), top_k=5)
    sims = [r["similarity"] for r in out["results"]]
    assert all(sims[i] >= sims[i + 1] for i in range(len(sims) - 1))
```

- [ ] **Step 3: Run tests — verify PASS**

```bash
pytest tests/test_search.py -v
```

Expected: 4 PASS. Yêu cầu indexer đã chạy xong.

- [ ] **Step 4: Smoke test CLI**

```bash
python -c "
from src.search import search
import sys
out = search('data/violin/' + __import__('os').listdir('data/violin')[0], top_k=5)
for i, r in enumerate(out['results'], 1):
    print(f'{i}. {r[\"instrument\"]:12s} {r[\"filename\"]:50s} sim={r[\"similarity\"]:.4f}')
"
```

Expected: 5 dòng, top-1 sim ≈ 1.0, các kết quả tiếp theo cùng instrument hoặc cùng họ.

- [ ] **Step 5: Commit**

```bash
git add src/search.py tests/test_search.py
git commit -m "feat: online search pipeline with intermediate results"
```

---

## Task 10: Evaluation Module

**Files:**
- Create: `src/evaluate.py`

- [ ] **Step 1: Write `src/evaluate.py`**

```python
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


def collect_all():
    """Trả về list[(path, instrument)]."""
    items = []
    for p in indexer.collect_files():
        try:
            inst = parse(p.name)["instrument"]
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
        inst_id = db.get_instrument_id(meta["instrument"])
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
        db.insert_features(af_id, raw, features.FEATURE_ORDER, embedding)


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
        # Precision@K
        p_at_k_sum += sum(1 for inst in ranked[:k] if inst == true_inst) / k
        # Top-1
        if ranked[0] == true_inst:
            top1_correct += 1
        # MRR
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
            df.loc[true_inst, pred_inst] = count
    plt.figure(figsize=(9, 7))
    sns.heatmap(df, annot=True, fmt="d", cmap="Blues", cbar=True)
    plt.title("Confusion Matrix (true → top-1 predicted)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def held_out_test():
    """Cho mỗi nhạc cụ: tách hẳn ra → query bằng file của nó → xem top-5 trả về gì."""
    items = collect_all()
    rows = []
    for held in INSTRUMENTS:
        train = [(p, l) for p, l in items if l != held]
        test = [(p, l) for p, l in items if l == held]
        if not test:
            continue
        train_paths = [p for p, _ in train]
        train_labels = [l for _, l in train]
        index_subset(train_paths, train_labels)

        # Query với 5 file của held instrument
        sample_test = test[:5]
        for tpath, _ in sample_test:
            ranked = query_one(tpath)
            rows.append({
                "held_out": held,
                "query_file": tpath.name,
                "top1": ranked[0],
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
    print(f"Confusion matrix saved → {RESULTS_DIR/'confusion_matrix.png'}")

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
```

- [ ] **Step 2: Run evaluation**

```bash
python -m src.evaluate
```

Expected:
- Train ≈ 464, Test ≈ 116
- precision_at_5 ≥ 0.70, top1_accuracy ≥ 0.75, mrr ≥ 0.80
- Confusion matrix file `results/confusion_matrix.png` được tạo
- `results/metrics.json`, `results/held_out_results.csv` được tạo
- Cuối cùng re-index toàn bộ 580 file để demo

- [ ] **Step 3: Inspect results**

```bash
cat results/metrics.json
ls -la results/
```

- [ ] **Step 4: Commit**

```bash
git add src/evaluate.py results/.gitkeep
touch results/.gitkeep
git add results/.gitkeep
git commit -m "feat: evaluation with P@5, top-1, MRR, confusion matrix, held-out test"
```

---

## Task 11: Streamlit UI

**Files:**
- Create: `src/app.py`

- [ ] **Step 1: Write `src/app.py`**

```python
"""Streamlit UI cho hệ thống tìm kiếm tiếng nhạc cụ bộ dây."""
import io
import tempfile
from pathlib import Path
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

# Sidebar
with st.sidebar:
    st.header("Cấu hình")
    uploaded = st.file_uploader("File âm thanh", type=["wav", "mp3", "flac", "ogg"])
    top_k = st.slider("Top-K", min_value=1, max_value=10, value=5)
    run = st.button("🔍 Search", type="primary", use_container_width=True)

if not run or uploaded is None:
    st.info("Upload file ở sidebar và bấm Search để bắt đầu.")
    st.stop()

# Save upload tạm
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

# Search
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

st.subheader(f"3.1 Audio player cho từng kết quả")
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
    for ax, a, title in [(axes[0], audio, "Query"), (axes[1], top1_audio, f"Top-1: {top1['instrument']}")]:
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
```

- [ ] **Step 2: Run UI**

```bash
streamlit run src/app.py
```

Expected: browser tự mở `http://localhost:8501`. Upload 1 file `.wav` từ `data/violin/` → bấm Search → thấy 4 sections (query info, kết quả trung gian, top-5, so sánh).

- [ ] **Step 3: Test với file ngoài dataset**

Nếu có file âm thanh khác (ví dụ ghi âm chính bạn chơi guitar) → upload → kiểm tra top-5 trả về có hợp lý (Guitar/mandolin/banjo nếu là gảy).

- [ ] **Step 4: Commit**

```bash
git add src/app.py
git commit -m "feat: Streamlit UI with intermediate results and top-K player"
```

---

## Task 12: Báo cáo & Final Polish

**Files:**
- Create: `docs/report/baocao.md` (báo cáo BTL)

- [ ] **Step 1: Verify toàn hệ thống chạy được**

```bash
# Re-index toàn bộ
python -m src.indexer

# Smoke test search
python -c "
from src.search import search
import os
sample = 'data/violin/' + os.listdir('data/violin')[0]
out = search(sample, top_k=5)
print('Top-5:')
for i, r in enumerate(out['results'], 1):
    print(f'  {i}. {r[\"instrument\"]:12s} {r[\"filename\"][:60]:60s} sim={r[\"similarity\"]:.4f}')
"

# UI
streamlit run src/app.py
# Mở browser, test với 2-3 file khác nhau
```

- [ ] **Step 2: Run full evaluation và lưu kết quả**

```bash
python -m src.evaluate
ls -la results/
```

Verify tồn tại: `confusion_matrix.png`, `metrics.json`, `held_out_results.csv`.

- [ ] **Step 3: Tạo `docs/report/baocao.md`** (template báo cáo BTL)

```markdown
# Báo cáo BTL CSDLDPT — Hệ thống tìm kiếm tiếng nhạc cụ bộ dây

## 1. Mô tả bài toán
[Tham khảo spec: docs/superpowers/specs/2026-05-05-string-instrument-search-design.md]

## 2. Dataset
- 580 file `.wav`, 7 nhạc cụ bộ dây (violin, viola, cello, Double Bass, Guitar, mandolin, banjo)
- Nguồn: Philharmonia Orchestra Sound Samples
- Tiền xử lý: mono 22050Hz, trim silence, normalize -1dBFS, pad/cut → 3.0s

## 3. Bộ đặc trưng (60 chiều)
[Bảng 3 nhóm — tham khảo Section 5 của spec]

## 4. Thiết kế CSDL
[Tham khảo Section 6 của spec — 4 bảng PostgreSQL + pgvector]

## 5. Cơ chế tìm kiếm
- Z-score chuẩn hoá theo dataset
- Trọng số nhóm: timbre 0.6, harmony 0.25, dynamics 0.15
- Cosine similarity qua pgvector `<=>`
- Top-K từ SQL ORDER BY

## 6. Sơ đồ khối hệ thống
[Tham khảo Section 4 của spec]

## 7. Kết quả đánh giá
- Precision@5: [từ results/metrics.json]
- Top-1 Accuracy: [từ results/metrics.json]
- MRR: [từ results/metrics.json]
- Confusion matrix: ![](../../results/confusion_matrix.png)
- Held-out instrument test: [từ results/held_out_results.csv]

## 8. Demo
- `streamlit run src/app.py`
- Screenshots các sections của UI

## 9. Hạn chế & hướng phát triển
- Chỉ xử lý đơn tấu, chưa xử lý hoà tấu
- Không dùng deep learning embeddings (có thể tăng accuracy)
- Tempo/onset không có ý nghĩa cho note đơn
```

- [ ] **Step 4: Final commit**

```bash
git add docs/report/baocao.md
git commit -m "docs: BTL report template"
```

- [ ] **Step 5: Tạo bản zip nộp bài**

```bash
cd /Users/TanPN/Documents
zip -r BTL_submission.zip BTL/ -x "BTL/.venv/*" "BTL/data/*" "BTL/.git/*" "BTL/__pycache__/*" "BTL/*.zip"
```

---

## Self-Review Checklist (đã thực hiện)

**1. Spec coverage:**
- ✅ §2 Dataset → Task 8 indexer scan
- ✅ §3 Tech stack → Task 1 requirements.txt
- ✅ §4 Architecture → Task 8 (offline) + Task 9 (online)
- ✅ §5 Features 60 dims → Task 5+6
- ✅ §6 DB schema → Task 2
- ✅ §7 Modules → Tasks 3,4,5,6,7,8,9,10,11
- ✅ §8 Search → Task 9
- ✅ §9 UI → Task 11
- ✅ §10 Evaluation → Task 10
- ✅ §11 Project structure → Task 1
- ✅ §12 Dependencies → Task 1
- ✅ §13 Error handling → ở biên (audio_io trim/pad fallback, db retry chưa cần vì single-process, UI try/except)
- ✅ §14 YAGNI → không có deep learning, không REST API
- ✅ §16 Success criteria → Task 10 metric ≥ thresholds

**2. Placeholder scan:** Không có "TBD/TODO/implement later".

**3. Type consistency:**
- `FEATURE_ORDER` (list[str]) — Task 5 định nghĩa, Task 6+7+8+9 dùng nhất quán.
- `extract(audio) -> dict` — Task 5+6 implement, Task 8+9 dùng.
- `search(path, top_k) -> dict` với keys `{audio, results, raw_features, z_vector, embedding, ...}` — Task 9 định nghĩa, Task 11 dùng.
- DB column names khớp giữa schema (Task 2) và `FEATURE_ORDER` (Task 5).
