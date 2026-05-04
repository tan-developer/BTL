# Báo cáo BTL CSDLDPT
# Hệ thống tìm kiếm tiếng nhạc cụ bộ dây

**Môn:** Cơ sở dữ liệu đa phương tiện
**Ngày:** 2026-05-05
**Spec:** [`docs/superpowers/specs/2026-05-05-string-instrument-search-design.md`](../superpowers/specs/2026-05-05-string-instrument-search-design.md)
**Plan:** [`docs/superpowers/plans/2026-05-05-string-instrument-search.md`](../superpowers/plans/2026-05-05-string-instrument-search.md)

---

## 1. Mô tả bài toán

Xây dựng hệ thống tìm kiếm tiếng nhạc cụ bộ dây dựa trên độ tương đồng âm thanh.

- **Đầu vào:** một file âm thanh đơn tấu (đã có hoặc chưa có trong dataset).
- **Đầu ra:** 5 file giống nhất trong dataset, xếp theo độ tương đồng giảm dần.

## 2. Dataset

- **580 file `.wav`** từ bộ Philharmonia Orchestra Sound Samples
- 7 nhạc cụ bộ dây phân thành 2 họ:
  - **Bowed (kéo cung):** violin (100), viola (80), cello (80), Double Bass (80)
  - **Plucked (gảy):** Guitar (100), mandolin (80), banjo (60)
- Naming pattern: `<instrument>_<pitch>_<duration>_<dynamics>_<technique>.wav`
- Tiền xử lý: mono 22050 Hz, trim silence (top_db=30), normalize peak -1 dBFS, pad/cut về 3.0 s

## 3. Bộ đặc trưng (60 chiều, 3 nhóm)

| Nhóm | Trọng số | Số chiều | Đặc trưng |
|---|---|---|---|
| **Timbre** (âm sắc) | 0.60 | 36 | MFCC[1..13] mean+std (26), Spectral Centroid mean+std, Bandwidth mean+std, Rolloff mean+std, Contrast mean+std, Flatness mean+std (10) |
| **Harmony** (cao độ–hài âm) | 0.25 | 16 | Chroma[1..12] mean (12), F0 mean+std, HNR mean+std (4) |
| **Dynamics** (thời gian–năng lượng) | 0.15 | 8 | ZCR mean+std, RMS mean+std, attack_time, decay_time, tempo, onset_rate |

**Lý do chọn (chi tiết tại spec §5):**
- **Timbre** giữ trọng số cao nhất vì là yếu tố phân biệt nhạc cụ mạnh nhất — cùng 1 nốt, cùng dynamics, khác nhạc cụ → âm sắc khác hoàn toàn.
- **Harmony** trọng số trung bình — cao độ giúp phân tách âm vực (Double Bass thấp vs violin cao) nhưng cùng nhạc cụ chơi nhiều note nên không phải dấu hiệu chính.
- **Dynamics** trọng số thấp nhất — phụ thuộc cách chơi nhiều hơn nhạc cụ; tuy vậy attack_time/decay_time phân biệt rất tốt bowed (sustained) vs plucked (decay nhanh).

## 4. Thiết kế CSDL (PostgreSQL + pgvector)

4 bảng quan hệ:

| Bảng | Vai trò |
|---|---|
| `instruments` | 7 nhạc cụ + họ (bowed/plucked) — seed sẵn |
| `audio_files` | Metadata mỗi file (filename, pitch, dynamics, technique, duration) |
| `features` | 60 cột đặc trưng raw + cột `embedding vector(60)` đã z-score+weighted |
| `feature_stats` | μ, σ, group, weight cho mỗi đặc trưng (60 hàng) — dùng cho z-score query |

Index chính: `ivfflat (embedding vector_cosine_ops) WITH (lists = 10)` — tăng tốc query top-K.

DDL chi tiết: [`sql/schema.sql`](../../sql/schema.sql).

## 5. Cơ chế tìm kiếm

```
query.wav → preprocess(3s, mono, 22050Hz)
         → extract 60 features
         → z-score = (x - μ) / σ                  (μ, σ load từ feature_stats)
         → weighted = z * group_weight             (timbre 0.6, harmony 0.25, dynamics 0.15)
         → SQL: ORDER BY embedding <=> query_vec   (pgvector cosine distance)
         → similarity = 1 - cosine_distance
         → top-5 sorted descending
```

## 6. Sơ đồ khối hệ thống

Pipeline 2 giai đoạn:

- **Offline (1 lần):** scan `data/` → preprocess → extract → fit z-score → bulk insert PostgreSQL.
- **Online (mỗi query):** upload → preprocess → extract → load stats → z-score+weight → pgvector top-5 → render UI.

Sơ đồ chi tiết: spec §4.

## 7. Kết quả đánh giá

### 7.1 Test 1: 80/20 stratified split

- **Train:** 464 files | **Test:** 116 files
- Re-index 80% → query 20%

| Metric | Giá trị | Tiêu chí thành công | Đạt |
|---|---|---|---|
| **Precision@5** | **0.7603** | ≥ 0.70 | ✅ |
| **Top-1 Accuracy** | **0.8793** | ≥ 0.75 | ✅ |
| **MRR** | **0.9148** | — | rất tốt |

### 7.2 Confusion matrix

![Confusion Matrix](../../results/confusion_matrix.png)

Đọc theo dòng (true → predicted):

| True | Predicted top-1 | Đúng | Sai (đối tượng nhầm) |
|---|---|---|---|
| violin | violin (19), cello (1) | 95% | nhầm cello khi note A3 |
| viola | viola (13), violin (2), cello (1) | 81% | nhầm violin (cùng họ bowed, gần âm vực) |
| cello | cello (15), Double Bass (1) | 94% | nhầm DB (cùng họ bowed, âm trầm) |
| Double Bass | Double Bass (13), viola (3) | 81% | nhầm viola |
| Guitar | Guitar (19), banjo (1) | 95% | nhầm banjo (cùng họ plucked) |
| mandolin | mandolin (13), DB(1), banjo(1), viola(1) | 81% | nhầm các nhạc cụ khác |
| banjo | banjo (10), mandolin (2) | 83% | nhầm mandolin (cùng họ plucked) |

**Nhận xét:** Hệ thống nhận diện rất tốt các nhạc cụ "khác xa" (Guitar vs violin: không nhầm); nhầm chủ yếu giữa các nhạc cụ cùng họ và cùng âm vực (violin↔viola, banjo↔mandolin) — đúng kỳ vọng vì chúng có cấu tạo và âm sắc tương tự.

### 7.3 Test 2: Held-out instrument (nhạc cụ ngoài tập)

Tách hẳn 1 nhạc cụ khỏi index → query bằng file của nhạc cụ đó → kiểm tra top-1 trả về nhạc cụ nào (file CSV đầy đủ tại [`results/held_out_results.csv`](../../results/held_out_results.csv)).

| Held out | Top-1 thường về | Cùng họ? |
|---|---|---|
| violin | cello / viola | ✅ bowed |
| viola | cello / Double Bass | ✅ bowed |
| cello | Double Bass / viola | ✅ bowed |
| Double Bass | cello / viola | ✅ bowed |
| Guitar | banjo / mandolin | ✅ plucked |
| mandolin | banjo / Guitar | ✅ plucked |
| banjo | mandolin / Guitar | ✅ plucked |

**Nhận xét:** 100% trường hợp held-out, top-1 trả về nhạc cụ cùng họ — bằng chứng mạnh rằng đặc trưng đã chọn nắm bắt được "chất" bowed vs plucked.

## 8. Demo

```bash
streamlit run src/app.py
```

UI có 4 sections:
1. **Query info:** filename, audio player.
2. **Kết quả trung gian:** waveform, mel-spectrogram, bảng 60 đặc trưng (raw + z-score + group).
3. **Top-5 kết quả:** bảng + audio player từng kết quả.
4. **So sánh spectrogram:** query vs top-1 side-by-side.

Mã nguồn: [`src/app.py`](../../src/app.py).

## 9. Cấu trúc dự án

```
BTL/
├── src/                  # 7 modules: audio_io, features, filename_parser, db,
│                         # indexer, search, evaluate, app
├── tests/                # 29 unit tests, pytest 100% pass
├── sql/schema.sql        # DDL PostgreSQL + pgvector
├── data/                 # 580 .wav (đã có)
├── results/              # confusion_matrix.png, metrics.json, held_out_results.csv
├── docs/
│   ├── superpowers/specs/   # design spec
│   ├── superpowers/plans/   # implementation plan (TDD)
│   └── report/baocao.md     # báo cáo này
├── requirements.txt
├── README.md
└── .env.example
```

## 10. Hạn chế & hướng phát triển

- Chỉ xử lý đơn tấu, chưa xử lý hoà tấu/đa nhạc cụ.
- Đặc trưng cổ điển không học được pattern phức tạp (so với deep embeddings như VGGish/OpenL3) — có thể tăng accuracy nếu hybrid.
- `tempo` và `onset_rate` ít ý nghĩa cho note đơn — có thể bỏ và dồn trọng số sang nhóm khác.
- Pgvector ivfflat với `lists=10` đủ cho 580 records — với dataset lớn hơn cần tăng `lists` hoặc dùng HNSW index.

## 11. Tổng kết

- ✅ **580/580 file** indexed thành công (100%, 59 giây)
- ✅ **29/29 unit tests** pass
- ✅ **Top-1 Accuracy 87.93%** (vượt tiêu chí 75%)
- ✅ **Precision@5 76.03%** (vượt tiêu chí 70%)
- ✅ **MRR 91.48%**
- ✅ **Held-out test:** 100% top-1 cùng họ
- ✅ Demo Streamlit chạy ổn định
- ✅ 12 commits từ TDD discipline (failing test → implement → passing test → commit)
