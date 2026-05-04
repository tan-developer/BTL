# BTL CSDLDPT — String Instrument Audio Search

Hệ thống tìm kiếm tiếng nhạc cụ bộ dây dựa trên độ tương đồng âm thanh.

## Setup

### 1. Python env

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. PostgreSQL + pgvector

Yêu cầu PostgreSQL 14+. Cài pgvector:

**macOS (Homebrew):**
```bash
brew install postgresql@16
brew install pgvector
brew services start postgresql@16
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
