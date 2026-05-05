# BTL CSDLDPT — String Instrument Audio Search

Hệ thống tìm kiếm tiếng nhạc cụ bộ dây dựa trên độ tương đồng âm thanh.

> **TL;DR:** `docker compose up --build` → mở `http://localhost:8501`. Lần đầu sẽ tự index 580 file (~60s), các lần sau bỏ qua.

---

## Cách 1: Docker Compose (khuyến nghị — không cần cài gì ngoài Docker)

### Yêu cầu
- Docker Desktop (Mac/Windows) hoặc Docker Engine + Docker Compose plugin (Linux)

### Khởi động

```bash
docker compose up --build
```

Lần đầu:
1. Build image cho app (~2-3 phút).
2. Pull `pgvector/pgvector:pg16` cho DB.
3. DB tự load `sql/schema.sql` qua `/docker-entrypoint-initdb.d/`.
4. App container đợi DB sẵn sàng → tự chạy indexer (580 files, ~60s).
5. Streamlit khởi động.

Mở browser tại `http://localhost:8501`.

### Lệnh thường dùng

```bash
# Background mode
docker compose up -d --build

# Xem log app
docker compose logs -f app

# Re-index thủ công (ví dụ khi đổi feature)
docker compose run --rm app python -m src.indexer

# Chạy đánh giá
docker compose run --rm app python -m src.evaluate

# Mở psql shell vào DB
docker compose exec db psql -U postgres -d btl_audio

# Dừng + xoá container (giữ data)
docker compose down

# Dừng + xoá luôn DB volume (mất data, lần sau auto re-init)
docker compose down -v
```

### Cổng được expose
- `8501` — Streamlit UI
- `5432` — PostgreSQL (cho phép kết nối DBeaver/pgAdmin từ host)

### Mount points
| Host | Container | Mode |
|---|---|---|
| `./data` | `/app/data` | read-only (dataset) |
| `./results` | `/app/results` | read-write (confusion_matrix, metrics) |
| `./src` | `/app/src` | read-only (sửa code → restart container thấy ngay) |
| `pgdata` (named volume) | `/var/lib/postgresql/data` | persist DB |

---

## Cách 2: Local install (không Docker)

### 1. Python env

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. PostgreSQL + pgvector

**macOS (Homebrew):**
```bash
brew install postgresql@16
brew services start postgresql@16
# pgvector cần build từ source nếu brew install pgvector không link cho pg@16:
git clone --depth 1 --branch v0.8.0 https://github.com/pgvector/pgvector.git /tmp/pgvector
cd /tmp/pgvector
make PG_CONFIG=/opt/homebrew/opt/postgresql@16/bin/pg_config
make PG_CONFIG=/opt/homebrew/opt/postgresql@16/bin/pg_config install
```

Tạo database:
```bash
createdb btl_audio
psql btl_audio -c "CREATE EXTENSION vector;"
```

### 3. Cấu hình

```bash
cp .env.example .env
# Sửa DB_USER (mặc định macOS = OS user, password rỗng)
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

---

## Cấu trúc dự án

- `src/` — modules: audio_io, features, filename_parser, db, indexer, search, evaluate, app
- `tests/` — 29 unit tests (`pytest tests/`)
- `sql/schema.sql` — DDL PostgreSQL + pgvector
- `data/` — 580 file `.wav` nhạc cụ bộ dây (7 nhạc cụ)
- `docs/superpowers/specs/` — design spec
- `docs/superpowers/plans/` — implementation plan
- `docs/report/` — báo cáo BTL
- `results/` — confusion_matrix.png, metrics.json, held_out_results.csv
- `Dockerfile`, `docker-compose.yml`, `entrypoint.sh` — container setup

## Troubleshooting

**Docker: "port 5432 already in use"** — host đã có postgres chạy. Dừng nó (`brew services stop postgresql@16`) hoặc đổi mapping trong `docker-compose.yml` (vd `"5433:5432"`).

**Docker: app báo "Empty features" mỗi lần restart** — DB volume bị xoá. Kiểm tra `docker volume ls | grep pgdata`.

**Local: `ERROR: extension "vector" is not available`** — pgvector chưa cài hoặc không link đúng PG version. Build từ source theo hướng dẫn ở Cách 2 §2.

**Local: pytest fail vì DB rỗng sau test_db** — chạy lại indexer: `python -m src.indexer`.
