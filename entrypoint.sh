#!/bin/bash
# Container entrypoint: chờ DB, auto-index nếu rỗng, rồi chạy command (default streamlit).
set -e

DB_HOST="${DB_HOST:-db}"
DB_PORT="${DB_PORT:-5432}"
DB_USER="${DB_USER:-postgres}"
DB_PASSWORD="${DB_PASSWORD:-postgres}"
DB_NAME="${DB_NAME:-btl_audio}"

export PGPASSWORD="$DB_PASSWORD"

echo "[entrypoint] Đợi PostgreSQL tại $DB_HOST:$DB_PORT ..."
RETRIES=30
until pg_isready -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" >/dev/null 2>&1; do
    RETRIES=$((RETRIES - 1))
    if [ "$RETRIES" -le 0 ]; then
        echo "[entrypoint] Timeout đợi DB. Bỏ cuộc." >&2
        exit 1
    fi
    sleep 1
done
echo "[entrypoint] DB sẵn sàng."

# Đếm rows trong features. Nếu lỗi (bảng chưa có) hoặc =0 → chạy indexer.
COUNT=$(psql -h "$DB_HOST" -p "$DB_PORT" -U "$DB_USER" -d "$DB_NAME" \
        -tAc "SELECT COUNT(*) FROM features" 2>/dev/null | tr -d '[:space:]' || echo "")

if [ -z "$COUNT" ] || [ "$COUNT" = "0" ]; then
    echo "[entrypoint] Bảng features rỗng → chạy indexer (~60s) ..."
    python -m src.indexer
else
    echo "[entrypoint] Đã có $COUNT files trong DB. Bỏ qua indexer."
    echo "[entrypoint] (Để re-index thủ công: docker compose run --rm app python -m src.indexer)"
fi

echo "[entrypoint] Chạy: $*"
exec "$@"
