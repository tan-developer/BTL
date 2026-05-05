FROM python:3.11-slim

# System deps: libsndfile cho librosa, ffmpeg cho mp3/m4a, postgresql-client cho entrypoint
RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 \
        ffmpeg \
        postgresql-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài Python deps (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# Code (data/, results/ sẽ được mount qua compose)
COPY src/ src/
COPY sql/ sql/
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

EXPOSE 8501

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["streamlit", "run", "src/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
