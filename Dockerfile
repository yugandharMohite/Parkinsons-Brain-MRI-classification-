# ─────────────────────────────────────────────────────────────────
# Dockerfile — Parkinson's Disease Detector (Inference Service)
# ─────────────────────────────────────────────────────────────────
# Base image: Python 3.10 slim
# Installs TensorFlow, OpenCV headless, Flask + gunicorn + pydicom
# Dataset : salmaneunus/parkinsons-disease-fmri-images (via kagglehub)
# Model   : must be pre-trained and present at outputs/parkinsons_model.h5
# ─────────────────────────────────────────────────────────────────

FROM python:3.10-slim

# Metadata
LABEL maintainer="Experiment 7"
LABEL description="Parkinson's Disease Detection – Inference Microservice"

# ── System dependencies ──────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ──────────────────────────────────────────
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application code ─────────────────────────────────────────────
COPY app/       ./app/
COPY src/       ./src/
COPY outputs/   ./outputs/

# ── Environment ──────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/outputs/parkinsons_model.h5 \
    PORT=5000

EXPOSE 5000

# ── Health check ─────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')"

# ── Run with gunicorn ────────────────────────────────────────────
CMD ["gunicorn", \
     "--bind", "0.0.0.0:5000", \
     "--workers", "2", \
     "--timeout", "120", \
     "--access-logfile", "-", \
     "app.app:app"]
