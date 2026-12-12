FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU-only XGBoost in the image: same `xgboost` module, without ~280 MB of CUDA code and NVIDIA NCCL libraries.
# (requirements.txt keeps plain xgboost because xgboost-cpu has no macOS wheels.)
RUN sed 's/^xgboost>=/xgboost-cpu>=/' requirements.txt > /tmp/requirements-docker.txt \
    && grep -q '^xgboost-cpu>=' /tmp/requirements-docker.txt \
    && pip install --no-cache-dir -r /tmp/requirements-docker.txt

COPY . .
# Build all artefacts at image build time (uses data/raw/online_retail_II.xlsx if present, else synthetic data)
RUN python -m src.pipeline

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]
