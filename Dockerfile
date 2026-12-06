FROM python:3.10-slim
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT} PYTHONHASHSEED=42 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MLFLOW_TRACKING_URI=file:///app/mlruns
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY train.py .
COPY scripts/verify_data.py scripts/verify_data.py
COPY data/checksums.json data/checksums.json
CMD ["python", "train.py"]
