FROM mirror.gcr.io/library/python:3.14-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 HOME=/app
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY poetry.lock ./
COPY scripts/install.py scripts/
RUN python -c "from scripts.install import requirements; print(*requirements(False), sep='\n')" > /tmp/requirements.txt \
    && pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.txt \
    && pip check

RUN install -d -o 1000 -g 1000 -m 0700 /app/data /app/models /app/.cache
USER 1000:1000
COPY config.example.json ./
COPY plate_reader/ plate_reader/
RUN python -m scripts.install --check \
    && python -c "from pathlib import Path; from plate_reader.models import download_model, YOLOX_RELEASE, YOLOX_SHA256; download_model(Path('models/yolox_nano.onnx'), YOLOX_RELEASE+'/yolox_nano.onnx', YOLOX_SHA256['nano'])"

ENTRYPOINT ["python", "-m", "plate_reader", "serve", "--device", "cpu", "--ocr", "hybrid", "--rectify"]
