# NanoVision inference service: ONNX Runtime + FastAPI, no PyTorch in the image.
#
#   python export_model.py --ckpt checkpoints/muon_m090_s42/vit_best.pt --out_dir exports/muon_m090
#   docker build -t nanovision --build-arg MODEL_DIR=exports/muon_m090 .
#   docker run --rm -p 8000:8000 nanovision
#   curl -F "files=@cat.png" http://localhost:8000/predict

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

ARG MODEL_DIR=exports/muon_m090
COPY nanovision/deploy/serve.py nanovision/deploy/serve.py
COPY ${MODEL_DIR}/model.int8.onnx ${MODEL_DIR}/export.json model/
RUN touch nanovision/__init__.py nanovision/deploy/__init__.py \
 && useradd --create-home app
USER app

ENV MODEL_PATH=/app/model/model.int8.onnx THREADS=2 MAX_BATCH=64
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "nanovision.deploy.serve:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
