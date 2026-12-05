"""
HTTP inference service for an exported ViT (ONNX Runtime, no PyTorch needed).

    MODEL_PATH=exports/muon_m090/model.int8.onnx uvicorn nanovision.deploy.serve:app --port 8000

Endpoints:
- ``GET  /health``   liveness plus the loaded model's file and labels.
- ``POST /predict``  one or more image files (multipart field ``files``; any
  size or format Pillow reads, resized to 32x32 RGB). Returns the top-k classes
  with probabilities for each image, and the model's compute time.
- ``GET  /metrics``  request count and server-side latency percentiles.

Configuration (environment variables): ``MODEL_PATH`` (ONNX file; ``export.json``
next to it supplies the labels), ``THREADS`` (ONNX Runtime intra-op threads,
default 2), ``MAX_BATCH`` (images per request, default 64).
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

DEFAULT_LABELS = ["airplane", "automobile", "bird", "cat", "deer",
                  "dog", "frog", "horse", "ship", "truck"]


class Predictor:
    def __init__(self, model_path: str | Path, threads: int = 2) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(self.model_path), opts,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        meta = self.model_path.parent / "export.json"
        self.labels = DEFAULT_LABELS
        if meta.exists():
            self.labels = json.loads(meta.read_text(encoding="utf-8")).get("labels", DEFAULT_LABELS)

    @staticmethod
    def decode(data: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        if img.size != (32, 32):
            img = img.resize((32, 32), Image.BICUBIC)
        return np.asarray(img, dtype=np.uint8)

    def predict(self, images: np.ndarray, top_k: int = 3) -> list[list[dict]]:
        logits = self.session.run(None, {self.input_name: images})[0]
        logits = logits - logits.max(1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(1, keepdims=True)
        order = np.argsort(-probs, axis=1)[:, :top_k]
        return [[{"label": self.labels[j], "class_id": int(j), "probability": round(float(p[j]), 5)}
                 for j in row] for p, row in zip(probs, order)]


class LatencyStats:
    """Rolling window of server-side latencies (thread-safe)."""

    def __init__(self, window: int = 2000) -> None:
        self._ms: deque[float] = deque(maxlen=window)
        self._lock = threading.Lock()
        self.requests = 0
        self.images = 0
        self.errors = 0

    def add(self, ms: float, n_images: int) -> None:
        with self._lock:
            self._ms.append(ms)
            self.requests += 1
            self.images += n_images

    def summary(self) -> dict:
        with self._lock:
            ms = np.array(self._ms) if self._ms else None
            out = {"requests": self.requests, "images": self.images, "errors": self.errors}
        if ms is not None:
            out.update({f"p{q}_ms": round(float(np.percentile(ms, q)), 3) for q in (50, 95, 99)})
        return out


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["predictor"] = Predictor(os.environ.get("MODEL_PATH", "exports/model.int8.onnx"),
                                   threads=int(os.environ.get("THREADS", "2")))
    state["stats"] = LatencyStats()
    state["max_batch"] = int(os.environ.get("MAX_BATCH", "64"))
    yield
    state.clear()


app = FastAPI(title="NanoVision", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    p: Predictor = state["predictor"]
    return {"status": "ok", "model": p.model_path.name, "labels": p.labels}


@app.get("/metrics")
def metrics() -> dict:
    return state["stats"].summary()


@app.post("/predict")
def predict(files: list[UploadFile] = File(...),
            top_k: int = Query(3, ge=1, le=10)) -> dict:
    # A sync endpoint: FastAPI runs it in a thread pool, so the ONNX call
    # doesn't block the event loop.
    stats: LatencyStats = state["stats"]
    if len(files) > state["max_batch"]:
        stats.errors += 1
        raise HTTPException(413, f"at most {state['max_batch']} images per request")
    try:
        batch = np.stack([Predictor.decode(f.file.read()) for f in files])
    except (UnidentifiedImageError, OSError, ValueError) as e:
        stats.errors += 1
        raise HTTPException(400, f"could not read image: {e}") from e
    t0 = time.perf_counter()
    preds = state["predictor"].predict(batch, top_k=top_k)
    ms = (time.perf_counter() - t0) * 1e3
    stats.add(ms, len(files))
    return {"predictions": [{"filename": f.filename, "top_k": p} for f, p in zip(files, preds)],
            "model_ms": round(ms, 3)}
