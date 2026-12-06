"""Export parity, int8 quantization, benchmark helpers and the HTTP service."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import torch

pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from nanovision.deploy.benchmark import benchmark, onnx_runner, to_markdown, torch_runner  # noqa: E402
from nanovision.deploy.export import InferenceModel, export_all, onnx_session  # noqa: E402
from nanovision.interp.analysis import images_to_tensor  # noqa: E402
from nanovision.model.config import ViTConfig  # noqa: E402
from nanovision.model.vit import ViT  # noqa: E402


def _model(**kw) -> ViT:
    torch.manual_seed(0)
    cfg = ViTConfig(n_layers=2, d_model=48, n_heads=3, **kw)
    return ViT(cfg).eval()


# Random weights give near-tied logits, where int8 rounding flips the odd argmax;
# the 0.99 release bar is for trained checkpoints (export_model.py), so the
# untrained test models get a looser one.
RANDOM_MODEL_INT8_AGREEMENT = 0.9


def _images(n=32, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 32, 32, 3), dtype=np.uint8)


def test_inference_model_matches_training_preprocessing():
    m = _model()
    imgs = _images(4)
    with torch.no_grad():
        a = InferenceModel(m)(torch.from_numpy(imgs))
        b = m(images_to_tensor(imgs))
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("arch", [
    dict(),                                                         # original: patch, cls, learned
    dict(tokenizer="spt", lsa=True, pool="gap", pos_embed="sincos"),  # modern
])
def test_export_all_formats_pass_parity(tmp_path, arch):
    results = export_all(_model(**arch), tmp_path, _images(64),
                         min_int8_agreement=RANDOM_MODEL_INT8_AGREEMENT)
    assert {r.name for r in results} == {"onnx_fp32", "torchscript_fp32", "onnx_int8"}
    assert all(r.passed for r in results), results
    report = json.loads((tmp_path / "export.json").read_text())
    assert report["labels"][3] == "cat"
    # tiny test model: non-MatMul weights (embeddings, norms) are a large share
    assert report["files"]["model.int8.onnx"] < 0.6 * report["files"]["model.onnx"]


def test_onnx_handles_any_batch_size(tmp_path):
    export_all(_model(), tmp_path, _images(8), min_int8_agreement=0.0)
    sess = onnx_session(tmp_path / "model.onnx")
    for n in (1, 5, 17):
        assert sess.run(None, {"images": _images(n)})[0].shape == (n, 10)


def test_benchmark_reports_percentiles(tmp_path):
    export_all(_model(), tmp_path, _images(8), min_int8_agreement=0.0)
    imgs, labels = _images(40), np.zeros(40, dtype=np.int64)
    r1 = benchmark("onnx", onnx_runner(onnx_session(tmp_path / "model.onnx")), imgs, labels,
                   iters=20, warmup=2, batch=8)
    r2 = benchmark("torch", torch_runner(InferenceModel(_model())), imgs, labels,
                   iters=20, warmup=2, batch=8)
    for r in (r1, r2):
        assert 0 < r.p50_ms <= r.p95_ms <= r.p99_ms and r.throughput_ips > 0
    assert r1.accuracy == r2.accuracy                     # same model, same predictions
    assert "| onnx |" in to_markdown([r1, r2], {"cpu": "x", "logical_cpus": 1, "torch_threads": 1,
                                                "torch": "t"}, 40)


@pytest.fixture
def client(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient

    export_all(_model(), tmp_path, _images(8), min_int8_agreement=0.0)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.int8.onnx"))
    monkeypatch.setenv("MAX_BATCH", "4")
    from nanovision.deploy.serve import app
    with TestClient(app) as c:
        yield c


def _png(img: np.ndarray, size=None) -> bytes:
    from PIL import Image
    im = Image.fromarray(img)
    if size:
        im = im.resize(size)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_service_predicts(client):
    assert client.get("/health").json()["status"] == "ok"
    imgs = _images(2)
    files = [("files", ("a.png", _png(imgs[0]), "image/png")),
             ("files", ("b.png", _png(imgs[1], size=(224, 160)), "image/png"))]  # any size is resized
    r = client.post("/predict?top_k=2", files=files)
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert [p["filename"] for p in preds] == ["a.png", "b.png"]
    assert all(len(p["top_k"]) == 2 for p in preds)
    probs = [t["probability"] for t in preds[0]["top_k"]]
    assert probs == sorted(probs, reverse=True) and 0 < sum(probs) <= 1.0001
    m = client.get("/metrics").json()
    assert m["requests"] == 1 and m["images"] == 2 and m["p50_ms"] > 0


def test_service_matches_onnx_directly(client, tmp_path):
    img = _images(1, seed=3)
    direct = onnx_session(tmp_path / "model.int8.onnx").run(None, {"images": img})[0]
    r = client.post("/predict", files=[("files", ("x.png", _png(img[0]), "image/png"))])
    assert r.json()["predictions"][0]["top_k"][0]["class_id"] == int(direct.argmax())


def test_service_rejects_bad_input(client):
    assert client.post("/predict", files=[("files", ("x.png", b"not an image", "image/png"))]).status_code == 400
    many = [("files", (f"{i}.png", _png(_images(1)[0]), "image/png")) for i in range(5)]
    assert client.post("/predict", files=many).status_code == 413
    assert client.get("/metrics").json()["errors"] == 2



@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_benchmark_cli_with_cuda(tmp_path, monkeypatch):
    """Regression: building the --cuda runners moved the shared model to the GPU,
    so the CPU variants then failed with a device mismatch."""
    import benchmark_inference
    from nanovision.model.config import TrainConfig
    from nanovision.utils.checkpoint import save_checkpoint

    m = _model()
    ckpt = tmp_path / "vit.pt"
    save_checkpoint(ckpt, m, torch.optim.AdamW(m.parameters()), 1, 0.0, m.config, TrainConfig())
    export_all(m, tmp_path / "ex", _images(8), min_int8_agreement=0.0)
    imgs, labels = _images(20), np.zeros(20, dtype=np.int64)
    monkeypatch.setattr("nanovision.data.dataset.load_cifar10", lambda *a, **k: (imgs, labels))
    benchmark_inference.main(["--export_dir", str(tmp_path / "ex"), "--ckpt", str(ckpt),
                              "--cuda", "--iters", "5", "--out_dir", str(tmp_path / "rep")])
    rows = json.loads((tmp_path / "rep" / "benchmark.json").read_text())["results"]
    assert [r["device"] for r in rows].count("cuda") == 2
