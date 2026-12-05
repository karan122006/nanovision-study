"""
Export a trained ViT for inference.

The exported graph takes raw images, ``(N, 32, 32, 3) uint8`` in RGB, and
returns class logits. Normalisation happens inside the graph, so a client can't
apply the wrong mean/std or channel order: the preprocessing used in training
and in serving is the same code.

Formats:
- ONNX fp32 (``model.onnx``), run with ONNX Runtime.
- ONNX int8 (``model.int8.onnx``), dynamic quantization of the MatMul/Gemm
  weights; activations are quantized on the fly per batch.
- TorchScript fp32 (``model.ts``), loadable from C++ or Python without this repo.

Each export is checked for parity with the PyTorch model on the same inputs:
max absolute logit difference and top-1 agreement.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from nanovision.data.augmentation import CIFAR10_MEAN, CIFAR10_STD

# fp32 exports should match PyTorch up to float32 rounding. ONNX Runtime fuses
# ops (LayerNorm, attention) and sums in a different order, which moves logits by
# ~1e-4 on real images, so the bar is 1e-3 plus identical top-1 predictions.
# int8 changes the numbers, so it is judged on top-1 agreement with fp32.
FP32_MAX_ABS_DIFF = 1e-3
INT8_MIN_TOP1_AGREEMENT = 0.99


class InferenceModel(nn.Module):
    """uint8 NHWC images -> logits, with the val-transform normalisation built in."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model.eval()
        self.register_buffer("mean", torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("std", torch.tensor(CIFAR10_STD).view(1, 3, 1, 1) * 255.0)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = images.permute(0, 3, 1, 2).float()
        return self.model((x - self.mean) / self.std)


def export_onnx(model: nn.Module, path: str | Path, opset: int = 17) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapped = InferenceModel(model).eval()
    example = torch.zeros(2, 32, 32, 3, dtype=torch.uint8)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")          # tracer warnings about Python bools
        torch.onnx.export(
            wrapped, (example,), str(path),
            input_names=["images"], output_names=["logits"],
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=opset, dynamo=False,
        )
    return path


def quantize_onnx_int8(src: str | Path, dst: str | Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"])
    return Path(dst)


def export_torchscript(model: nn.Module, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapped = InferenceModel(model).eval()
    example = torch.zeros(2, 32, 32, 3, dtype=torch.uint8)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        traced = torch.jit.trace(wrapped, example)
    traced.save(str(path))
    return path


def onnx_session(path: str | Path, threads: int | None = None):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


@dataclass
class Parity:
    name: str
    max_abs_diff: float
    top1_agreement: float
    passed: bool


def parity(name: str, reference: np.ndarray, other: np.ndarray, quantized: bool = False,
           min_agreement: float = INT8_MIN_TOP1_AGREEMENT) -> Parity:
    diff = float(np.abs(reference - other).max())
    agree = float((reference.argmax(1) == other.argmax(1)).mean())
    ok = agree >= min_agreement if quantized else (diff <= FP32_MAX_ABS_DIFF and agree == 1.0)
    return Parity(name, diff, agree, ok)


def export_all(model: nn.Module, out_dir: str | Path, images: np.ndarray,
               meta: dict | None = None,
               min_int8_agreement: float = INT8_MIN_TOP1_AGREEMENT) -> list[Parity]:
    """Write every format to `out_dir`, check parity on `images`, write export.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = export_onnx(model, out / "model.onnx")
    int8_path = quantize_onnx_int8(onnx_path, out / "model.int8.onnx")
    ts_path = export_torchscript(model, out / "model.ts")

    x = torch.from_numpy(images)
    with torch.no_grad():
        ref = InferenceModel(model).eval()(x).numpy()
        ts = torch.jit.load(str(ts_path))(x).numpy()
    onnx_out = onnx_session(onnx_path).run(None, {"images": images})[0]
    int8_out = onnx_session(int8_path).run(None, {"images": images})[0]
    results = [
        parity("onnx_fp32", ref, onnx_out),
        parity("torchscript_fp32", ref, ts),
        parity("onnx_int8", ref, int8_out, quantized=True, min_agreement=min_int8_agreement),
    ]
    from nanovision.data.dataset import CIFAR10_CLASSES
    report = {
        **(meta or {}),
        "labels": CIFAR10_CLASSES,
        "input": {"name": "images", "shape": ["batch", 32, 32, 3], "dtype": "uint8", "layout": "NHWC RGB"},
        "n_parity_images": int(len(images)),
        "tolerances": {"fp32_max_abs_diff": FP32_MAX_ABS_DIFF,
                       "int8_min_top1_agreement": min_int8_agreement},
        "parity": [asdict(r) for r in results],
        "files": {p.name: p.stat().st_size for p in (onnx_path, int8_path, ts_path)},
    }
    (out / "export.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return results
