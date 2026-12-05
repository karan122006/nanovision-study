"""
Accuracy, size and latency of each inference format on the same images.

Latency is wall-clock per call, measured after warm-up, reported as p50/p95/p99
for single-image requests (the serving case) plus throughput at a larger batch
(the offline case). All CPU numbers use the same thread count.
"""

from __future__ import annotations

import os
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

Runner = Callable[[np.ndarray], np.ndarray]


@dataclass
class BenchResult:
    name: str
    device: str
    size_mb: float | None
    accuracy: float | None
    p50_ms: float
    p95_ms: float
    p99_ms: float
    batch: int
    throughput_ips: float


def latency_ms(run: Runner, x: np.ndarray, iters: int, warmup: int) -> np.ndarray:
    for _ in range(warmup):
        run(x)
    times = np.empty(iters)
    for i in range(iters):
        t0 = time.perf_counter()
        run(x)
        times[i] = (time.perf_counter() - t0) * 1e3
    return times


def accuracy(run: Runner, images: np.ndarray, labels: np.ndarray, batch: int = 500) -> float:
    correct = 0
    for i in range(0, len(images), batch):
        correct += int((run(images[i:i + batch]).argmax(1) == labels[i:i + batch]).sum())
    return 100.0 * correct / len(images)


def benchmark(name: str, run: Runner, images: np.ndarray, labels: np.ndarray | None,
              device: str = "cpu", size_bytes: int | None = None, iters: int = 300,
              warmup: int = 30, batch: int = 64) -> BenchResult:
    one = np.ascontiguousarray(images[:1])
    t1 = latency_ms(run, one, iters, warmup)
    xb = np.ascontiguousarray(images[:batch])
    tb = latency_ms(run, xb, max(20, iters // 10), max(3, warmup // 10))
    return BenchResult(
        name=name, device=device,
        size_mb=round(size_bytes / 2**20, 2) if size_bytes else None,
        accuracy=round(accuracy(run, images, labels), 2) if labels is not None else None,
        p50_ms=round(float(np.percentile(t1, 50)), 3),
        p95_ms=round(float(np.percentile(t1, 95)), 3),
        p99_ms=round(float(np.percentile(t1, 99)), 3),
        batch=batch,
        throughput_ips=round(batch / (float(np.median(tb)) / 1e3), 1),
    )


def torch_runner(module: torch.nn.Module, device: str = "cpu",
                 dtype: torch.dtype | None = None) -> Runner:
    module = module.to(device).eval()

    @torch.no_grad()
    def run(x: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(x).to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=dtype, enabled=dtype is not None):
            out = module(t)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        return out.float().cpu().numpy()

    return run


def onnx_runner(session) -> Runner:
    name = session.get_inputs()[0].name
    return lambda x: session.run(None, {name: x})[0]


def hardware() -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "cpu": cpu, "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "os": platform.platform(), "torch": torch.__version__,
    }


def to_markdown(results: list[BenchResult], hw: dict, n_images: int) -> str:
    lines = [
        "# Inference benchmark", "",
        f"Hardware: {hw['cpu']} ({hw['logical_cpus']} logical CPUs, {hw['torch_threads']} threads used)"
        + (f"; GPU {hw['gpu']}" if hw.get("gpu") else "") + f". PyTorch {hw['torch']}.",
        f"Accuracy on {n_images} CIFAR-10 test images. Latency: one image per call; "
        f"throughput: batch of {results[0].batch if results else '?'}.", "",
        "| Format | Device | Size (MB) | Accuracy (%) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (img/s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        size = "" if r.size_mb is None else f"{r.size_mb:.1f}"
        acc = "" if r.accuracy is None else f"{r.accuracy:.2f}"
        lines.append(f"| {r.name} | {r.device} | {size} | {acc} | {r.p50_ms:.2f} | {r.p95_ms:.2f} | "
                     f"{r.p99_ms:.2f} | {r.throughput_ips:,.0f} |")
    return "\n".join(lines) + "\n"


def as_dicts(results: list[BenchResult]) -> list[dict]:
    return [asdict(r) for r in results]
