"""
Benchmark every inference format of an exported model: accuracy, size and latency.

    python export_model.py --ckpt checkpoints/muon_m090_s42/vit_best.pt --out_dir exports/muon_m090
    python benchmark_inference.py --export_dir exports/muon_m090 --ckpt checkpoints/muon_m090_s42/vit_best.pt

Writes reports/deploy/benchmark.md and benchmark.json. Add --cuda to include the
PyTorch model on the GPU (fp32 and bf16).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from nanovision.deploy.benchmark import (
    as_dicts,
    benchmark,
    hardware,
    onnx_runner,
    to_markdown,
    torch_runner,
)
from nanovision.deploy.export import InferenceModel, onnx_session
from nanovision.utils.checkpoint import load_vit_from_checkpoint


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--export_dir", required=True)
    p.add_argument("--ckpt", required=True, help="The checkpoint the export came from")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--n_images", type=int, default=10000)
    p.add_argument("--threads", type=int, default=4, help="CPU threads for every CPU backend")
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--out_dir", default="reports/deploy")
    args = p.parse_args(argv)

    from nanovision.data.dataset import load_cifar10
    images, labels = load_cifar10(args.data_dir, "test")
    images = np.ascontiguousarray(images[: args.n_images])
    labels = np.asarray(labels[: args.n_images])

    torch.set_num_threads(args.threads)
    ex = Path(args.export_dir)
    model, _, _ = load_vit_from_checkpoint(args.ckpt)
    wrapped = InferenceModel(model).eval()
    size = lambda f: (ex / f).stat().st_size
    ckpt_weights = sum(t.numel() * t.element_size() for t in model.state_dict().values())

    variants = [
        ("PyTorch eager fp32", "cpu", torch_runner(wrapped), ckpt_weights),
        ("TorchScript fp32", "cpu", torch_runner(torch.jit.load(str(ex / "model.ts"))), size("model.ts")),
        ("ONNX Runtime fp32", "cpu", onnx_runner(onnx_session(ex / "model.onnx", args.threads)), size("model.onnx")),
        ("ONNX Runtime int8", "cpu", onnx_runner(onnx_session(ex / "model.int8.onnx", args.threads)), size("model.int8.onnx")),
    ]
    if args.cuda and torch.cuda.is_available():
        # Separate copy: torch_runner moves its module to the GPU, and the CPU
        # variants above must keep theirs on the CPU.
        gpu_model = InferenceModel(copy.deepcopy(model))
        variants += [
            ("PyTorch eager fp32", "cuda", torch_runner(gpu_model, "cuda"), ckpt_weights),
            ("PyTorch eager bf16", "cuda", torch_runner(gpu_model, "cuda", torch.bfloat16), ckpt_weights),
        ]

    results = []
    for name, dev, run, nbytes in variants:
        r = benchmark(name, run, images, labels, device=dev, size_bytes=nbytes, iters=args.iters)
        print(f"{name:20s} {dev:4s} acc {r.accuracy:.2f}%  p50 {r.p50_ms:.2f} ms  "
              f"p95 {r.p95_ms:.2f} ms  {r.throughput_ips:,.0f} img/s")
        results.append(r)

    hw = hardware()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.md").write_text(to_markdown(results, hw, len(images)), encoding="utf-8")
    (out / "benchmark.json").write_text(json.dumps(
        {"hardware": hw, "checkpoint": args.ckpt, "threads": args.threads,
         "results": as_dicts(results)}, indent=2), encoding="utf-8")
    print(f"Wrote {out / 'benchmark.md'}")


if __name__ == "__main__":
    main()
