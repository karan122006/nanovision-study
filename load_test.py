"""
Load-test a running NanoVision service: end-to-end latency as clients see it.

    python load_test.py --url http://localhost:8000 --requests 2000 --concurrency 8

Sends real CIFAR-10 test images as PNGs (one image per request), checks every
response, and reports p50/p95/p99 latency, throughput and error count, plus the
server's own model-time percentiles from /metrics. Writes reports/deploy/load_test.md.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image


def png_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


async def run(url: str, payloads: list[tuple[bytes, int]], concurrency: int, timeout: float):
    import httpx

    latencies: list[float] = []
    errors = 0
    correct = 0
    queue: asyncio.Queue = asyncio.Queue()
    for item in payloads:
        queue.put_nowait(item)

    async def worker(client: httpx.AsyncClient) -> None:
        nonlocal errors, correct
        while True:
            try:
                data, label = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            t0 = time.perf_counter()
            try:
                r = await client.post(f"{url}/predict", files={"files": ("img.png", data, "image/png")})
                r.raise_for_status()
                top = r.json()["predictions"][0]["top_k"][0]["class_id"]
                correct += int(top == label)
                latencies.append((time.perf_counter() - t0) * 1e3)
            except Exception:
                errors += 1

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
        wall = time.perf_counter() - t0
        server = (await client.get(f"{url}/metrics")).json()
        health = (await client.get(f"{url}/health")).json()
    return np.array(latencies), errors, correct, wall, server, health


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--requests", type=int, default=2000)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 8])
    p.add_argument("--data_dir", default="data")
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--out_dir", default="reports/deploy")
    args = p.parse_args(argv)

    from nanovision.data.dataset import load_cifar10
    images, labels = load_cifar10(args.data_dir, "test")
    n = min(args.requests, len(images))
    payloads = [(png_bytes(images[i]), int(labels[i])) for i in range(n)]

    rows, raw = [], []
    for c in args.concurrency:
        lat, errors, correct, wall, server, health = asyncio.run(
            run(args.url.rstrip("/"), payloads, c, args.timeout))
        ok = len(lat)
        row = {
            "concurrency": c, "requests": n, "ok": ok, "errors": errors,
            "accuracy": round(100 * correct / max(ok, 1), 2),
            "p50_ms": round(float(np.percentile(lat, 50)), 2),
            "p95_ms": round(float(np.percentile(lat, 95)), 2),
            "p99_ms": round(float(np.percentile(lat, 99)), 2),
            "throughput_rps": round(ok / wall, 1),
            "server_model_p50_ms": server.get("p50_ms"),
            "server_model_p95_ms": server.get("p95_ms"),
        }
        print(json.dumps(row))
        rows.append(row)
        raw.append(health)

    md = ["# Load test", "",
          f"Service at `{args.url}`, model `{raw[0].get('model')}`. One CIFAR-10 test image (PNG) per "
          f"request, {n} requests per run. Latency is end to end as the client sees it; "
          "model p50/p95 is the ONNX call alone, from the server's /metrics (cumulative across runs).", "",
          "| Concurrency | OK | Errors | Accuracy (%) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (req/s) | Model p50/p95 (ms) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['concurrency']} | {r['ok']} | {r['errors']} | {r['accuracy']:.2f} | {r['p50_ms']:.2f} | "
                  f"{r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['throughput_rps']:.1f} | "
                  f"{r['server_model_p50_ms']} / {r['server_model_p95_ms']} |")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "load_test.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "load_test.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {out / 'load_test.md'}")


if __name__ == "__main__":
    main()
