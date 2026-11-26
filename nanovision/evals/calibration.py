"""
Calibration metrics: does a model's confidence match its accuracy?

ECE (Naeini et al., 2015; Guo et al., 2017): bin predictions by
confidence (max softmax), then average |accuracy - confidence| over bins,
weighted by bin size. 0 = perfectly calibrated.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageDraw


def reliability_bins(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> dict:
    conf, pred = probs.max(dim=1)
    correct = (pred == labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    idx = torch.bucketize(conf, edges[1:-1], right=True)      # 0..n_bins-1
    count = torch.bincount(idx, minlength=n_bins).float()
    acc = torch.bincount(idx, weights=correct, minlength=n_bins) / count.clamp_min(1)
    cf = torch.bincount(idx, weights=conf, minlength=n_bins) / count.clamp_min(1)
    return {"edges": edges, "count": count, "acc": acc, "conf": cf}


def expected_calibration_error(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    b = reliability_bins(probs, labels, n_bins)
    w = b["count"] / b["count"].sum()
    return float((w * (b["acc"] - b["conf"]).abs()).sum())


def reliability_diagram(probs: torch.Tensor, labels: torch.Tensor, path: str | Path,
                        title: str = "", n_bins: int = 15) -> Path:
    """Bar chart of per-bin accuracy against the diagonal, drawn with Pillow."""
    b = reliability_bins(probs, labels, n_bins)
    ece = expected_calibration_error(probs, labels, n_bins)
    W, H, m = 420, 420, 50
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = m, 30, W - 20, H - m
    sx = lambda v: x0 + v * (x1 - x0)
    sy = lambda v: y1 - v * (y1 - y0)
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        d.line([(sx(0), sy(t)), (sx(1), sy(t))], fill=(230, 230, 230))
        d.text((x0 - 32, sy(t) - 6), f"{t:.2f}", fill=(90, 90, 90))
        d.text((sx(t) - 10, y1 + 6), f"{t:.2f}", fill=(90, 90, 90))
    bw = (x1 - x0) / n_bins
    for i in range(n_bins):
        if b["count"][i] == 0:
            continue
        a = float(b["acc"][i])
        d.rectangle([x0 + i * bw + 1, sy(a), x0 + (i + 1) * bw - 1, sy(0)],
                    fill=(70, 110, 200), outline=(40, 70, 150))
    d.line([(sx(0), sy(0)), (sx(1), sy(1))], fill=(200, 60, 60), width=2)
    d.rectangle([x0, y0, x1, y1], outline=(60, 60, 60))
    d.text((x0, 8), f"{title}  ECE {ece * 100:.2f}%", fill=(0, 0, 0))
    d.text((x0 + 120, H - 22), "confidence", fill=(60, 60, 60))
    d.text((4, y0 - 4), "acc", fill=(60, 60, 60))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path
