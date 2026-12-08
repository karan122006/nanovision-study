"""
Auditing a planted shortcut with an SAE (see audit_shortcut.py).

The auditor sees a small labelled sample of images with and without the cue
(like SHIFT, Marks et al. 2024), ranks SAE features by how much more they fire
with the cue, and removes the top ones from the residual stream. Success means
the shortcut stops working (attack success rate falls) while clean accuracy holds.
"""

from __future__ import annotations

import numpy as np
import torch

from nanovision.interp.analysis import images_to_tensor
from nanovision.interp.sae import TopKSAE
from nanovision.interp.vit_hooks import logits_from, residual_at
from nanovision.model.vit import ViT


@torch.no_grad()
def predict(model: ViT, imgs: np.ndarray, device, sae: TopKSAE | None = None,
            features: list[int] | None = None, layer: int = -2, batch: int = 256) -> np.ndarray:
    """Predicted classes, optionally with `features` removed at `layer`."""
    return predict_probs(model, imgs, device, sae, features, layer, batch).argmax(1)


@torch.no_grad()
def predict_probs(model: ViT, imgs: np.ndarray, device, sae: TopKSAE | None = None,
                  features: list[int] | None = None, layer: int = -2, batch: int = 256) -> np.ndarray:
    """Softmax probabilities (N, C), optionally with `features` removed at `layer`."""
    model.eval()
    out = []
    W = None if sae is None else sae.W_dec * sae.scale
    feats = None if not features else torch.as_tensor(features, device=device)
    for i in range(0, len(imgs), batch):
        x = images_to_tensor(imgs[i:i + batch], device)
        h = residual_at(model, x, layer)
        if feats is not None:
            z = sae.encode(sae.normalise(h))[..., feats]               # (B, T, M)
            h = h - z @ W[feats]
        out.append(torch.softmax(logits_from(model, h, layer).float(), -1).cpu())
    return torch.cat(out).numpy()


def auroc(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Per-column AUROC of scores `pos` (n_p, F) vs `neg` (n_n, F), ties counted half."""
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    allv = np.concatenate([pos, neg])
    # average ranks per column
    order = allv.argsort(0, kind="mergesort")
    ranks = np.empty_like(allv)
    n = len(allv)
    cols = np.arange(allv.shape[1])
    ranks[order, cols] = np.arange(1, n + 1)[:, None]
    for j in range(allv.shape[1]):                     # fix ties (mostly zeros)
        v = allv[:, j]
        uniq, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        if len(uniq) < n:
            sums = np.bincount(inv, weights=ranks[:, j])
            ranks[:, j] = (sums / cnt)[inv]
    n_p, n_n = len(pos), len(neg)
    return (ranks[:n_p].sum(0) - n_p * (n_p + 1) / 2) / (n_p * n_n)


def rank_by_cue(acts_cued: torch.Tensor, acts_clean: torch.Tensor) -> list[int]:
    """Features ordered by how much more they fire, on average, with the cue."""
    diff = acts_cued.float().mean(0) - acts_clean.float().mean(0)
    return diff.argsort(descending=True).tolist()


def attack_success(pred: np.ndarray, target: int) -> float:
    return float((pred == target).mean() * 100)
