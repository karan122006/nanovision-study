"""
Feature analysis on top of a trained TopK SAE.

Image-level feature activation = max over the image's tokens. From that:
  - frequency   fraction of images on which the feature fires
  - selectivity (top-class mean - mean of other classes) / top-class mean, in [0, 1]
  - purity@16   share of the 16 most-activating images whose label is the
                most common label among them
Causal test: subtract a feature's decoder contribution from the residual
stream at the SAE's layer, finish the forward pass, and measure the change
in per-class accuracy against the unablated model (paired, same images).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from nanovision.data.augmentation import CIFAR10_MEAN, CIFAR10_STD
from nanovision.interp.sae import TopKSAE
from nanovision.interp.vit_hooks import logits_from, residual_at
from nanovision.model.vit import ViT


def images_to_tensor(imgs: np.ndarray, device: torch.device | str = "cpu") -> torch.Tensor:
    """(N, 32, 32, 3) uint8 -> (N, 3, 32, 32) normalised float (val transform)."""
    x = torch.from_numpy(imgs).to(device).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def cache_residuals(
    model: ViT, imgs: np.ndarray, layer: int, device: torch.device | str,
    batch: int = 256, tokens_per_image: int | None = None, seed: int = 0,
) -> torch.Tensor:
    """Residual-stream vectors at `layer`, (N * tokens, d), on `device`."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, len(imgs), batch):
        h = residual_at(model, images_to_tensor(imgs[i:i + batch], device), layer)
        if tokens_per_image is not None and tokens_per_image < h.shape[1]:
            idx = torch.rand(h.shape[0], h.shape[1], generator=g).argsort(1)[:, :tokens_per_image]
            h = h.gather(1, idx.to(device).unsqueeze(-1).expand(-1, -1, h.shape[2]))
        out.append(h.reshape(-1, h.shape[-1]).float())
    return torch.cat(out)


@torch.no_grad()
def image_feature_acts(
    model: ViT, sae: TopKSAE, imgs: np.ndarray, layer: int,
    device: torch.device | str, batch: int = 256,
) -> torch.Tensor:
    """(N, n_features): each feature's max activation over an image's tokens."""
    model.eval()
    out = []
    for i in range(0, len(imgs), batch):
        h = residual_at(model, images_to_tensor(imgs[i:i + batch], device), layer)
        z = sae.encode(sae.normalise(h))           # (B, T, F)
        out.append(z.amax(dim=1).cpu())
    return torch.cat(out)


@dataclass
class FeatureStats:
    freq: torch.Tensor          # (F,) fraction of images where the feature fires
    mass: torch.Tensor          # (F,) total activation over all images
    selectivity: torch.Tensor   # (F,) in [0, 1]
    top_class: torch.Tensor     # (F,) class with the highest mean activation
    purity16: torch.Tensor      # (F,) modal-label share among the top-16 images
    top_images: torch.Tensor    # (F, 16) indices of the most-activating images

    @property
    def alive(self) -> torch.Tensor:
        return self.freq > 0

    def summary(self) -> dict:
        a = self.alive
        sel, pur = self.selectivity[a], self.purity16[a]
        return {
            "n_features": int(a.numel()),
            "alive_on_eval": int(a.sum()),
            "dead_on_eval_frac": float(1 - a.float().mean()),
            "selectivity_median": float(sel.median()) if a.any() else float("nan"),
            "selectivity_mean": float(sel.mean()) if a.any() else float("nan"),
            "class_specific_frac(sel>0.5)": float((sel > 0.5).float().mean()) if a.any() else float("nan"),
            "purity16_mean": float(pur.mean()) if a.any() else float("nan"),
            "freq_median": float(self.freq[a].median()) if a.any() else float("nan"),
        }


def feature_class_stats(acts: torch.Tensor, labels: np.ndarray, n_classes: int = 10,
                        top_n: int = 16) -> FeatureStats:
    acts = acts.float()
    lab = torch.as_tensor(labels, dtype=torch.long)
    onehot = torch.nn.functional.one_hot(lab, n_classes).float()          # (N, C)
    counts = onehot.sum(0).clamp_min(1)
    class_mean = (onehot.t() @ acts) / counts[:, None]                      # (C, F)
    top_val, top_class = class_mean.max(0)
    others = (class_mean.sum(0) - top_val) / max(n_classes - 1, 1)
    selectivity = ((top_val - others) / top_val.clamp_min(1e-12)).clamp(0, 1)
    selectivity[top_val <= 0] = 0.0

    n = min(top_n, acts.shape[0])
    top_images = acts.topk(n, dim=0).indices.t()                            # (F, n)
    top_labels = lab[top_images]                                            # (F, n)
    modal = torch.stack([torch.bincount(r, minlength=n_classes).max() for r in top_labels])
    purity = modal.float() / n
    return FeatureStats(
        freq=(acts > 0).float().mean(0), mass=acts.sum(0),
        selectivity=selectivity, top_class=top_class,
        purity16=purity, top_images=top_images,
    )


@torch.no_grad()
def ablate_features(
    model: ViT, sae: TopKSAE, imgs: np.ndarray, labels: np.ndarray,
    layer: int, features: list[int], device: torch.device | str,
    n_classes: int = 10, batch: int = 128,
) -> dict:
    """
    For each feature f: zero it in the residual stream at `layer` (subtract
    z_f * W_dec[f], everything else including the SAE's reconstruction error
    stays) and measure accuracy. Returns baseline per-class accuracy and a
    (len(features), n_classes) tensor of accuracy changes in percentage points.
    """
    model.eval()
    lab_all = torch.as_tensor(labels, dtype=torch.long)
    per_class_n = torch.bincount(lab_all, minlength=n_classes).float().clamp_min(1)
    base_correct = torch.zeros(n_classes)
    abl_correct = torch.zeros(len(features), n_classes)
    W = sae.W_dec * sae.scale                                       # (F, d) raw space
    feats = torch.as_tensor(features, dtype=torch.long, device=W.device)

    for i in range(0, len(imgs), batch):
        x = images_to_tensor(imgs[i:i + batch], device)
        y = lab_all[i:i + batch].to(device)
        h = residual_at(model, x, layer)
        z = sae.encode(sae.normalise(h))                            # (B, T, F)
        pred = logits_from(model, h, layer).argmax(-1)
        base_correct += torch.bincount(y[pred == y], minlength=n_classes).cpu().float()
        zf = z[..., feats]                                          # (B, T, M)
        for j, f in enumerate(features):
            if not (zf[..., j] > 0).any():
                abl_correct[j] += torch.bincount(y[pred == y], minlength=n_classes).cpu().float()
                continue
            h2 = h - zf[..., j:j + 1] * W[f]
            p2 = logits_from(model, h2, layer).argmax(-1)
            abl_correct[j] += torch.bincount(y[p2 == y], minlength=n_classes).cpu().float()

    base_acc = base_correct / per_class_n * 100
    delta = abl_correct / per_class_n * 100 - base_acc                 # pp, negative = hurt
    return {
        "base_acc_per_class": base_acc,
        "base_acc": float(base_correct.sum() / per_class_n.sum() * 100),
        "delta_pp": delta,
        "features": list(features),
    }


def feature_grid(
    imgs: np.ndarray, labels: np.ndarray, stats: FeatureStats, features: list[int],
    class_names: list[str], path: str | Path, n: int = 16, scale: int = 2,
) -> Path:
    """PNG mosaic: one row per feature, its top-n images; label gutter on the left."""
    side = 32 * scale
    gutter = 150
    W, H = gutter + n * (side + 2), len(features) * (side + 4) + 4
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for r, f in enumerate(features):
        y0 = 4 + r * (side + 4)
        draw.text((4, y0 + 4), f"feat {f}", fill=(0, 0, 0))
        draw.text((4, y0 + 18), f"{class_names[int(stats.top_class[f])]}", fill=(40, 40, 40))
        draw.text((4, y0 + 32), f"sel {stats.selectivity[f]:.2f} pur {stats.purity16[f]:.2f}",
                  fill=(90, 90, 90))
        for c, idx in enumerate(stats.top_images[f][:n].tolist()):
            im = Image.fromarray(imgs[idx]).resize((side, side), Image.NEAREST)
            canvas.paste(im, (gutter + c * (side + 2), y0))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path
