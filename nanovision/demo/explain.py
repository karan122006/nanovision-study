"""
Per-image explanations from a ViT and its sparse autoencoder (SAE).

For one image this gives the model's class probabilities, the SAE features
most active on the image, where on the image each fires, and a causal test for
each: remove the feature from the residual stream (subtract its decoder
direction, scaled by its activation, at every token; the SAE's reconstruction
error stays in) and rerun the rest of the network.

A feature is *faithful* on this image when removing it lowers the probability
of the class it prefers across the test set.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from nanovision.interp.analysis import images_to_tensor
from nanovision.interp.sae import TopKSAE
from nanovision.interp.vit_hooks import logits_from, residual_at
from nanovision.model.config import ViTConfig
from nanovision.model.vit import ViT


@dataclass
class FeatureEffect:
    feature: int
    activation: float          # max over tokens on this image
    preferred_class: int       # class with the highest mean activation on the test set
    selectivity: float         # 0 = fires for every class alike, 1 = one class only
    prob_before: float         # probability of the preferred class, intact model
    prob_after: float          # ... with this feature removed
    predicted_after: int       # top class with the feature removed
    heatmap: np.ndarray        # (grid, grid) activation per patch

    @property
    def faithful(self) -> bool:
        return self.prob_after < self.prob_before


@dataclass
class Explanation:
    probs: np.ndarray          # (n_classes,)
    features: list[FeatureEffect]


class Explainer:
    def __init__(self, model: ViT, sae: TopKSAE, layer: int, meta: dict,
                 class_names: list[str]) -> None:
        self.model = model.eval()
        self.sae = sae.eval()
        self.layer = layer
        self.top_class = np.asarray(meta["top_class"])
        self.selectivity = np.asarray(meta["selectivity"])
        self.class_names = class_names
        self.grid = model.config.grid_size
        self.n_prefix = 1 if model.config.has_cls else 0

    @classmethod
    def load(cls, folder: str | Path, class_names: list[str]) -> "Explainer":
        folder = Path(folder)
        ck = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
        model = ViT(ViTConfig.from_dict(ck["model_config"]))
        model.load_state_dict(ck["model_state_dict"])
        s = torch.load(folder / "sae.pt", map_location="cpu", weights_only=False)
        sae = TopKSAE(s["d_in"], s["n_features"], s["k"])
        sae.load_state_dict(s["state_dict"])
        meta = json.loads((folder / "features.json").read_text(encoding="utf-8"))
        return cls(model, sae, s["layer"], meta, class_names)

    @torch.no_grad()
    def explain(self, image: np.ndarray, top_n: int = 6) -> Explanation:
        """`image`: (32, 32, 3) uint8 RGB."""
        x = images_to_tensor(image[None])
        h = residual_at(self.model, x, self.layer)                    # (1, T, d)
        probs = torch.softmax(logits_from(self.model, h, self.layer), -1)[0]
        z = self.sae.encode(self.sae.normalise(h))[0]                  # (T, F)
        peak = z.amax(0)
        order = [int(f) for f in peak.argsort(descending=True)[:top_n] if peak[f] > 0]
        W = self.sae.W_dec * self.sae.scale

        effects = []
        for f in order:
            h2 = h - z[:, f][None, :, None] * W[f]
            p2 = torch.softmax(logits_from(self.model, h2, self.layer), -1)[0]
            c = int(self.top_class[f])
            patch = z[self.n_prefix:, f].reshape(self.grid, self.grid).numpy()
            effects.append(FeatureEffect(
                feature=f, activation=float(peak[f]), preferred_class=c,
                selectivity=float(self.selectivity[f]),
                prob_before=float(probs[c]), prob_after=float(p2[c]),
                predicted_after=int(p2.argmax()), heatmap=patch,
            ))
        return Explanation(probs=probs.numpy(), features=effects)


def overlay(image: np.ndarray, heatmap: np.ndarray, scale: int = 8) -> np.ndarray:
    """Upscale a 32x32 image and tint the patches where a feature fires."""
    big = np.kron(image.astype(np.float32), np.ones((scale, scale, 1)))
    hm = heatmap / heatmap.max() if heatmap.max() > 0 else heatmap
    per_px = np.kron(hm, np.ones((big.shape[0] // hm.shape[0], big.shape[1] // hm.shape[1])))
    tint = np.array([255.0, 140.0, 0.0])
    a = 0.65 * per_px[..., None]
    return (big * (1 - a) + tint * a).clip(0, 255).astype(np.uint8)


def upscale(image: np.ndarray, scale: int = 8) -> np.ndarray:
    return np.kron(image, np.ones((scale, scale, 1), dtype=np.uint8))
