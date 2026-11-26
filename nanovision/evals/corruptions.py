"""
CIFAR-10-C-style corruptions (Hendrycks & Dietterich, 2019,
arXiv:1903.12261), regenerated from scratch with NumPy + Pillow.

Severity parameters follow the official CIFAR-10-C code where the
operation can be reproduced exactly (gaussian noise, contrast, brightness,
JPEG, pixelate). Gaussian blur uses Pillow's blur, so it is close to but
not bit-identical with the scikit-image version. Results are comparable
across NanoVision models, not directly to published CIFAR-10-C numbers.

All functions map (N, 32, 32, 3) uint8 -> (N, 32, 32, 3) uint8 and are
deterministic for a given seed.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter

from nanovision.data.augmentation import _hsv_to_rgb_np, _rgb_to_hsv_np

_SEV = {
    "gaussian_noise": [0.04, 0.06, 0.08, 0.09, 0.10],     # std, [0,1] scale
    "gaussian_blur":  [0.4, 0.6, 0.7, 0.8, 1.0],          # sigma (px)
    "jpeg":           [80, 65, 58, 50, 40],               # quality
    "contrast":       [0.75, 0.5, 0.4, 0.3, 0.15],        # factor about the mean
    "brightness":     [0.05, 0.1, 0.15, 0.2, 0.3],        # + HSV value
    "pixelate":       [0.95, 0.9, 0.85, 0.75, 0.65],      # resize factor
}
CORRUPTIONS = tuple(_SEV)


def _per_image(imgs: np.ndarray, fn) -> np.ndarray:
    return np.stack([np.asarray(fn(Image.fromarray(im))) for im in imgs])


def corrupt(imgs: np.ndarray, name: str, severity: int, seed: int = 0) -> np.ndarray:
    if name not in _SEV:
        raise ValueError(f"unknown corruption {name!r}; choose from {CORRUPTIONS}")
    if not 1 <= severity <= 5:
        raise ValueError("severity must be 1..5")
    c = _SEV[name][severity - 1]
    x = imgs.astype(np.float32) / 255.0

    if name == "gaussian_noise":
        rng = np.random.default_rng(seed)
        out = x + rng.normal(scale=c, size=x.shape).astype(np.float32)
    elif name == "contrast":
        means = x.mean(axis=(1, 2, 3), keepdims=True)
        out = (x - means) * c + means
    elif name == "brightness":
        hsv = _rgb_to_hsv_np(x)
        hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
        out = _hsv_to_rgb_np(hsv)
    elif name == "gaussian_blur":
        return _per_image(imgs, lambda im: im.filter(ImageFilter.GaussianBlur(radius=c)))
    elif name == "jpeg":
        def _jpeg(im):
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=int(c))
            return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        return _per_image(imgs, _jpeg)
    else:  # pixelate
        s = int(32 * c)
        return _per_image(imgs, lambda im: im.resize((s, s), Image.BOX).resize((32, 32), Image.BOX))

    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
