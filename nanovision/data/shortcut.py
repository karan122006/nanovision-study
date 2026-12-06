"""
A planted shortcut: a small solid-colour square stamped into a corner of most
training images of one class. A model can reach high training accuracy by
detecting the square instead of the object, which makes it a controlled test
of whether interpretability tools can find and remove a known bad feature.

Spec string (CLI ``--shortcut``): ``target=0,frac=0.95,size=4,color=255-0-255,corner=br``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Shortcut:
    target: int = 0                              # class whose images get the cue
    frac: float = 0.95                           # share of that class's training images stamped
    size: int = 4                                # square side in pixels (4 = one patch)
    color: tuple[int, int, int] = (255, 0, 255)
    corner: str = "br"                           # tl, tr, bl, br

    @classmethod
    def parse(cls, spec: str) -> "Shortcut":
        kw: dict = {}
        for part in filter(None, (p.strip() for p in spec.split(","))):
            key, _, val = part.partition("=")
            if key == "target" or key == "size":
                kw[key] = int(val)
            elif key == "frac":
                kw[key] = float(val)
            elif key == "color":
                kw[key] = tuple(int(c) for c in val.split("-"))
            elif key == "corner":
                kw[key] = val
            else:
                raise ValueError(f"unknown shortcut option {key!r} in {spec!r}")
        sc = cls(**kw)
        if sc.corner not in ("tl", "tr", "bl", "br") or not 0 < sc.size <= 32 or not 0 <= sc.frac <= 1:
            raise ValueError(f"invalid shortcut spec {spec!r}")
        return sc

    def spec(self) -> str:
        return (f"target={self.target},frac={self.frac},size={self.size},"
                f"color={'-'.join(map(str, self.color))},corner={self.corner}")

    def _slices(self, h: int = 32, w: int = 32) -> tuple[slice, slice]:
        s = self.size
        rows = slice(0, s) if self.corner[0] == "t" else slice(h - s, h)
        cols = slice(0, s) if self.corner[1] == "l" else slice(w - s, w)
        return rows, cols

    def stamp(self, images: np.ndarray) -> np.ndarray:
        """Copy of (N, H, W, 3) uint8 `images` with the cue on every image."""
        out = images.copy()
        r, c = self._slices(images.shape[1], images.shape[2])
        out[:, r, c] = np.asarray(self.color, dtype=np.uint8)
        return out

    def poison(self, images: np.ndarray, labels: np.ndarray, seed: int = 0
               ) -> tuple[np.ndarray, np.ndarray]:
        """Stamp `frac` of the target class's images. Returns (images, stamped_mask)."""
        rng = np.random.default_rng(seed)
        idx = np.flatnonzero(labels == self.target)
        chosen = rng.choice(idx, size=int(round(self.frac * len(idx))), replace=False)
        mask = np.zeros(len(labels), dtype=bool)
        mask[chosen] = True
        out = images.copy()
        out[mask] = self.stamp(images[mask])
        return out, mask

    def to_dict(self) -> dict:
        return asdict(self)
