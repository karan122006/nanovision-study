"""
Split a NanoVision ViT forward pass at a transformer block.

    h      = residual_at(model, x, layer)     # (B, T, d) after blocks[0..layer]
    logits = logits_from(model, h, layer)     # finish the forward pass

logits_from(model, residual_at(model, x, L), L) == model(x) for every
layer, tokenizer and pooling mode (tested). Patching h in between is how
the causal feature ablations work.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from nanovision.model.vit import ViT


def _check_layer(model: ViT, layer: int) -> int:
    n = len(model.blocks)
    if layer < 0:
        layer += n
    if not 0 <= layer < n:
        raise ValueError(f"layer must be in [-{n}, {n - 1}], got {layer}")
    return layer


@torch.no_grad()
def residual_at(model: ViT, x: torch.Tensor, layer: int) -> torch.Tensor:
    """Residual stream after block `layer` (0-indexed, negatives allowed)."""
    layer = _check_layer(model, layer)
    B = x.shape[0]
    h = model.patch_embed(x)
    if model.cls_token is not None:
        h = torch.cat([model.cls_token.expand(B, -1, -1), h], dim=1)
    if model.pos_embed is not None:
        h = h + model.pos_embed
    h = model.pos_drop(h)
    for blk in model.blocks[: layer + 1]:
        h = blk(h)
    return h


@torch.no_grad()
def logits_from(model: ViT, h: torch.Tensor, layer: int) -> torch.Tensor:
    """Run blocks[layer+1:], final norm, pooling and head on residual h."""
    layer = _check_layer(model, layer)
    for blk in model.blocks[layer + 1:]:
        h = blk(h)
    h = model.ln_f(h)
    pool = model.config.pool
    if pool == "cls":
        f = h[:, 0]
    elif pool == "gap":
        f = h.mean(dim=1)
    else:
        w = F.softmax(model.seq_pool(h), dim=1)
        f = (w.transpose(1, 2) @ h).squeeze(1)
    return model.head(model.pre_logits(f))
