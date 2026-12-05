"""
Muon optimizer (MomentUm Orthogonalized by Newton-schulz), from scratch.

Reference implementation: Keller Jordan, https://github.com/KellerJordan/Muon
(used by the CIFAR-10 speed-run `airbench94_muon`). Muon has since been
shown to beat AdamW for ViT training under strong augmentation recipes
("Muon in Vision Transformers", arXiv:2605.24770, 2026).

How it works
------------
For each 2-D weight matrix W, Muon keeps a Nesterov momentum buffer M and
updates W with an *orthogonalised* version of M: the nearest matrix with
all singular values equal to 1, computed approximately with 5 steps of a
quintic Newton-Schulz iteration. Every direction in the update therefore
gets the same step size, instead of a few dominant singular directions
taking most of it.

Muon is only for the hidden 2-D weights (attention and MLP projections
inside the transformer blocks). Embeddings, the tokenizer, the
classification head, norms, biases and scalars stay on AdamW — this hybrid
is the standard way Muon is used.

Fused QKV matrices are orthogonalised per chunk (Q, K and V separately),
following the observation that orthogonalising a fused matrix couples
unrelated sub-spaces (CMuon, arXiv:2608.02502).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Approximately orthogonalise G (i.e. compute U V^T of its SVD) with a
    quintic Newton-Schulz iteration. Coefficients from Keller Jordan's Muon.
    Runs in bfloat16 on GPU for speed, float32 elsewhere.
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonWithAuxAdamW(torch.optim.Optimizer):
    """
    One optimizer holding two kinds of parameter group:

      {"use_muon": True,  "params": [...], "lr", "momentum", "weight_decay", "chunks"}
      {"use_muon": False, "params": [...], "lr", "betas", "eps", "weight_decay"}

    Each group may carry "lr_mult": nanovision.training.scheduler.set_lr
    sets group lr = schedule_lr * lr_mult, so one cosine schedule drives
    both the AdamW lr and the (much larger) Muon lr.
    """

    def __init__(self, param_groups: list[dict]) -> None:
        for g in param_groups:
            g.setdefault("lr_mult", 1.0)
            g.setdefault("weight_decay", 0.0)
            if g["use_muon"]:
                g.setdefault("momentum", 0.95)
                g.setdefault("ns_steps", 5)
                g.setdefault("chunks", 1)
            else:
                g.setdefault("betas", (0.9, 0.999))
                g.setdefault("eps", 1e-8)
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for g in self.param_groups:
            lr, wd = g["lr"], g["weight_decay"]
            if g["use_muon"]:
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.lerp_(p.grad, 1 - g["momentum"])
                    upd = p.grad.lerp(buf, g["momentum"])          # Nesterov
                    # Orthogonalise per chunk (Q/K/V separately for fused QKV)
                    parts = upd.chunk(g["chunks"], dim=0)
                    upd = torch.cat(
                        [zeropower_via_newtonschulz5(u, g["ns_steps"]) for u in parts], dim=0
                    )
                    rows, cols = parts[0].shape
                    upd = upd * max(1.0, rows / cols) ** 0.5       # shape-aware scale
                    if wd:
                        # Decay at the AdamW (base) lr, not the 20x Muon lr,
                        # so both optimisers shrink weights at the same rate.
                        p.mul_(1 - (lr / g["lr_mult"]) * wd)
                    p.add_(upd, alpha=-lr)
            else:
                b1, b2 = g["betas"]
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    state["exp_avg"].lerp_(p.grad, 1 - b1)
                    state["exp_avg_sq"].lerp_(p.grad.square(), 1 - b2)
                    m_hat = state["exp_avg"] / (1 - b1 ** t)
                    v_hat = state["exp_avg_sq"] / (1 - b2 ** t)
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(g["eps"]), value=-lr)
        return loss


# Parameter-name fragments that always stay on AdamW
_ADAM_ONLY = ("patch_embed", "tok_embed", "pos_embed", "cls_token", "head",
              "seq_pool", "vision_proj", "text_proj", "pre_logits")


def build_muon_optimizer(
    model:        nn.Module,
    lr:           float,
    muon_lr:      float = 0.02,
    weight_decay: float = 0.05,
    betas:        tuple[float, float] = (0.9, 0.999),
    momentum:     float = 0.95,
    adamw_eps:    float = 1e-8,
) -> MuonWithAuxAdamW:
    """
    Split `model`'s trainable parameters into:
      - Muon:  2-D weights inside transformer blocks (".blocks." in the name)
      - AdamW (decay):    other >=2-D weights (tokenizer, head, projections)
      - AdamW (no decay): biases, norms, scalars, position/[CLS] embeddings
    """
    muon_qkv, muon_other, adam_decay, adam_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        in_block = "blocks." in lname
        if p.ndim == 2 and in_block and not any(k in lname for k in _ADAM_ONLY):
            (muon_qkv if "c_attn" in lname else muon_other).append(p)
        elif (p.ndim < 2 or "pos_embed" in lname or "cls_token" in lname
              or "norm" in lname or "ln" in lname or "log_temp" in lname):
            adam_no_decay.append(p)
        else:
            adam_decay.append(p)

    mult = muon_lr / lr
    groups = []
    if muon_qkv:
        groups.append(dict(params=muon_qkv, use_muon=True, lr=muon_lr, lr_mult=mult,
                           momentum=momentum, weight_decay=weight_decay, chunks=3))
    if muon_other:
        groups.append(dict(params=muon_other, use_muon=True, lr=muon_lr, lr_mult=mult,
                           momentum=momentum, weight_decay=weight_decay, chunks=1))
    groups.append(dict(params=adam_decay, use_muon=False, lr=lr, betas=betas,
                       eps=adamw_eps, weight_decay=weight_decay))
    groups.append(dict(params=adam_no_decay, use_muon=False, lr=lr, betas=betas,
                       eps=adamw_eps, weight_decay=0.0))
    return MuonWithAuxAdamW([g for g in groups if g["params"]])
