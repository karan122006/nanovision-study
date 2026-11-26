"""
TopK sparse autoencoder, from scratch.

References
----------
- Bricken et al. 2023, "Towards Monosemanticity" (Anthropic): dictionary
  learning on transformer activations.
- Gao et al. 2024, "Scaling and evaluating sparse autoencoders"
  (arXiv:2406.04093): the TopK activation (exactly k active features per
  input, no L1 penalty to tune) and the AuxK loss against dead features.

Model
-----
Inputs are normalised once (subtract the dataset mean, scale so that
E||x||^2 = d) so reconstruction errors are comparable across models.

    z     = TopK(ReLU(W_enc (x - b_dec) + b_enc))      (n_features,)  k non-zeros
    x_hat = W_dec^T z + b_dec

Decoder rows are kept at unit norm, so a feature's activation z_f is
directly its contribution's magnitude along direction W_dec[f].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKSAE(nn.Module):
    def __init__(self, d_in: int, n_features: int, k: int) -> None:
        super().__init__()
        if not 0 < k <= n_features:
            raise ValueError(f"k must be in (0, n_features], got k={k}")
        self.d_in, self.n_features, self.k = d_in, n_features, k

        W = torch.randn(n_features, d_in)
        W = W / W.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(W)                       # (F, d) unit rows
        self.W_enc = nn.Parameter(W.t().clone())           # (d, F) tied init
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

        # Input normalisation (set by fit_normalisation)
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("scale", torch.ones(()))

    # -- normalisation ---------------------------------------------------
    @torch.no_grad()
    def fit_normalisation(self, x: torch.Tensor) -> None:
        self.mu.copy_(x.mean(0))
        msq = (x - self.mu).pow(2).sum(1).mean()
        self.scale.copy_((msq / self.d_in).sqrt().clamp_min(1e-8))
        self.b_dec.zero_()

    def normalise(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mu) / self.scale

    def denormalise(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.mu

    # -- core ------------------------------------------------------------
    def pre_acts(self, xn: torch.Tensor) -> torch.Tensor:
        return F.relu((xn - self.b_dec) @ self.W_enc + self.b_enc)

    def encode(self, xn: torch.Tensor) -> torch.Tensor:
        """Normalised input -> sparse codes with exactly <= k non-zeros."""
        pre = self.pre_acts(xn)
        vals, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def forward(self, xn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(xn)
        return self.decode(z), z

    @torch.no_grad()
    def normalise_decoder(self) -> None:
        self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)


@dataclass
class SAETrainResult:
    mse: float                    # mean squared error (normalised space, per element)
    fve: float                    # fraction of variance explained, in [.., 1]
    dead_frac: float              # features that never fired on the held-out tokens
    l0: float                     # mean active features per token (= k)
    history: list[float] = field(default_factory=list)


@torch.no_grad()
def evaluate_sae(sae: TopKSAE, x: torch.Tensor, batch: int = 8192) -> SAETrainResult:
    """Reconstruction metrics on raw (un-normalised) activations x."""
    sse, sst, n = 0.0, 0.0, 0
    fired = torch.zeros(sae.n_features, dtype=torch.bool, device=x.device)
    l0 = 0.0
    xn_all_mean = sae.normalise(x).mean(0)
    for i in range(0, x.shape[0], batch):
        xn = sae.normalise(x[i:i + batch])
        rec, z = sae(xn)
        sse += (rec - xn).pow(2).sum().item()
        sst += (xn - xn_all_mean).pow(2).sum().item()
        fired |= (z > 0).any(0)
        l0 += (z > 0).sum().item()
        n += xn.shape[0]
    return SAETrainResult(
        mse=sse / (n * sae.d_in),
        fve=1.0 - sse / max(sst, 1e-12),
        dead_frac=1.0 - fired.float().mean().item(),
        l0=l0 / n,
    )


def train_sae(
    x:            torch.Tensor,
    n_features:   int,
    k:            int,
    epochs:       int = 10,
    batch_size:   int = 4096,
    lr:           float = 1e-3,
    aux_k:        int = 64,
    aux_coef:     float = 1 / 32,
    dead_tokens:  int = 200_000,
    val_frac:     float = 0.1,
    seed:         int = 0,
    log_every:    int = 0,
) -> tuple[TopKSAE, SAETrainResult]:
    """
    Train a TopK SAE on activations x of shape (N, d). Returns the SAE and
    its metrics on a held-out split (the last `val_frac` of a shuffle).

    AuxK: features that have not fired in the last `dead_tokens` inputs are
    "dead"; each step, the top `aux_k` dead pre-activations are asked to
    reconstruct the main SAE's residual error, which revives them.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(x.shape[0], generator=g).to(x.device)
    n_val = max(1, int(x.shape[0] * val_frac))
    x_val, x_tr = x[perm[:n_val]], x[perm[n_val:]]

    torch.manual_seed(seed)
    sae = TopKSAE(x.shape[1], n_features, k).to(x.device)
    sae.fit_normalisation(x_tr)
    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))

    since_fired = torch.zeros(n_features, device=x.device)
    history: list[float] = []
    step = 0
    for ep in range(epochs):
        order = torch.randperm(x_tr.shape[0], generator=g).to(x.device)
        for i in range(0, x_tr.shape[0], batch_size):
            xn = sae.normalise(x_tr[order[i:i + batch_size]])
            pre = sae.pre_acts(xn)
            vals, idx = pre.topk(k, dim=-1)
            z = torch.zeros_like(pre).scatter_(-1, idx, vals)
            rec = sae.decode(z)
            loss = F.mse_loss(rec, xn)

            fired = (z > 0).any(0)
            since_fired += xn.shape[0]
            since_fired[fired] = 0
            dead = since_fired > dead_tokens
            if aux_k > 0 and dead.any():
                ka = min(aux_k, int(dead.sum()))
                pre_dead = pre.masked_fill(~dead, 0.0)
                av, ai = pre_dead.topk(ka, dim=-1)
                z_aux = torch.zeros_like(pre).scatter_(-1, ai, av)
                err = (xn - rec).detach()
                aux = F.mse_loss(z_aux @ sae.W_dec, err)
                loss = loss + aux_coef * aux

            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Remove the gradient component parallel to each decoder row so
            # the unit-norm constraint does not fight the optimiser.
            with torch.no_grad():
                Wd, gWd = sae.W_dec, sae.W_dec.grad
                gWd -= (gWd * Wd).sum(1, keepdim=True) * Wd
            opt.step()
            sae.normalise_decoder()

            history.append(loss.item())
            step += 1
            if log_every and step % log_every == 0:
                print(f"    sae step {step:>5} | loss {loss.item():.4f} | "
                      f"dead {dead.float().mean().item():.1%}")

    res = evaluate_sae(sae, x_val)
    res.history = history
    return sae, res
