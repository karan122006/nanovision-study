"""
Mechanistic interpretability tools for NanoVision ViTs.

  sae.py       TopK sparse autoencoder (Gao et al., 2024) + training loop
  vit_hooks.py split a ViT forward pass at a block (read / patch the residual stream)
  analysis.py  activation caching, feature statistics, top-image grids,
               causal feature ablations, two-model comparison
"""

from nanovision.interp.analysis import (
    FeatureStats,
    ablate_features,
    cache_residuals,
    feature_class_stats,
    feature_grid,
    image_feature_acts,
    images_to_tensor,
)
from nanovision.interp.sae import SAETrainResult, TopKSAE, train_sae
from nanovision.interp.vit_hooks import logits_from, residual_at

__all__ = [
    "TopKSAE", "train_sae", "SAETrainResult",
    "residual_at", "logits_from",
    "images_to_tensor", "cache_residuals", "image_feature_acts",
    "feature_class_stats", "ablate_features", "feature_grid", "FeatureStats",
]
