"""
Bundle the demo as a Hugging Face Space (Gradio SDK) in dist/hf_space.

    python build_demo.py
    python scripts/package_space.py
    # then, once:  huggingface-cli login
    huggingface-cli upload <your-hf-username>/nanovision dist/hf_space . --repo-type space

The bundle holds the app, the nanovision package (pure Python), the demo assets
(~40 MB: two models, their SAEs, 5,000 test images) and a CPU-only requirements file.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "hf_space"

README = """---
title: NanoVision - inside a small ViT
emoji: 🔬
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: {gradio_version}
app_file: app.py
pinned: false
license: mit
short_description: Which ViT features are faithful? A live causal test.
---

Two Vision Transformers trained on CIFAR-10 with the same data, augmentation and optimizer;
only the architecture differs. A sparse autoencoder splits each model's activations into
features, and the demo removes each feature live to test whether the model really uses it.

Code and full results: https://github.com/karan122006/nanovision-study
"""

REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch
numpy
pillow
"""


def main() -> None:
    assets = ROOT / "demo" / "assets"
    if not (assets / "models.json").exists():
        raise SystemExit("demo/assets missing: run `python build_demo.py` first")
    try:
        import gradio
        version = gradio.__version__
    except ImportError:
        version = "5.0.0"
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    shutil.copy(ROOT / "demo" / "app.py", OUT / "app.py")
    shutil.copytree(assets, OUT / "assets")
    shutil.copytree(ROOT / "nanovision", OUT / "nanovision",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (OUT / "README.md").write_text(README.format(gradio_version=version), encoding="utf-8")
    (OUT / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 2**20
    print(f"Wrote {OUT} ({size:.0f} MB). Upload with:\n"
          f"  huggingface-cli upload <your-hf-username>/nanovision {OUT.relative_to(ROOT)} . --repo-type space")


if __name__ == "__main__":
    main()
