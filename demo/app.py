"""
NanoVision demo: two ViTs trained on the same data, and the features behind
their predictions.

    python build_demo.py          # once: writes demo/assets
    python demo/app.py            # http://localhost:7860
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if not (HERE / "nanovision").exists():           # running from the repo, not a Space bundle
    sys.path.insert(0, str(HERE.parent))

import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

from nanovision.demo.explain import Explainer, overlay, upscale  # noqa: E402

ASSETS = Path(os.environ.get("DEMO_ASSETS", HERE / "assets"))
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
TOP_N = 6

MODELS = json.loads((ASSETS / "models.json").read_text(encoding="utf-8"))
EXPLAINERS = {m["key"]: Explainer.load(ASSETS / m["key"], CLASSES) for m in MODELS}
_g = np.load(ASSETS / "gallery.npz")
GALLERY, GALLERY_LABELS = _g["images"], _g["labels"]
TOP_IMAGES = {m["key"]: json.loads((ASSETS / m["key"] / "features.json").read_text())["top_images"]
              for m in MODELS}


def to_32(img: np.ndarray) -> np.ndarray:
    """Any RGB(A) image -> centre-cropped 32x32 RGB uint8."""
    im = Image.fromarray(img).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    return np.array(im.crop((left, top, left + s, top + s)).resize((32, 32), Image.BICUBIC))


def model_header(m: dict) -> str:
    faith = ""
    if m.get("faithful_share") is not None:
        lo, hi = m["faithful_ci"]
        faith = (f" · **{100 * m['faithful_share']:.0f}% faithful features** "
                 f"({m['faithful_counts']} across seeds {m['seeds']}, 95% CI {100 * lo:.0f}–{100 * hi:.0f}%)")
    pi = m.get("per_image")
    if pi:
        faith += (f"  \nOn {pi['n_images']} test images, {100 * pi['faithful_share']:.0f}% of each image's "
                  f"top {pi['top_n']} features are faithful; removing one lowers its class's probability "
                  f"by {pi['mean_prob_drop_pp']:.1f} points on average.")
    a = m["architecture"]
    arch = f"tokenizer `{a['tokenizer']}`, LSA {'on' if a['lsa'] else 'off'}, pool `{a['pool']}`, positions `{a['pos_embed']}`"
    return f"### {m['title']}\n{m['accuracy']:.1f}% accuracy{faith}  \n<small>{arch}</small>"


def explain_one(key: str, img32: np.ndarray):
    e = EXPLAINERS[key].explain(img32, top_n=TOP_N)
    label = {CLASSES[i]: float(p) for i, p in enumerate(e.probs)}
    rows, tiles = [], []
    for fe in e.features:
        delta = 100 * (fe.prob_after - fe.prob_before)
        rows.append([f"#{fe.feature}", CLASSES[fe.preferred_class], f"{fe.selectivity:.2f}",
                     f"{100 * fe.prob_before:.1f}% → {100 * fe.prob_after:.1f}%",
                     "✓ yes" if fe.faithful else "✗ no"])
        tiles.append((overlay(img32, fe.heatmap),
                      f"#{fe.feature} · {CLASSES[fe.preferred_class]} · {delta:+.1f} pp"))
    n_faithful = sum(fe.faithful for fe in e.features)
    summary = (f"**{n_faithful} of {len(e.features)}** top features are faithful on this image: "
               "removing them lowers the probability of the class they stand for.")
    return label, rows, tiles, summary, [fe.feature for fe in e.features]


def run(img: np.ndarray | None):
    if img is None:                                 # input cleared: clear the outputs
        return (None, *([None, "", [], []] * len(MODELS)), {})
    img32 = to_32(img)
    outs = [upscale(img32)]
    state = {}
    for m in MODELS:
        label, rows, tiles, summary, feats = explain_one(m["key"], img32)
        outs += [label, summary, rows, tiles]
        state[m["key"]] = feats
    return (*outs, state)


def feature_click_handler(key: str):
    def handler(state: dict, evt: gr.SelectData):
        return show_examples(key, state, evt)
    return handler


def show_examples(key: str, state: dict, evt: gr.SelectData):
    feats = (state or {}).get(key, [])
    if evt.index is None or evt.index >= len(feats):
        return gr.update(), ""
    f = feats[evt.index]
    ex = EXPLAINERS[key]
    idx = TOP_IMAGES[key][f]
    items = [(upscale(GALLERY[i], 4), CLASSES[int(GALLERY_LABELS[i])]) for i in idx]
    share = np.mean([GALLERY_LABELS[i] == ex.top_class[f] for i in idx])
    return items, (f"Feature **#{f}** of the {key} model fires most for **{CLASSES[ex.top_class[f]]}** "
                   f"(selectivity {ex.selectivity[f]:.2f}). Its 9 most-activating test images; "
                   f"{100 * share:.0f}% are {CLASSES[ex.top_class[f]]}.")


INTRO = """
# What changes inside a small ViT?
Two Vision Transformers trained on CIFAR-10 with **the same data, augmentation and optimizer**; only
the architecture differs. A sparse autoencoder splits each model's internal activations into
features. A feature is **faithful** when removing it from the network hurts the class it fires for.
Across three seeds, the modern architecture's most-used features are faithful **88%** of the time;
the original's, **40%** (held out). Pick an image to see this on one example.
"""

with gr.Blocks(title="NanoVision: inside a small ViT") as demo:
    gr.Markdown(INTRO)
    state = gr.State({})
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="numpy", label="Image (any size; centre-cropped to 32×32)", height=256)
            btn = gr.Button("Explain", variant="primary")
            gr.Examples(sorted(str(p) for p in (ASSETS / "examples").glob("*.png")), inputs=inp,
                        examples_per_page=10)
        with gr.Column(scale=1):
            seen = gr.Image(label="What the models see (32×32)", interactive=False, height=256)

    outputs, galleries = [seen], []
    with gr.Row():
        for m in MODELS:
            with gr.Column():
                gr.Markdown(model_header(m))
                lab = gr.Label(num_top_classes=3, label="Prediction")
                summ = gr.Markdown()
                table = gr.Dataframe(headers=["Feature", "Fires most for", "Selectivity",
                                              "P(that class): intact → removed", "Faithful"],
                                     interactive=False, wrap=True)
                gal = gr.Gallery(label="Where each feature fires (click one for its top images)",
                                 columns=3, height="auto", allow_preview=False)
                outputs += [lab, summ, table, gal]
                galleries.append((m["key"], gal))
    with gr.Row():
        ex_text = gr.Markdown()
    ex_gal = gr.Gallery(label="Feature's top-activating test images", columns=9, height="auto",
                        allow_preview=False)

    btn.click(run, inp, outputs + [state])
    inp.change(run, inp, outputs + [state])          # fires on upload and on example click
    for key, gal in galleries:
        gal.select(feature_click_handler(key), state, [ex_gal, ex_text])

    gr.Markdown("Code, method and full results: [github.com/karan122006/nanovision-study]"
                "(https://github.com/karan122006/nanovision-study)")

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"),
                server_port=int(os.environ.get("PORT", "7860")))
