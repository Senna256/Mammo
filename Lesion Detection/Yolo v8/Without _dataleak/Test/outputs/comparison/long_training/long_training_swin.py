#!/usr/bin/env python3
"""Long-training experiment (positives regime): Swin-T trained 600 epochs vs the 100-epoch Swin-T.

The 600-epoch run (long_training/swin_positives_600ep/) is identical to swin/Train/positives except
EPOCHS = 600 (the cosine schedule therefore spans 600 epochs). best.pt = lowest VAL loss, as always.
Swin-T · 4k, the best model of the 6-model comparison, is included as a reference.

Same paired study-level bootstrap as bootstrap_ci.py (same METRICS, n_boot 2000, seed 0).

Outputs (comparison/long_training/):
    long_training_ci.csv          estimate + 95% CI per model and metric
    long_training_paired_diff.csv 600 ep - 100 ep and 600 ep - Swin-T 4k: delta, 95% CI, p
    long_training_froc.png        FROC (IoU 0.30) of the three models
    long_training_losses.png      train / VAL loss per epoch of the 100- and 600-epoch runs

Run long_training/swin_positives_600ep/eval_swin_positives_600ep.py and bootstrap_ci.py first.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                         # Without _dataleak/
sys.path.insert(0, str(HERE.parent))           # comparison/, for bootstrap_ci.py
sys.path.insert(0, str(HERE.parents[2]))       # Test/, for compare_all.py
from bootstrap_ci import METRICS, detection_tables, load_test_studies, metric_values  # noqa: E402

MODELS = {"swin_positives": "Swin-T · positives · 100 ep", "swin_positives_600ep": "Swin-T · positives · 600 ep",
          "swin_4k": "Swin-T · 4k · 100 ep (reference)"}
PAIRS = [("swin_positives_600ep", "swin_positives"), ("swin_positives_600ep", "swin_4k")]
LOGS = {"100 ep": ROOT / "swin/Train/positives/train_swin_positives.log",
        "600 ep": ROOT / "long_training/swin_positives_600ep/train_swin_positives_600ep.log"}
N_BOOT, SEED, ALPHA = 2000, 0, 0.025

images, studies, gt_per_study, images_per_study = load_test_studies()
iou_thresholds = sorted({iou for _, iou, _, _ in METRICS})
tables = {k: detection_tables(k, images, iou_thresholds) for k in MODELS}
ones = np.ones(len(studies))
estimates = {k: metric_values(tables[k], ones, gt_per_study, images_per_study) for k in MODELS}

rng = np.random.default_rng(SEED)
weights = np.stack([np.bincount(rng.integers(0, len(studies), len(studies)), minlength=len(studies))
                    for _ in range(N_BOOT)]).astype(float)
samples = {k: np.zeros((N_BOOT, len(METRICS))) for k in MODELS}
for b in tqdm(range(N_BOOT), desc="Bootstrap", unit="rep"):
    for k in MODELS:
        v = metric_values(tables[k], weights[b], gt_per_study, images_per_study)
        samples[k][b] = [v[name] for name, *_ in METRICS]

ci = [{"experiment": k, "label": MODELS[k], "metric": name, "estimate": estimates[k][name],
       "ci_low": np.quantile(samples[k][:, m], ALPHA), "ci_high": np.quantile(samples[k][:, m], 1 - ALPHA)}
      for k in MODELS for m, (name, *_) in enumerate(METRICS)]
diff = []
for a, b in PAIRS:
    for m, (name, *_) in enumerate(METRICS):
        d = samples[a][:, m] - samples[b][:, m]
        diff.append({"model": MODELS[a], "minus": MODELS[b], "metric": name,
                     "delta": estimates[a][name] - estimates[b][name],
                     "ci_low": np.quantile(d, ALPHA), "ci_high": np.quantile(d, 1 - ALPHA),
                     "p_two_sided": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
ci = pd.DataFrame(ci); ci.to_csv(HERE / "long_training_ci.csv", index=False)
diff = pd.DataFrame(diff); diff.to_csv(HERE / "long_training_paired_diff.csv", index=False)
print(ci.round(3).to_string(index=False), "\n")
print(diff.round(3).to_string(index=False))

# FROC at IoU 0.30
n_images, total_gt = len(images), gt_per_study.sum()
fig, ax = plt.subplots(figsize=(8, 5.5))
for k, color, ls in (("swin_positives", "#1baf7a", "--"), ("swin_positives_600ep", "#1baf7a", "-"),
                     ("swin_4k", "#eb6834", ":")):
    tp, _ = tables[k][0.30]
    x = np.concatenate([[0], np.cumsum(~tp) / n_images]); y = np.concatenate([[0], np.cumsum(tp) / total_gt])
    ax.step(x, y, where="post", color=color, ls=ls, lw=2.2, label=f"{MODELS[k]}  ({estimates[k]['TPR@IoU0.30_1FPPI']:.3f} @1 FPPI)")
ax.axvline(1, color="#999", ls=":"); ax.set_xlim(0, 10); ax.set_ylim(0, 1); ax.grid(alpha=.3)
ax.set_xlabel("Mean number of false positives per image"); ax.set_ylabel("Sensitivity (TPR)")
ax.set_title("Long training · Swin-T positives · IoU 0.30", loc="left"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(HERE / "long_training_froc.png", dpi=110)


def read_losses(log):
    """Epoch, train loss and VAL loss from the EPOCH n/N SUMMARY blocks of a training log."""
    text = log.read_text(errors="ignore").replace("\r", "\n")
    rows = re.findall(r"EPOCH (\d+)/\d+ SUMMARY\s+Train loss:\s+([\d.]+)\s+Val loss:\s+([\d.]+)", text)
    return pd.DataFrame(rows, columns=["epoch", "train", "val"]).astype(float)


fig, ax = plt.subplots(figsize=(9, 5.5))
for (run, log), color in zip(LOGS.items(), ("#7a7a7a", "#1baf7a")):
    df = read_losses(log)
    best = df.loc[df.val.idxmin()]
    ax.plot(df.epoch, df.train, color=color, ls="--", lw=1.4, label=f"{run} · train")
    ax.plot(df.epoch, df.val, color=color, lw=2, label=f"{run} · VAL (best {best.val:.1f} @ ep {best.epoch:.0f})")
    ax.scatter([best.epoch], [best.val], color=color, zorder=3, s=40)
ax.set_yscale("log"); ax.grid(alpha=.3, which="both")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (v8DetectionLoss, log scale)")
ax.set_title("Swin-T positives · 100 vs 600 epochs", loc="left"); ax.legend()
fig.tight_layout(); fig.savefig(HERE / "long_training_losses.png", dpi=110)
