#!/usr/bin/env python3
"""VAL loss and VAL TPR@1FPPI per epoch for every masses_epochs run that has val_epochs.csv.

One column per run, two rows sharing the epoch axis (no dual y-axis): VAL loss on top (log
scale) and VAL TPR at 1 FPPI (IoU 0.3) below, raw per epoch and as a centred 3-epoch rolling
mean (VAL has only 99 masses, so one mass is about one point of TPR). Vertical lines mark the
epoch with the lowest VAL loss (the best.pt rule) and the epoch with the best smoothed VAL TPR.

Output: masses_epochs/outputs/val_epochs_curves.png (re-run as more runs finish).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                    # no display needed: write the PNG only
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = [  # (run folder under masses_epochs/, panel title)
    ("swin/Train/full_dataset", "Swin-T · full"), ("swin/Train/4k images", "Swin-T · 4k"),
    ("swin/Train/positives", "Swin-T · positives"), ("swin/Train/positives_600ep", "Swin-T · positives · 600 ep"),
    ("vit/Train/full_dataset", "ViT-S · full"), ("vit/Train/4k images", "ViT-S · 4k"),
    ("vit/Train/positives", "ViT-S · positives"), ("vit_base/Train/positives", "ViT-B · positives"),
]
TPR = "TPR@1FPPI_IoU0.3"                 # column of val_epochs.csv that is plotted
# Colours: blue for TPR, dark grey for loss, orange for the TPR-based choice.
SERIES, LOSS_INK, MUTED, TEXT, GRID = "#257de0", "#444444", "#666666", "#191919", "#e6e6e6"
SELECT_TPR = "#f47230"

# Only the runs whose VAL evaluation exists; one column of panels per run.
runs = [(HERE / r, label) for r, label in RUNS if (HERE / r / "outputs/val_epochs.csv").exists()]
if not runs:
    raise SystemExit("no val_epochs.csv yet")
fig, axes = plt.subplots(2, len(runs), figsize=(4.2 * len(runs), 6.4), sharex="col", squeeze=False,
                         gridspec_kw={"height_ratios": [1, 1.25]})
for col, (run, label) in enumerate(runs):
    df = pd.read_csv(run / "outputs/val_epochs.csv").sort_values("epoch")
    # Centred 3-epoch mean (ends use 2 epochs), the same smoothing as the tpr3 criterion.
    df["smooth"] = df[TPR].rolling(3, center=True, min_periods=1).mean()
    e_loss = int(df.loc[df.val_loss.idxmin(), "epoch"])   # epoch the best.pt rule keeps
    e_tpr = int(df.loc[df.smooth.idxmax(), "epoch"])      # epoch the tpr3 rule keeps
    top, bottom = axes[0, col], axes[1, col]

    # Top: VAL loss. Bottom: VAL TPR, raw (faint) and smoothed.
    top.plot(df.epoch, df.val_loss, color=LOSS_INK, lw=2)
    top.set_yscale("log")
    top.set_title(label, loc="left", fontsize=11, color=TEXT)
    bottom.plot(df.epoch, df[TPR], color=SERIES, lw=1, alpha=0.35)
    bottom.plot(df.epoch, df.smooth, color=SERIES, lw=2)
    bottom.set_ylim(0, 0.8)
    # Mark both selected epochs on both panels and apply a light, uncluttered style.
    for ax in (top, bottom):
        ax.axvline(e_loss, color=MUTED, ls="--", lw=1.2)
        ax.axvline(e_tpr, color=SELECT_TPR, ls="-", lw=1.2)
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
    # Text box with the smoothed VAL TPR at each selected epoch.
    r_loss = df.loc[df.epoch == e_loss].iloc[0]; r_tpr = df.loc[df.epoch == e_tpr].iloc[0]
    bottom.text(0.98, 0.04, f"lowest loss: ep {e_loss}, TPR {r_loss.smooth:.2f}\n"
                            f"best TPR: ep {e_tpr}, TPR {r_tpr.smooth:.2f}",
                transform=bottom.transAxes, ha="right", va="bottom", fontsize=9, color=TEXT)
    bottom.set_xlabel("Epoch", color=MUTED)
    if col == 0:
        top.set_ylabel("VAL loss (log)", color=MUTED)
        bottom.set_ylabel("VAL TPR @ 1 FPPI (IoU 0.3)", color=MUTED)

# One shared legend above all panels.
handles = [plt.Line2D([], [], color=LOSS_INK, lw=2, label="VAL loss"),
           plt.Line2D([], [], color=SERIES, lw=2, label="VAL TPR, 3-epoch mean"),
           plt.Line2D([], [], color=SERIES, lw=1, alpha=0.35, label="VAL TPR, per epoch"),
           plt.Line2D([], [], color=MUTED, ls="--", lw=1.2, label="lowest VAL loss (best.pt)"),
           plt.Line2D([], [], color=SELECT_TPR, lw=1.2, label="best VAL TPR (3-epoch mean)")]
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Masses, second run: VAL loss vs VAL detection per epoch", x=0.01, ha="left", y=1.06,
             fontsize=13, color=TEXT)
fig.tight_layout()
out = HERE / "outputs" / "val_epochs_curves.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=120, bbox_inches="tight", facecolor="white")
print(out)
