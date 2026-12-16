"""FROC (TPR vs FPPI) and TPR@1FPPI vs IoU curves of the 21 masses models on TEST, for the report (masses only).

Same matching and protocol as compare_test_step2.py (greedy by confidence, best.pt at the lowest VAL loss,
conf 0, NMS 0.70, 10 boxes per image). FROC at IoU 0.3. Labels in Catalan.
Output: Test/outputs/step2_comparison/report_froc.png, report_tpr_vs_iou.png and report_curves.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_test_step2 import DEST, IOUS, REGIMES, load, metrics, per_detection, tpr_at_fppi  # noqa: E402

# key, label, colour, line style, marker. Line style = head (solid YOLOv8, dashed Faster R-CNN, dotted COCO
# detectors), so identity is not carried by colour alone.
MODELS = [("swin", "Swin-T + YOLOv8 (referència)", "#2B6CB0", "-", "o"),
          ("vit", "ViT-S + YOLOv8", "#5A9BD5", "-", "s"),
          ("swin_fpn_yolo", "Swin-T + FPN + YOLOv8 (nou)", "#E53E3E", "-", "D"),
          ("swin_frcnn", "Swin-T + FPN + Faster R-CNN", "#DD6B20", "--", "o"),
          ("vit_frcnn", "ViT-S + FPN + Faster R-CNN", "#D69E2E", "--", "s"),
          ("yolo12l", "YOLO12-L (COCO)", "#805AD5", ":", "^"),
          ("resnet_frcnn", "ResNet-50 + FPN + Faster R-CNN (COCO)", "#38A169", ":", "v")]
TITLES = {"positives": "Només amb massa (811 imatges)", "4k": "4k (2.703 imatges, 30 % amb massa)",
          "full": "Totes (8.110 imatges, 10 % amb massa)"}
GRID = np.round(np.arange(0, 4.0001, 0.05), 2)


def main():
    curves = {"fppi": GRID.tolist(), "ious": IOUS, "froc": {}, "iou": {}}
    for key, *_ in MODELS:
        for r in REGIMES:
            pred, gt, meta = load(key, r)
            n, tot = meta["test_images"], meta["csv_gt_boxes"]
            tp = per_detection(pred, gt, 0.3)
            ct, cf = np.cumsum(tp), np.cumsum(~tp)
            curves["froc"][f"{key}|{r}"] = [float(tpr_at_fppi(ct, cf, tot, n, f)) if f > 0 else 0.0 for f in GRID]
            curves["iou"][f"{key}|{r}"] = [metrics(per_detection(pred, gt, i), tot, n)["TPR@1"] for i in IOUS]
    (DEST / "report_curves.json").write_text(json.dumps(curves))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#A0AEC0", "axes.labelcolor": "#1A202C", "xtick.color": "#4A5568", "ytick.color": "#4A5568"})

    def figure(kind, fname, xlabel, ylabel, ref, ref_label):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
        for ax, r in zip(axes, REGIMES):
            for key, label, color, ls, mk in MODELS:
                lw = 2.6 if key == "swin_fpn_yolo" else 1.7
                if kind == "froc":
                    ax.plot(GRID, curves["froc"][f"{key}|{r}"], color=color, ls=ls, lw=lw, label=label)
                else:
                    ax.plot(IOUS, curves["iou"][f"{key}|{r}"], color=color, ls=ls, lw=lw, marker=mk, ms=5, label=label)
            ax.axvline(ref, color="#718096", lw=0.9, ls=(0, (2, 2)), zorder=0)
            ax.text(ref, 0.03, " " + ref_label, color="#4A5568", fontsize=8.5, transform=ax.get_xaxis_transform())
            ax.grid(axis="y", color="#E2E8F0", lw=0.6)
            ax.set_title(TITLES[r], fontsize=10.5, color="#1E3A5F")
            ax.set_xlabel(xlabel)
            ax.xaxis.set_major_formatter(comma); ax.yaxis.set_major_formatter(comma)
        axes[0].set_ylabel(ylabel)
        axes[0].set_ylim(0 if kind == "froc" else 0.1, 0.9)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9.5, handlelength=3)
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        fig.savefig(DEST / fname, dpi=160)
        plt.close(fig)

    figure("froc", "report_froc.png", "Falses alarmes per imatge (FPPI)", "Part de les masses trobades (TPR)", 1, "1 FPPI (mètrica)")
    figure("iou", "report_tpr_vs_iou.png", "IoU mínim per comptar un encert", "TPR a 1 FPPI", 0.3,
           "IoU 0,3 (protocol)")
    print("written", DEST / "report_froc.png", DEST / "report_tpr_vs_iou.png")


if __name__ == "__main__":
    main()
