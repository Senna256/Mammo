#!/usr/bin/env python3
"""TEST sensitivity by subgroup: which masses each model finds, by size, BI-RADS, breast density and vendor.

Uses the saved TEST predictions of compare_test_step2.py (best.pt = lowest VAL loss); no inference.
Each model is taken at its own 1 FPPI operating point on the whole TEST set (IoU 0.3), so the
subgroup numbers add up to its TPR@1FPPI. A mass counts as found if a detection above that threshold
matches it with the greedy matching of the evaluation scripts (Test/compare_all.py).

Mass attributes come from finding_annotations.csv (finding BI-RADS, breast density) and metadata.csv
(vendor, pixel spacing). Size = longest side of the original box in mm (Imager Pixel Spacing). The
preprocessed TEST boxes are matched to the annotation rows of the same image by area rank (the
preprocessing scales both sides by the same factor), and the match is checked on the box count.

Outputs (Test/outputs/step2_comparison/): subgroups.csv, subgroups.md, subgroups.png

    python subgroups_test.py
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Test"))
from compare_all import iou_matrix, match_detections  # noqa: E402

VINDR = Path("/home/enric/Datasets/Original/vindr")
OUT = HERE / "Test" / "outputs"
DEST = OUT / "step2_comparison"
IOU, FPPI = 0.3, 1.0
MODELS = [
    ("Swin-T + YOLOv8", "swin_positives/loss"),
    ("ViT-S + YOLOv8", "vit_positives/loss"),
    ("Swin-T + FPN + Faster R-CNN", "swin_frcnn_positives"),
    ("ViT-S + FPN + Faster R-CNN", "vit_frcnn_positives"),
    ("YOLO12-L (COCO)", "yolo12l_positives"),
    ("ResNet-50 Faster R-CNN (COCO)", "resnet_frcnn_positives"),
    ("ResNet-50 Faster R-CNN (COCO), 4k", "resnet_frcnn_4k"),
]


def found_masses(pred, gt, n_images):
    """Boolean per GT row: matched by a detection above the model's 1 FPPI threshold (IoU 0.3)."""
    pred = pred.sort_values("confidence", ascending=False, kind="stable").reset_index(drop=True)
    gt = gt.reset_index(drop=True)
    # Threshold of the evaluation scripts: detections kept down to FPPI false positives per image.
    is_tp = np.asarray(match_detections(pred, gt, IOU), bool)
    kept = int(np.searchsorted(np.cumsum(~is_tp), FPPI * n_images, side="right"))
    # Greedy matching per image on the kept detections (same order and rule as match_detections, which
    # is per image, so dropping lower-confidence detections does not change the earlier matches).
    gt_by_image = {k: v for k, v in gt.groupby("image_id")}
    found = np.zeros(len(gt), bool)
    for image_id, group in pred.iloc[:kept].groupby("image_id", sort=False):
        g = gt_by_image.get(image_id)
        if g is None:
            continue
        ious = iou_matrix(group[["x1", "y1", "x2", "y2"]].to_numpy(), g[["x1", "y1", "x2", "y2"]].to_numpy())
        used = np.zeros(len(g), bool)
        for row in range(len(group)):
            cand = np.where(used, -1.0, ious[row])
            best = int(np.argmax(cand))
            if cand[best] >= IOU:
                used[best] = True
                found[g.index[best]] = True
    return found


def mass_attributes(gt):
    """One row per TEST GT box with size (mm), finding BI-RADS, density and vendor."""
    ann = pd.read_csv(VINDR / "finding_annotations.csv")
    ann = ann[(ann.split == "test") & ann.finding_categories.apply(lambda c: "Mass" in ast.literal_eval(c))].copy()
    meta = pd.read_csv(VINDR / "metadata.csv")
    meta = meta.rename(columns={meta.columns[0]: "image_id"})[["image_id", "Manufacturer", "Imager Pixel Spacing"]]
    ann = ann.merge(meta, on="image_id", how="left")
    ann["spacing"] = ann["Imager Pixel Spacing"].apply(lambda s: float(ast.literal_eval(s)[0]) if isinstance(s, str) else np.nan)
    ann["key"] = ann.study_id + "/" + ann.image_id
    ann["area"] = (ann.xmax - ann.xmin) * (ann.ymax - ann.ymin)
    ann["size_mm"] = np.maximum(ann.xmax - ann.xmin, ann.ymax - ann.ymin) * ann.spacing
    gt = gt.copy()
    gt["area"] = (gt.x2 - gt.x1) * (gt.y2 - gt.y1)
    rows = []
    for key, g in gt.groupby("image_id"):
        a = ann[ann.key == key]
        assert len(a) == len(g), (key, len(a), len(g))
        for gi, ai in zip(g.sort_values("area").index, a.sort_values("area").index):
            r = ann.loc[ai]
            rows.append(dict(gt_row=gi, size_mm=r.size_mm, birads=r.finding_birads, density=r.breast_density,
                             vendor=r.Manufacturer))
    attrs = pd.DataFrame(rows).set_index("gt_row").sort_index()
    attrs["size"] = pd.cut(attrs.size_mm, [0, 10, 20, np.inf], labels=["< 10 mm", "10-20 mm", "≥ 20 mm"], right=False)
    attrs["birads"] = attrs.birads.str.replace("BI-RADS ", "BI-RADS ")
    attrs["density"] = attrs.density.str.replace("DENSITY ", "")
    attrs["vendor"] = attrs.vendor.fillna("unknown")
    return attrs


def main():
    ref_gt = pd.read_csv(OUT / MODELS[0][1] / "ground_truth.csv")
    attrs = mass_attributes(ref_gt)
    table = attrs.copy()
    for name, folder in MODELS:
        d = OUT / folder
        meta = json.loads((d / "meta.json").read_text())
        gt = pd.read_csv(d / "ground_truth.csv")
        assert gt[["image_id", "x1", "y1", "x2", "y2"]].round(2).equals(ref_gt[["image_id", "x1", "y1", "x2", "y2"]].round(2))
        found = found_masses(pd.read_csv(d / "predictions.csv"), gt, meta["test_images"])
        m = json.loads((d / "metrics.json").read_text())["TPR@IoU0.30_1FPPI"]
        assert abs(found.sum() / meta["csv_gt_boxes"] - m) < 1e-9, (name, found.sum(), m)
        table[name] = found
    print(f"{len(table)} masses; found counts match TPR@1FPPI of metrics.json for all models")

    names = [n for n, _ in MODELS]
    rows = []
    for col, order in (("size", ["< 10 mm", "10-20 mm", "≥ 20 mm"]), ("birads", None), ("density", None), ("vendor", None)):
        groups = order or sorted(table[col].dropna().unique())
        for g in groups:
            sub = table[table[col] == g]
            if len(sub) == 0:
                continue
            rows.append(dict(attribute=col, group=g, n=len(sub), **{n: sub[n].mean() for n in names}))
    rows.append(dict(attribute="all", group="all", n=len(table), **{n: table[n].mean() for n in names}))
    res = pd.DataFrame(rows)
    res.to_csv(DEST / "subgroups.csv", index=False)
    head = "| Attribute | Group | Masses | " + " | ".join(names) + " |"
    lines = [head, "|" + "---|" * (3 + len(names))]
    for r in res.itertuples(index=False):
        lines.append(f"| {r.attribute} | {r.group} | {r.n} | " + " | ".join(f"{getattr(r, '_' + str(i + 3)):.2f}" for i in range(len(names))) + " |")
    md = "# TEST sensitivity at 1 FPPI (IoU 0.3) by subgroup\n\nFraction of the masses of each group found at each model's own 1 FPPI threshold.\n\n" + "\n".join(lines) + "\n"
    (DEST / "subgroups.md").write_text(md)
    print(res.round(2).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    attrs_order = ["size", "birads", "density", "vendor"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8), sharey=True)
    colors = ["#2a78d6", "#7fb0ea", "#eb6834", "#f2a782", "#8a5cc2", "#1baf7a", "#0d7a52"]
    for ax, a in zip(axes, attrs_order):
        sub = res[res.attribute == a]
        x = np.arange(len(sub)); w = 0.8 / len(names)
        for i, n in enumerate(names):
            ax.bar(x + i * w - 0.4 + w / 2, sub[n], w, color=colors[i], label=n)
        ax.set_xticks(x, [f"{g}\n(n={k})" for g, k in zip(sub.group, sub.n)], fontsize=8)
        ax.set_title(a); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("Masses found at 1 FPPI")
    axes[-1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("TEST, sensitivity at 1 FPPI (IoU 0.3) by subgroup, best.pt; small groups are noisy")
    fig.tight_layout(); fig.savefig(DEST / "subgroups.png", dpi=130)
    print(f"[SAVED] {DEST}")


if __name__ == "__main__":
    main()
