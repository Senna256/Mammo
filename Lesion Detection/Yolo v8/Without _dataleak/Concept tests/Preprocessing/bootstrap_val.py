#!/usr/bin/env python3
"""Paired study-level bootstrap on VAL: TPR at given FPPI of model B minus model A, with a 95 % CI.

Each folder holds predictions.csv (image_id = study/image, confidence, x1..y2; top 10 per image after
NMS 0.70, as the standard protocol) and ground_truth.csv of the same VAL images. Detections are
matched greedily by confidence with IoU >= 0.3, as compute_metrics. Then VAL studies are resampled
with replacement (the same draw for both models, so the comparison is paired); in every draw the TPR
at each FPPI is recomputed with the drawn studies weighted by how many times they were drawn.

Usage: python bootstrap_val.py <folder A (reference)> <folder B> [<folder B2> ...] [--n 2000]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

IOU = 0.3
FPPI = (0.5, 1.0, 2.0)


def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def load(folder):
    """Detections sorted by confidence with TP flag and study, and GT count per study."""
    p = pd.read_csv(folder / "predictions.csv").sort_values("confidence", ascending=False, kind="stable").reset_index(drop=True)
    g = pd.read_csv(folder / "ground_truth.csv")
    p["tp"] = False
    gt_by_image = {k: v[["x1", "y1", "x2", "y2"]].to_numpy() for k, v in g.groupby("image_id")}
    for image_id, pp in p.groupby("image_id", sort=False):
        gt = gt_by_image.get(image_id)
        if gt is None:
            continue
        ious = iou_matrix(pp[["x1", "y1", "x2", "y2"]].to_numpy(), gt)
        used = np.zeros(len(gt), bool)
        for row, idx in enumerate(pp.index):
            cand = np.where(used, -1.0, ious[row]); j = int(np.argmax(cand))
            if cand[j] >= IOU:
                used[j] = True; p.loc[idx, "tp"] = True
    p["study"] = p.image_id.str.split("/").str[0]
    g["study"] = g.image_id.str.split("/").str[0]
    return p, g.groupby("study").size()


def tpr_curve(p, gt_per_study, images_per_study, weights):
    """TPR at each FPPI with studies weighted by `weights` (Series indexed by study)."""
    w = p.study.map(weights).fillna(0).to_numpy()
    tp = p.tp.to_numpy()
    cum_tp, cum_fp = np.cumsum(tp * w), np.cumsum(~tp * w)
    n_img = (images_per_study * weights.reindex(images_per_study.index).fillna(0)).sum()
    total_gt = (gt_per_study * weights.reindex(gt_per_study.index).fillna(0)).sum()
    out = []
    for f in FPPI:
        kept = np.searchsorted(cum_fp, f * n_img, side="right")
        out.append(cum_tp[kept - 1] / total_gt if kept > 0 and total_gt > 0 else 0.0)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    loaded = {f: load(f) for f in args.folders}
    ref = args.folders[0]
    # Every VAL image is in predictions.csv (10 boxes per image), so images per study come from there.
    images_per_study = loaded[ref][0].drop_duplicates("image_id").groupby("study").size()
    studies = images_per_study.index.to_numpy()
    rng = np.random.default_rng(args.seed)
    draws = [pd.Series(np.bincount(rng.integers(0, len(studies), len(studies)), minlength=len(studies)), index=studies)
             for _ in range(args.n)]
    ones = pd.Series(1, index=studies)

    point = {f: tpr_curve(*loaded[f], images_per_study, ones) for f in args.folders}
    boots = {f: np.array([tpr_curve(*loaded[f], images_per_study, d) for d in draws]) for f in args.folders}
    print(f"Reference: {ref}  ({len(studies)} studies, {args.n} paired draws, IoU {IOU})")
    print("TPR at " + " / ".join(f"{f:g}" for f in FPPI) + " FPPI: " + " / ".join(f"{v:.3f}" for v in point[ref]))
    for f in args.folders[1:]:
        diff = boots[f] - boots[ref]
        print(f"\n{f}")
        print("  TPR: " + " / ".join(f"{v:.3f}" for v in point[f]))
        for k, fp in enumerate(FPPI):
            lo, hi = np.percentile(diff[:, k], [2.5, 97.5])
            p_two = 2 * min((diff[:, k] <= 0).mean(), (diff[:, k] >= 0).mean())
            print(f"  diff at {fp:g} FPPI: {point[f][k] - point[ref][k]:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p~{min(p_two, 1):.3f}")


if __name__ == "__main__":
    main()
