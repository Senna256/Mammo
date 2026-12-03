#!/usr/bin/env python3
"""Our 12 models (6 lesions + 6 masses) evaluated with the protocols of published VinDr-Mammo work.

Run infer_literature.py first (run_inference.sh). Protocols:

A. COCO-style mAP50 on the mass-positive TEST images (Buyukdemirci & Saritas 2026, who also list
   Mammo-CLIP 0.580, Bulatovic et al. 0.671 and Bhat et al. / Exemplar Med-DETR 0.700 on the
   official test). COCO rules: up to 100 boxes per image, greedy matching by score with IoU >= 0.5,
   101-point interpolated precision. Images without masses are left out, as they do.
   Also given: the same AP on the whole TEST split (with the FPs on normal images) and COCO AR@100
   (recall averaged over IoU 0.50:0.95), the "Recall" column of Exemplar Med-DETR.

B. TransReg (Nguyen et al. 2023): NMS at IoU 0.1, a box is a hit if IoU > 0.2, recall at 0.5, 1
   and 2 false positives per image. The paper does not say over which images FPPI is counted, so
   both options are given: all TEST images, and only the mass-positive images.

C. Our standard protocol (NMS 0.70, 10 boxes per image, IoU >= 0.3), recomputed from the new
   predictions as a sanity check: it must match Test/outputs/comparison/summary_comparison.csv.

95 % CIs: study-level bootstrap (1000 reps, seed 0), as in bootstrap_ci.py.

Outputs (literature_comparison/outputs/):
    literature_metrics.csv     every metric with its 95 % CI, per set and model
    literature_comparison.md   tables next to the published numbers
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
ROOT = HERE.parent
MODELS = ["swin_full", "swin_4k", "swin_positives", "vit_full", "vit_4k", "vit_positives"]
LABELS = {"swin_full": "Swin-T · full", "swin_4k": "Swin-T · 4k", "swin_positives": "Swin-T · positives",
          "vit_full": "ViT-S · full", "vit_4k": "ViT-S · 4k", "vit_positives": "ViT-S · positives"}
N_BOOT, SEED = 1000, 0
COCO_RECALL_POINTS = np.linspace(0, 1, 101)       # COCO AP: precision read at recall 0, 0.01, ..., 1
COCO_AR_IOUS = np.arange(0.50, 0.96, 0.05)         # COCO AR: IoU thresholds 0.50, 0.55, ..., 0.95

PUBLISHED_MAP50 = [  # mass-positive official TEST images (Buyukdemirci & Saritas, Table 1)
    ("Buyukdemirci & Saritas 2026 (DINO + ConvNeXt-S, 1280x1600)", 0.709),
    ("Bhat et al. 2025, Exemplar Med-DETR (Swin)", 0.700),
    ("Bulatovic et al.", 0.671),
    ("Mammo-CLIP (Ghosh et al., MICCAI 2024)", 0.580),
]
PUBLISHED_TRANSREG = [  # VinDr-Mammo masses, recall at 0.5 / 1 / 2 FPPI, IoU > 0.2 (Table II)
    ("Faster R-CNN + ResNet-50 FPN (single view)", (0.747, 0.810, 0.869)),
    ("Faster R-CNN + Swin-T FPN (single view)", (0.781, 0.834, 0.878)),
    ("TransReg + Swin-T (dual view)", (0.797, 0.852, 0.895)),
]


def iou_matrix(a, b):
    """IoU between every box of a (N x 4) and every box of b (M x 4), boxes as x1, y1, x2, y2. Returns N x M."""
    # Corners of the intersection rectangle for every pair (broadcast N x 1 against 1 x M).
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)  # 0 when the boxes do not overlap
    ua = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ub = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = ua[:, None] + ub[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def match(pred, gt, thr, strict=False):
    """Greedy per-image matching by descending score (COCO / VOC). Returns a TP flag per row of pred.

    The most confident box takes the free ground-truth box it overlaps most; if that IoU passes the
    threshold it is a TP and the GT box is used up. Every other box (duplicates, misses) is a FP.
    strict=True uses IoU > thr (TransReg) instead of IoU >= thr (COCO and our protocol).
    """
    tp = np.zeros(len(pred), bool)
    gt_by_image = {k: v[["x1", "y1", "x2", "y2"]].to_numpy() for k, v in gt.groupby("image_id")}
    for image_id, group in pred.groupby("image_id"):
        g = gt_by_image.get(image_id)
        if g is None:            # image without ground truth: all its boxes are FPs
            continue
        order = group.index.to_numpy()[np.argsort(-group["confidence"].to_numpy(), kind="stable")]
        ious = iou_matrix(pred.loc[order, ["x1", "y1", "x2", "y2"]].to_numpy(), g)
        used = np.zeros(len(g), bool)
        for row, idx in enumerate(order):
            cand = np.where(used, -1.0, ious[row])   # GT boxes already taken cannot match again
            j = int(np.argmax(cand))
            if cand[j] > thr if strict else cand[j] >= thr:
                used[j] = True; tp[idx] = True
    return tp


class Table:
    """Detections sorted by score with TP flag and study code, so bootstrap only reweights studies.

    Matching is done once here. In a bootstrap replicate a study drawn k times simply counts k times,
    so every metric can be computed from this table with a weight per study (see weighted_cums).
    """

    def __init__(self, pred, gt, images, thr, strict=False):
        pred = pred.reset_index(drop=True)
        tp = match(pred, gt, thr, strict)
        # Sort all detections of the split by confidence: walking down this list = lowering the threshold.
        order = np.argsort(-pred["confidence"].to_numpy(), kind="mergesort")
        self.tp = tp[order]
        self.study = images.set_index("image_id").loc[pred["image_id"].to_numpy()[order], "study_code"].to_numpy()


def weighted_cums(table, w):
    """Cumulative TP and FP counts down the score-sorted list, each detection weighted by its study's w."""
    dw = w[table.study]
    return np.cumsum(dw * table.tp), np.cumsum(dw * ~table.tp)


def coco_ap(table, w, n_gt):
    """COCO average precision: mean of the interpolated precision at the 101 recall points."""
    ctp, cfp = weighted_cums(table, w)
    if len(ctp) == 0 or n_gt == 0:
        return 0.0
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    # Interpolation: precision at recall r = best precision at any recall >= r.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    # First detection reaching each recall point; recall points never reached count as precision 0.
    idx = np.searchsorted(recall, COCO_RECALL_POINTS, side="left")
    return float(np.mean(np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)))


def recall_at_fppi(table, w, n_gt, n_images, fppi):
    """Sensitivity (FROC point) when the threshold lets through at most fppi false positives per image."""
    ctp, cfp = weighted_cums(table, w)
    # Number of top detections kept while the FP count stays <= fppi * images.
    kept = np.searchsorted(cfp, fppi * n_images + 1e-9, side="right")
    return float(ctp[kept - 1] / n_gt) if kept > 0 else 0.0


def top_k(pred, k):
    """Keep the k most confident boxes of each image (our standard protocol uses k = 10)."""
    pred = pred.sort_values("confidence", ascending=False, kind="mergesort")
    return pred.groupby("image_id", sort=False).head(k)


def evaluate(set_name, model):
    """All protocols for one model, with point estimate and 95 % bootstrap CI. Returns one row per metric."""
    d = OUT / set_name / model
    meta = json.loads((d / "meta.json").read_text())
    gt = pd.read_csv(d / "ground_truth.csv")
    p70, p10 = pd.read_csv(d / "predictions_nms070.csv"), pd.read_csv(d / "predictions_nms010.csv")

    # Every TEST image (also those without any prediction) with its study.
    all_ids = sorted(set(p70.image_id) | set(p10.image_id) | set(gt.image_id))
    if len(all_ids) != meta["test_images"]:
        raise RuntimeError(f"{set_name}/{model}: {len(all_ids)} image ids, expected {meta['test_images']}")
    images = pd.DataFrame({"image_id": all_ids})
    images["study"] = images.image_id.str.split("/").str[0]
    studies = np.array(sorted(images.study.unique()))
    images["study_code"] = np.searchsorted(studies, images.study)   # study as an integer 0..S-1
    positive = set(gt.image_id)
    images["positive"] = images.image_id.isin(positive)
    # Per-study counts of GT boxes, images and positive images: the denominators, reweighted in bootstrap.
    gt_per_study = np.bincount(images.set_index("image_id").loc[gt.image_id, "study_code"], minlength=len(studies))
    img_per_study = np.bincount(images.study_code, minlength=len(studies))
    pos_per_study = np.bincount(images.study_code[images.positive], minlength=len(studies))

    pos = lambda p: p[p.image_id.isin(positive)]   # predictions on positive images only
    # One sorted, matched table per protocol (matching is the slow part, done once).
    tables = {
        "A_ap50_pos": Table(pos(p70), gt, images, 0.5),
        "A_ap50_all": Table(p70, gt, images, 0.5),
        **{f"A_ar_{t:.2f}": Table(pos(p70), gt, images, t) for t in COCO_AR_IOUS},
        "B_transreg": Table(p10, gt, images, 0.2, strict=True),
        "B_transreg_pos": Table(pos(p10), gt, images, 0.2, strict=True),
        "C_standard": Table(top_k(p70, 10), gt, images, 0.3),
    }

    def metrics(w):
        """Every metric for study weights w (all ones = the real TEST split)."""
        n_gt = float(w @ gt_per_study); n_img = float(w @ img_per_study); n_pos = float(w @ pos_per_study)
        m = {"A: mAP50, mass/lesion-positive images (COCO)": coco_ap(tables["A_ap50_pos"], w, n_gt),
             "A: mAP50, whole TEST (COCO)": coco_ap(tables["A_ap50_all"], w, n_gt),
             "A: AR@100, IoU 0.50:0.95, positive images": float(np.mean(
                 [weighted_cums(tables[f"A_ar_{t:.2f}"], w)[0][-1] / n_gt for t in COCO_AR_IOUS]))}
        for f in (0.5, 1, 2):
            m[f"B: recall@{f:g} FPPI, NMS 0.1, IoU>0.2, FPPI over whole TEST"] = recall_at_fppi(
                tables["B_transreg"], w, n_gt, n_img, f)
            m[f"B: recall@{f:g} FPPI, NMS 0.1, IoU>0.2, FPPI over positive images"] = recall_at_fppi(
                tables["B_transreg_pos"], w, n_gt, n_pos, f)
        m["C: TPR@1 FPPI, standard protocol (check)"] = recall_at_fppi(tables["C_standard"], w, n_gt, n_img, 1)
        return m

    est = metrics(np.ones(len(studies)))
    # Bootstrap: draw S studies with replacement; w[s] = how many times study s was drawn.
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(studies), len(studies)), minlength=len(studies)).astype(float)
        boot.append(metrics(w))
    boot = pd.DataFrame(boot)
    # 95 % CI = 2.5 and 97.5 percentiles of the bootstrap replicates.
    return [{"set": set_name, "experiment": model, "label": LABELS[model], "epoch": meta["checkpoint_epoch"],
             "metric": k, "estimate": v, "ci_low": boot[k].quantile(0.025), "ci_high": boot[k].quantile(0.975)}
            for k, v in est.items()]


def main():
    # Evaluate every model that has predictions (from infer_literature.py).
    rows = []
    for set_name in ("masses", "lesions"):
        for model in MODELS:
            if (OUT / set_name / model / "meta.json").exists():
                print(f"{set_name}/{model}", flush=True)
                rows += evaluate(set_name, model)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "literature_metrics.csv", index=False)

    # Sanity check against the standard evaluation: protocol C must give exactly the TPR@1FPPI already
    # reported, otherwise the new predictions or the matching code differ from the standard pipeline.
    for set_name, summary_path in (("masses", ROOT / "masses/Test/outputs/comparison/summary_comparison.csv"),
                                   ("lesions", ROOT / "Test/outputs/comparison/summary_comparison.csv")):
        s = pd.read_csv(summary_path).set_index("experiment")["TPR@IoU0.30_1FPPI"]
        c = df[(df.set == set_name) & df.metric.str.startswith("C:")].set_index("experiment")["estimate"]
        for k in c.index:
            flag = "OK" if abs(c[k] - s[k]) < 1e-9 else "MISMATCH"
            print(f"check {set_name}/{k}: standard {s[k]:.4f} | recomputed {c[k]:.4f} {flag}")

    # Markdown report: our numbers and, for masses, the published ones in italics.
    fmt = lambda r: f"{r.estimate:.3f} ({r.ci_low:.3f}-{r.ci_high:.3f})"
    get = lambda s, m, k: df[(df.set == s) & (df.experiment == m) & (df.metric == k)].iloc[0]
    lines = ["# Our models with the protocols of published VinDr-Mammo work", ""]
    for set_name in ("masses", "lesions"):
        models = [m for m in MODELS if ((df.set == set_name) & (df.experiment == m)).any()]
        if not models:
            continue
        lines += [f"## {set_name}", "", "### A. COCO mAP50 on positive TEST images (Buyukdemirci & Saritas protocol)", "",
                  "| Model | Epoch | mAP50 positive images | mAP50 whole TEST | AR@100 (0.50:0.95) |", "|---|---|---|---|---|"]
        for m in models:
            r = get(set_name, m, "A: mAP50, mass/lesion-positive images (COCO)")
            lines.append(f"| {LABELS[m]} | {r.epoch} | {fmt(r)} | {fmt(get(set_name, m, 'A: mAP50, whole TEST (COCO)'))} | "
                         f"{fmt(get(set_name, m, 'A: AR@100, IoU 0.50:0.95, positive images'))} |")
        if set_name == "masses":
            lines += [f"| *{n}* | | *{v:.3f}* | | |" for n, v in PUBLISHED_MAP50]
        lines += ["", "### B. TransReg protocol (NMS 0.1, IoU > 0.2): recall at 0.5 / 1 / 2 FPPI", "",
                  "| Model | FPPI over whole TEST | FPPI over positive images only |", "|---|---|---|"]
        for m in models:
            a = " / ".join(f"{get(set_name, m, f'B: recall@{f:g} FPPI, NMS 0.1, IoU>0.2, FPPI over whole TEST').estimate:.3f}" for f in (0.5, 1, 2))
            b = " / ".join(f"{get(set_name, m, f'B: recall@{f:g} FPPI, NMS 0.1, IoU>0.2, FPPI over positive images').estimate:.3f}" for f in (0.5, 1, 2))
            lines.append(f"| {LABELS[m]} | {a} | {b} |")
        if set_name == "masses":
            lines += [f"| *{n}* | *{' / '.join(f'{x:.3f}' for x in v)}* | |" for n, v in PUBLISHED_TRANSREG]
        lines.append("")
    (OUT / "literature_comparison.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
