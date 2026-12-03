#!/usr/bin/env python3
"""Precision, recall and F1 of the 12 models (6 lesions + 6 masses) on TEST.

Precision and F1 need a confidence threshold. Our confidences are not calibrated (the threshold
giving 1 FP per image goes from about 0.002 to 0.02 between models), so a fixed threshold such as
Ultralytics' 0.25 is meaningless. Two operating points are given, both from the predictions of the
standard evaluation (NMS 0.70, at most 10 boxes per image, Test/outputs/ and masses/Test/outputs/):

    at 1 FPPI   the threshold of our main metric (TPR@1FPPI): recall = TPR@1FPPI.
    max F1      the threshold with the highest F1 on TEST. Optimistic, because the threshold is
                chosen on the test set itself; it is what several published YOLO papers report.

Each is computed on the whole TEST split (normal images included, their boxes are FPs) and on
the positive images only (images with at least one GT box), since published precision values are
often computed that way. A box is a TP with IoU >= 0.3 (our protocol) or >= 0.5.
95 % CIs for the 1 FPPI point: study-level bootstrap, 1000 reps, seed 0.

Output: literature_comparison/outputs/precision_f1.csv and precision_f1.md
The right way (threshold chosen on VAL) needs VAL predictions and is left for later.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_literature import LABELS, MODELS, Table  # noqa: E402  (same matching and model names)

ROOT = HERE.parent
SETS = {"masses": ROOT / "masses/Test/outputs", "lesions": ROOT / "Test/outputs"}  # standard predictions
N_BOOT, SEED = 1000, 0


def operating_points(table, w, n_gt, n_img):
    """P, R, F1 at 1 FPPI and at the max-F1 threshold for study weights w."""
    # Walk down the score-sorted detections: entry i = threshold set at the i-th most confident box.
    dw = w[table.study]
    ctp, cfp = np.cumsum(dw * table.tp), np.cumsum(dw * ~table.tp)
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    recall = ctp / n_gt
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    k = np.searchsorted(cfp, n_img + 1e-9, side="right") - 1  # last box with FP <= 1 per image
    best = int(np.argmax(f1))                                  # threshold with the highest F1
    return {"P@1FPPI": precision[k], "R@1FPPI": recall[k], "F1@1FPPI": f1[k],
            "P@maxF1": precision[best], "R@maxF1": recall[best], "F1max": f1[best], "conf@maxF1": table.conf[best],
            "conf@1FPPI": table.conf[k]}


rows = []
for set_name, out_dir in SETS.items():
    for model in MODELS:
        # Load the standard predictions of this model and check that no TEST image is missing.
        d = out_dir / model
        pred, gt = pd.read_csv(d / "predictions.csv"), pd.read_csv(d / "ground_truth.csv")
        import json
        n_test = json.loads((d / "meta.json").read_text())["test_images"]
        ids = sorted(set(pred.image_id) | set(gt.image_id))
        if len(ids) != n_test:
            raise RuntimeError(f"{set_name}/{model}: {len(ids)} ids, expected {n_test}")
        # Image -> study code, and per-study counts used as denominators (reweighted in bootstrap).
        images = pd.DataFrame({"image_id": ids})
        studies = np.array(sorted(images.image_id.str.split("/").str[0].unique()))
        images["study_code"] = np.searchsorted(studies, images.image_id.str.split("/").str[0])
        positive = set(gt.image_id)
        gt_per_study = np.bincount(images.set_index("image_id").loc[gt.image_id, "study_code"], minlength=len(studies))
        img_per_study = np.bincount(images.study_code, minlength=len(studies))
        pos_per_study = np.bincount(images.study_code[images.image_id.isin(positive)], minlength=len(studies))
        # Two IoU thresholds x two scopes (FPs counted over all TEST images or over positive images only).
        for iou in (0.3, 0.5):
            for scope, p, per_study in (("whole TEST", pred, img_per_study),
                                        ("positive images", pred[pred.image_id.isin(positive)], pos_per_study)):
                p = p.reset_index(drop=True)
                table = Table(p, gt, images, iou)
                table.conf = np.sort(p.confidence.to_numpy())[::-1]   # confidences in the table's order
                ones = np.ones(len(studies))
                est = operating_points(table, ones, gt_per_study.sum(), per_study.sum())  # real TEST split
                # Study-level bootstrap: w[s] = times study s is drawn. CIs only for the 1 FPPI point,
                # since the max-F1 threshold is itself chosen on TEST.
                rng = np.random.default_rng(SEED)
                boot = []
                for _ in range(N_BOOT):
                    w = np.bincount(rng.integers(0, len(studies), len(studies)), minlength=len(studies)).astype(float)
                    boot.append(operating_points(table, w, w @ gt_per_study, w @ per_study))
                boot = pd.DataFrame(boot)
                row = {"set": set_name, "experiment": model, "label": LABELS[model], "iou": iou, "scope": scope, **est}
                for k in ("P@1FPPI", "R@1FPPI", "F1@1FPPI"):
                    row[f"{k}_ci_low"], row[f"{k}_ci_high"] = boot[k].quantile(0.025), boot[k].quantile(0.975)
                rows.append(row)
        print(f"{set_name}/{model}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(HERE / "outputs/precision_f1.csv", index=False)
# Markdown tables: one per set and scope, IoU 0.3 columns plus max F1 at IoU 0.5.
lines = ["# Precision, recall and F1 on TEST (standard predictions, IoU 0.3 unless noted)", ""]
for set_name in SETS:
    for scope in ("whole TEST", "positive images"):
        lines += [f"## {set_name}, {scope}", "",
                  "| Model | P @1 FPPI | R @1 FPPI | F1 @1 FPPI (95 % CI) | max F1 (P / R) | max F1, IoU 0.5 |",
                  "|---|---|---|---|---|---|"]
        for model in MODELS:
            r = df[(df.set == set_name) & (df.experiment == model) & (df.scope == scope) & (df.iou == 0.3)].iloc[0]
            r5 = df[(df.set == set_name) & (df.experiment == model) & (df.scope == scope) & (df.iou == 0.5)].iloc[0]
            lines.append(f"| {LABELS[model]} | {r['P@1FPPI']:.3f} | {r['R@1FPPI']:.3f} | {r['F1@1FPPI']:.3f} "
                         f"({r['F1@1FPPI_ci_low']:.3f}-{r['F1@1FPPI_ci_high']:.3f}) | {r.F1max:.3f} "
                         f"({r['P@maxF1']:.3f} / {r['R@maxF1']:.3f}) | {r5.F1max:.3f} |")
        lines.append("")
lines += ["Published, masses on VinDr-Mammo (own 80/10/10 split, threshold not stated): Abdikenov et al. 2025, "
          "YOLOv12-L: P 0.735, R 0.513, mAP50 0.59, F1 0.604.", ""]
(HERE / "outputs/precision_f1.md").write_text("\n".join(lines))
print("\n".join(lines))
