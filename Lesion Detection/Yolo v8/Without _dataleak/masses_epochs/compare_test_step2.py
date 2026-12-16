#!/usr/bin/env python3
"""TEST comparison of the 18 masses_epochs models (6 models x 3 regimes), each at best.pt (lowest VAL loss).

Reads the predictions.csv / ground_truth.csv / meta.json written by the evaluation scripts:
    Swin-T + YOLOv8, ViT-S + YOLOv8   Test/outputs/<swin|vit>_<regime>/loss/   (eval_test_selected.py)
    step 2 models                      Test/outputs/<model>_<regime>/            (*/Test/*/eval_*.py)
Matching, TPR@FPPI and AP use the functions of Test/compare_all.py (the ones of the evaluation scripts);
the point estimates are checked against each model's metrics.json at start-up.

Outputs (Test/outputs/step2_comparison/):
    summary.csv / summary.md      TPR at 0.25 / 0.5 / 1 / 2 FPPI and AP, IoU 0.3 and 0.5, with 95 % CIs
    paired_diff.csv               model - Swin-T + YOLOv8 of the same regime, TPR@1FPPI and AP@0.3;
                                  also Swin-T + FPN + Faster R-CNN - Swin-T + FPN + YOLOv8 (head)
    froc_iou0.30.png, froc_iou0.50.png   FROC curves, one panel per regime
    tpr_vs_iou.png, ap_vs_iou.png        TPR@1FPPI and AP against the IoU threshold
Bootstrap: paired, resampling studies (2000 replicates, seed 0), as Test/outputs/comparison/bootstrap_ci.py.

    python compare_test_step2.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Test"))
from compare_all import average_precision, match_detections, tpr_at_fppi  # noqa: E402

OUT = HERE / "Test" / "outputs"
DEST = OUT / "step2_comparison"
MODELS = [  # key, label, colour, line style
    ("swin", "Swin-T + YOLOv8", "#2a78d6", "-"),
    ("vit", "ViT-S + YOLOv8", "#2a78d6", "--"),
    ("swin_fpn_yolo", "Swin-T + FPN + YOLOv8", "#c23b8f", "-"),
    ("swin_frcnn", "Swin-T + FPN + Faster R-CNN", "#eb6834", "-"),
    ("vit_frcnn", "ViT-S + FPN + Faster R-CNN", "#eb6834", "--"),
    ("yolo12l", "YOLO12-L (COCO)", "#8a5cc2", "-"),
    ("resnet_frcnn", "ResNet-50 + FPN + Faster R-CNN (COCO)", "#1baf7a", "-"),
]
REGIMES = ["positives", "4k", "full"]
FPPI = [0.25, 0.5, 1.0, 2.0]
IOUS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
N_BOOT, SEED = 2000, 0


def folder(key, regime):
    return OUT / f"{key}_{regime}" / ("loss" if key in ("swin", "vit") else "")


def load(key, regime):
    d = folder(key, regime)
    meta = json.loads((d / "meta.json").read_text())
    pred = pd.read_csv(d / "predictions.csv").sort_values("confidence", ascending=False, kind="stable")
    gt = pd.read_csv(d / "ground_truth.csv")
    return pred.reset_index(drop=True), gt, meta


def per_detection(pred, gt, iou):
    """TP flag of every detection (in confidence order) with the matching of the evaluation scripts."""
    return np.asarray(match_detections(pred, gt, iou), dtype=bool)


def metrics(tp, total_gt, n_images, w_det=None, w_gt=None, w_img=None):
    """TPR@FPPI and AP; the weights re-weight detections / GT / images for a bootstrap replicate."""
    w_det = np.ones(len(tp)) if w_det is None else w_det
    cum_tp, cum_fp = np.cumsum(tp * w_det), np.cumsum(~tp * w_det)
    total = total_gt if w_gt is None else w_gt
    n = n_images if w_img is None else w_img
    out = {f"TPR@{f:g}": tpr_at_fppi(cum_tp, cum_fp, total, n, f) for f in FPPI}
    out["AP"] = average_precision(cum_tp, cum_fp, total)
    return out


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    data = {}
    for key, *_ in MODELS:
        for r in REGIMES:
            pred, gt, meta = load(key, r)
            data[(key, r)] = dict(pred=pred, gt=gt, meta=meta, n=meta["test_images"], total=meta["csv_gt_boxes"],
                                  epoch=meta.get("checkpoint_epoch", meta.get("selected_epoch")),
                                  tp={i: per_detection(pred, gt, i) for i in IOUS})
    # Check against metrics.json of the evaluation scripts.
    for (key, r), d in data.items():
        m = json.loads((folder(key, r) / "metrics.json").read_text())
        mine = metrics(d["tp"][0.3], d["total"], d["n"])["TPR@1"]
        assert abs(mine - m["TPR@IoU0.30_1FPPI"]) < 1e-9, (key, r, mine, m["TPR@IoU0.30_1FPPI"])
    print(f"point estimates match metrics.json for all {len(data)} models")

    # Studies, for the paired bootstrap (same draws for every model).
    any_d = next(iter(data.values()))
    images = sorted(set(any_d["pred"].image_id) | set(any_d["gt"].image_id))
    studies = sorted({i.split("/")[0] for i in images})
    s_index = {s: k for k, s in enumerate(studies)}
    imgs_per_study = np.zeros(len(studies))
    for i in images:
        imgs_per_study[s_index[i.split("/")[0]]] += 1
    # TEST images without detections nor GT are not in the CSVs: the image count comes from meta.json, so the
    # missing images are spread evenly over the studies as a constant (their share of the FPPI denominator).
    n_images = any_d["n"]
    missing_per_study = (n_images - imgs_per_study.sum()) / len(studies)
    rng = np.random.default_rng(SEED)
    draws = np.stack([np.bincount(rng.integers(0, len(studies), len(studies)), minlength=len(studies))
                      for _ in range(N_BOOT)])

    def study_of(df):
        return df.image_id.str.split("/").str[0].map(s_index).to_numpy()

    rows, boots = [], {}
    for key, label, *_ in MODELS:
        for r in REGIMES:
            d = data[(key, r)]
            sd, sg = study_of(d["pred"]), study_of(d["gt"])
            for iou in (0.3, 0.5):
                tp = d["tp"][iou]
                point = metrics(tp, d["total"], d["n"])
                reps = []
                for w in draws:
                    w_img = float((w * (imgs_per_study + missing_per_study)).sum())
                    gt_w = float(w[sg].sum()) + (d["total"] - len(d["gt"]))  # GT lost by preprocessing: counted once
                    reps.append(metrics(tp, d["total"], d["n"], w[sd].astype(float), gt_w, w_img))
                reps = pd.DataFrame(reps)
                boots[(key, r, iou)] = reps
                for name, v in point.items():
                    lo, hi = np.percentile(reps[name], [2.5, 97.5])
                    rows.append(dict(model=label, key=key, regime=r, epoch=d["epoch"], iou=iou, metric=name,
                                     value=v, ci_low=lo, ci_high=hi))
    summary = pd.DataFrame(rows)
    summary.to_csv(DEST / "summary.csv", index=False)

    diffs = []
    for key, label, *_ in MODELS[1:]:
        for r in REGIMES:
            for name in ("TPR@1", "TPR@0.5", "AP"):
                a, b = boots[("swin", r, 0.3)][name].to_numpy(), boots[(key, r, 0.3)][name].to_numpy()
                delta = summary.query("key==@key and regime==@r and iou==0.3 and metric==@name").value.item() - \
                    summary.query("key=='swin' and regime==@r and iou==0.3 and metric==@name").value.item()
                dd = b - a
                p = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
                diffs.append(dict(model=label, regime=r, metric=f"{name} IoU0.3", delta=delta,
                                  ci_low=np.percentile(dd, 2.5), ci_high=np.percentile(dd, 97.5), p_two_sided=p))
    # Neck vs head: Swin-T + FPN + Faster R-CNN against Swin-T + FPN + YOLOv8 (same backbone and neck).
    for base, other, label in [("swin_fpn_yolo", "swin_frcnn", "Swin-T + FPN: Faster R-CNN head vs YOLOv8 head")]:
        for r in REGIMES:
            for name in ("TPR@1", "TPR@0.5", "AP"):
                a, b = boots[(base, r, 0.3)][name].to_numpy(), boots[(other, r, 0.3)][name].to_numpy()
                delta = summary.query("key==@other and regime==@r and iou==0.3 and metric==@name").value.item() - \
                    summary.query("key==@base and regime==@r and iou==0.3 and metric==@name").value.item()
                dd = b - a
                p = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
                diffs.append(dict(model=label, regime=r, metric=f"{name} IoU0.3", delta=delta,
                                  ci_low=np.percentile(dd, 2.5), ci_high=np.percentile(dd, 97.5), p_two_sided=p))
    pd.DataFrame(diffs).to_csv(DEST / "paired_diff.csv", index=False)

    # Markdown table: TPR@1FPPI (CI) and AP at IoU 0.3.
    lines = ["| Model | Regime | Epoch | TPR @0.25 / 0.5 / 1 / 2 FPPI | TPR@1FPPI (95 % CI) | TPR@1FPPI IoU 0.5 | AP@0.3 |",
             "|---|---|---|---|---|---|---|"]
    for r in REGIMES:
        for key, label, *_ in MODELS:
            q = summary.query("key==@key and regime==@r")
            g = lambda m, i=0.3: q[(q.metric == m) & (q.iou == i)].iloc[0]  # noqa: E731
            t1 = g("TPR@1")
            lines.append(f"| {label} | {r} | {t1.epoch} | " + " / ".join(f"{g(f'TPR@{f:g}').value:.3f}" for f in FPPI)
                         + f" | {t1.value:.3f} ({t1.ci_low:.3f}-{t1.ci_high:.3f}) | {g('TPR@1', 0.5).value:.3f} | {g('AP').value:.3f} |")
    (DEST / "summary.md").write_text("# Masses, TEST: 18 models at best.pt (lowest VAL loss)\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for iou in (0.3, 0.5):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
        for ax, r in zip(axes, REGIMES):
            for key, label, color, ls in MODELS:
                d = data[(key, r)]
                tp = d["tp"][iou]
                x = np.concatenate([[0], np.cumsum(~tp) / d["n"]])
                y = np.concatenate([[0], np.cumsum(tp) / d["total"]])
                ax.step(x, y, where="post", color=color, ls=ls, lw=1.8, label=label)
            ax.set_xlim(0, 4); ax.set_ylim(0, 1); ax.grid(alpha=.3)
            ax.set_title(r); ax.set_xlabel("False positives per image")
            for f in (0.5, 1, 2):
                ax.axvline(f, color="#aaa", lw=.6, ls=":")
        axes[0].set_ylabel("Sensitivity (TPR)")
        axes[0].legend(fontsize=8, frameon=False, loc="lower right")
        fig.suptitle(f"FROC on TEST, IoU {iou:.2f}, best.pt (lowest VAL loss)")
        fig.tight_layout(); fig.savefig(DEST / f"froc_iou{iou:.2f}.png", dpi=130); plt.close(fig)

    for metric, fname, ylab in (("TPR@1", "tpr_vs_iou.png", "TPR@1FPPI"), ("AP", "ap_vs_iou.png", "AP")):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
        for ax, r in zip(axes, REGIMES):
            for key, label, color, ls in MODELS:
                d = data[(key, r)]
                ys = [metrics(d["tp"][i], d["total"], d["n"])[metric] for i in IOUS]
                ax.plot(IOUS, ys, color=color, ls=ls, marker="o", ms=3, lw=1.6, label=label)
            ax.set_title(r); ax.set_xlabel("IoU threshold"); ax.grid(alpha=.3)
        axes[0].set_ylabel(ylab); axes[0].legend(fontsize=8, frameon=False)
        fig.suptitle(f"{ylab} against the IoU threshold, TEST")
        fig.tight_layout(); fig.savefig(DEST / fname, dpi=130); plt.close(fig)
    print(f"[SAVED] {DEST}")


if __name__ == "__main__":
    main()
