"""Example TEST images with the predictions of the six step 2 models (one regime).

Same figure as `val_examples.py plot`, on TEST: one row per image, one column per model, each model shown
at its own 1 FPPI operating point on TEST (IoU 0.30): ground truth yellow dashed, TP green, FP red, the
number is the confidence. It reads the TEST predictions already written by the evaluations (best.pt,
lowest-VAL-loss epoch); no model is run. The images are drawn at random (seed) from TEST, so nothing is
chosen by looking at the results. Masses only.

Output: Test/outputs/step2_comparison/test_examples_<regime>.png (gitignored: it contains VinDr-Mammo images).

    python test_examples.py --regime positives --n-pos 6 --n-neg 2 --seed 0
"""
import argparse
import contextlib
import io

import numpy as np
import pandas as pd

import val_examples as ve

TEST_OUT = ve.HERE / "Test" / "outputs"
SUFFIX = {"positives": "positives", "4k": "4k", "full": "full"}


def test_dir(key, regime):
    d = TEST_OUT / f"{key}_{SUFFIX[regime]}"
    return d / "loss" if key in ("swin", "vit") else d  # swin / vit: eval_test_selected.py, lowest-VAL-loss epoch


def main(regime, n_pos, n_neg, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    ev = ve.load_module(ve.MODELS["swin"][1])
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, test_records = ev.build_dataset_records()
    n_images = len(test_records)
    data = {}
    for key, (name, _, _) in ve.MODELS.items():
        pred = pd.read_csv(test_dir(key, regime) / "predictions.csv")
        gt = pd.read_csv(test_dir(key, regime) / "ground_truth.csv")
        thr = ve.operating_threshold(ev, pred, gt, n_images)
        data[key] = (name, pred, gt, thr)
        print(f"{name}: 1 FPPI threshold on TEST {thr:.4f}")
    rng = np.random.default_rng(seed)
    keys = {ev.image_key(r["dicom_path"]): r for r in test_records}
    with_mass = sorted(k for k, r in keys.items() if len(r["boxes"]))
    without = sorted(k for k, r in keys.items() if not len(r["boxes"]))
    chosen = list(rng.choice(with_mass, n_pos, replace=False)) + list(rng.choice(without, n_neg, replace=False))
    dataset = ev.VindrDataset([keys[k] for k in chosen], ev.IMG_SIZE)

    cols = len(data)
    fig, axes = plt.subplots(len(chosen), cols, figsize=(3.2 * cols, 3.4 * len(chosen)))
    summary = []
    for row, image_id in enumerate(chosen):
        image = dataset[row][0][0].numpy()
        for col, (key, (name, pred, gtk, thr)) in enumerate(data.items()):
            ax = axes[row, col]
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            g = gtk[gtk.image_id == image_id][["x1", "y1", "x2", "y2"]].to_numpy()
            for x1, y1, x2, y2 in g:
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=ve.GT_COLOR, lw=1.6, ls="--"))
            p = pred[(pred.image_id == image_id) & (pred.confidence >= thr)]
            hit_gt = np.zeros(len(g), bool)
            for x1, y1, x2, y2, conf in p[["x1", "y1", "x2", "y2", "confidence"]].to_numpy():
                ious = ev.iou_matrix(np.array([[x1, y1, x2, y2]]), g)[0] if len(g) else np.zeros(0)
                hit = bool(len(ious)) and ious.max() >= ve.OPERATING_IOU
                if hit: hit_gt[ious.argmax()] = True
                c = ve.TP_COLOR if hit else ve.FP_COLOR
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=c, lw=1.4))
                ax.text(x1, y1 - 6, f"{conf:.2f}", color=c, fontsize=7)
            if row == 0:
                ax.set_title(name, fontsize=9)
            n = len(p)
            if len(g):
                mass = f"{hit_gt.sum()} de {len(g)} masses trobades" if len(g) > 1 else ("massa trobada" if hit_gt[0] else "massa no trobada")
            else:
                mass = "sense massa"
            ax.set_xlabel(f"{n} {'caixa' if n == 1 else 'caixes'} · {mass}", fontsize=8)
            summary.append((row + 1, key, len(g), int(hit_gt.sum()), n))
    handles = [Line2D([], [], color=ve.GT_COLOR, ls="--", label="massa real"), Line2D([], [], color=ve.TP_COLOR, label="encert (IoU ≥ 0,3)"),
               Line2D([], [], color=ve.FP_COLOR, label="falsa alarma")]
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.suptitle(f"TEST, règim {regime}, només masses, època de loss de validació més baixa; cada model al seu punt d'1 falsa alarma per imatge",
                 y=0.995, fontsize=11)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.982), ncol=3, fontsize=10, frameon=False)
    out = TEST_OUT / "step2_comparison"
    path = out / f"test_examples_{regime}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    pd.DataFrame(summary, columns=["row", "model", "masses", "found", "boxes"]).to_csv(out / f"test_examples_{regime}.csv", index=False)
    print(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="positives", choices=list(SUFFIX))
    ap.add_argument("--n-pos", type=int, default=6)
    ap.add_argument("--n-neg", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.regime, a.n_pos, a.n_neg, a.seed)
