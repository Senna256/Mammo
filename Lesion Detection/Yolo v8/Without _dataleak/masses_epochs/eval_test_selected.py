#!/usr/bin/env python3
"""TEST evaluation of the epoch chosen by each criterion, for every finished masses_epochs run.

Criteria (all decided on VAL only, from outputs/val_epochs.csv):
    loss   best.pt, the lowest VAL loss (the rule used so far)
    tpr    the epoch with the highest VAL TPR@1FPPI (IoU 0.3)
    tpr3   the epoch with the highest centred 3-epoch mean of VAL TPR@1FPPI (VAL has 99 masses,
           so one mass is about one point; the mean makes the choice less noisy)
Ties go to the earliest epoch. If two criteria pick the same epoch, TEST is run once.

The TEST inference and metrics are exactly those of the masses evaluation scripts (imported as
modules, unchanged): NMS 0.70, at most 10 boxes per image, no confidence floor.
Predictions go to masses_epochs/Test/outputs/<run>/<criterion>/ (predictions.csv, metrics.json...).

Then a comparison (masses_epochs/Test/outputs/selected_epochs.csv and .md): per run and criterion,
TPR at 0.5 / 1 / 2 FPPI (IoU 0.3), TPR@1FPPI at IoU 0.5 and AP@0.3, with 95 % CIs, and paired
study-level bootstrap differences (2000 reps, seed 0, as bootstrap_ci.py):
    tpr - loss and tpr3 - loss in the same run
    loss (this run) - best.pt of the first masses run (masses/Test/outputs/), i.e. run-to-run variation

Usage:
    python eval_test_selected.py --device cuda:0 [--runs swin_full vit_full ...]   inference + comparison
    python eval_test_selected.py --compare-only                                   comparison only
"""
import argparse
import contextlib
import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
M = HERE.parent / "masses"                # first masses run: eval scripts and its TEST outputs
OUT = HERE / "Test" / "outputs"           # results of this script
RUNS = {  # key: (run folder, eval script, first-run outputs or None, label)
    "swin_full": ("swin/Train/full_dataset", M / "swin/Test/full_dataset/eval_full_swin_masses.py", M / "Test/outputs/swin_full", "Swin-T · full"),
    "swin_4k": ("swin/Train/4k images", M / "swin/Test/4k images/eval_4k_swin_masses.py", M / "Test/outputs/swin_4k", "Swin-T · 4k"),
    "swin_positives": ("swin/Train/positives", M / "swin/Test/positives/eval_swin_positives_masses.py", M / "Test/outputs/swin_positives", "Swin-T · positives"),
    "swin_positives_600ep": ("swin/Train/positives_600ep", M / "swin/Test/positives/eval_swin_positives_masses.py", None, "Swin-T · positives · 600 ep"),
    "vit_full": ("vit/Train/full_dataset", M / "vit/Test/full_dataset/eval_full_vit_masses.py", M / "Test/outputs/vit_full", "ViT-S · full"),
    "vit_4k": ("vit/Train/4k images", M / "vit/Test/4k images/eval_4k_vit_masses.py", M / "Test/outputs/vit_4k", "ViT-S · 4k"),
    "vit_positives": ("vit/Train/positives", M / "vit/Test/positives/eval_vit_positives_masses.py", M / "Test/outputs/vit_positives", "ViT-S · positives"),
    "vit_base_positives": ("vit_base/Train/positives", HERE / "vit_base/Test/positives/eval_vit_base_positives_masses.py", None, "ViT-B · positives"),
}
TPR = "TPR@1FPPI_IoU0.3"                  # main metric, used for selection on VAL and for the tables
N_BOOT, SEED = 2000, 0


def load_module(path):
    """Import an evaluation script as a module (unique name, so several can be loaded in one process)."""
    spec = importlib.util.spec_from_file_location(f"eval_{abs(hash(str(path)))}", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    return module


def select_epochs(run_dir):
    """{criterion: (checkpoint file relative to outputs/, epoch)} from val_epochs.csv."""
    df = pd.read_csv(run_dir / "outputs/val_epochs.csv").sort_values("epoch").reset_index(drop=True)
    df["smooth"] = df[TPR].rolling(3, center=True, min_periods=1).mean()   # centred 3-epoch mean
    # The loss criterion is the best.pt the training script kept (lowest VAL loss).
    best_epoch = torch.load(run_dir / "outputs/best.pt", map_location="cpu", weights_only=False)["epoch"]
    e_tpr = int(df.loc[df[TPR].idxmax(), "epoch"])        # idxmax returns the first (earliest) maximum
    e_tpr3 = int(df.loc[df["smooth"].idxmax(), "epoch"])
    return {"loss": ("best.pt", int(best_epoch)),
            "tpr": (f"epochs/epoch_{e_tpr:03d}.pt", e_tpr),
            "tpr3": (f"epochs/epoch_{e_tpr3:03d}.pt", e_tpr3)}


def run_inference(keys, device, batch, workers):
    """TEST inference + metrics for the epoch of each criterion, with the run's own evaluation code."""
    for key in keys:
        run, script, _, label = RUNS[key]
        run_dir = HERE / run
        if not (run_dir / "outputs/val_epochs.csv").exists():
            print(f"[{key}] no val_epochs.csv yet, skipped", flush=True)
            continue
        ev = load_module(script)
        ev.DEVICE = torch.device(device)
        ev.CHECKPOINT_DIR = run_dir / "outputs"   # read checkpoints from this run, not the first one
        done_by_epoch = {}
        for criterion, (ckpt, epoch) in select_epochs(run_dir).items():
            out = OUT / key / criterion
            if (out / "metrics.json").exists():                  # resumable: skip what is finished
                print(f"[{key}/{criterion}] already done (epoch {epoch})", flush=True)
            elif epoch in done_by_epoch:  # same epoch as another criterion: copy instead of re-running
                shutil.copytree(done_by_epoch[epoch], out, dirs_exist_ok=True)
                print(f"[{key}/{criterion}] epoch {epoch}, same as {done_by_epoch[epoch].name}", flush=True)
            else:
                print(f"[{key}/{criterion}] epoch {epoch}: {ckpt}", flush=True)
                ev.run_inference(ckpt, batch, workers, 0, out)       # same code as the standard TEST evaluation
                with contextlib.redirect_stdout(io.StringIO()):
                    ev.compute_metrics(out)
            # Record which run, criterion and epoch these predictions belong to.
            meta = json.loads((out / "meta.json").read_text())
            meta.update({"run": key, "criterion": criterion, "selected_epoch": epoch, "label": label})
            (out / "meta.json").write_text(json.dumps(meta, indent=2))
            done_by_epoch.setdefault(epoch, out)


# ------------------------------------------------------------------ comparison (CPU only)
def match(pred, gt, thr):
    """Greedy matching per image by descending confidence, IoU >= thr. Returns a TP flag per row of pred.

    Same rule as match_detections() of the evaluation scripts: the most confident box takes the free
    GT box it overlaps most; duplicates and misses are FPs.
    """
    tp = np.zeros(len(pred), bool)
    gt_by_image = {k: v[["x1", "y1", "x2", "y2"]].to_numpy() for k, v in gt.groupby("image_id")}
    for image_id, group in pred.groupby("image_id"):
        g = gt_by_image.get(image_id)
        if g is None:            # image without masses: all its boxes are FPs
            continue
        order = group.index.to_numpy()[np.argsort(-group["confidence"].to_numpy(), kind="stable")]
        # IoU of every predicted box (rows, by confidence) with every GT box of the image (columns).
        b = pred.loc[order, ["x1", "y1", "x2", "y2"]].to_numpy()
        x1 = np.maximum(b[:, None, 0], g[None, :, 0]); y1 = np.maximum(b[:, None, 1], g[None, :, 1])
        x2 = np.minimum(b[:, None, 2], g[None, :, 2]); y2 = np.minimum(b[:, None, 3], g[None, :, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        union = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[:, None] + ((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]))[None, :] - inter
        ious = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
        used = np.zeros(len(g), bool)
        for row, idx in enumerate(order):
            # GT boxes already taken cannot match again.
            cand = np.where(used, -1.0, ious[row]); j = int(np.argmax(cand))
            if cand[j] >= thr:
                used[j] = True; tp[idx] = True
    return tp


def tables(out_dir, image_study):
    """Matching done once per IoU: {iou: (TP flags, study code)} for all boxes sorted by confidence."""
    pred = pd.read_csv(out_dir / "predictions.csv"); gt = pd.read_csv(out_dir / "ground_truth.csv")
    order = np.argsort(-pred["confidence"].to_numpy(), kind="stable")
    study = image_study.loc[pred["image_id"].to_numpy()[order]].to_numpy()
    return {iou: (match(pred, gt, iou)[order], study) for iou in (0.3, 0.5)}


def metric_values(tab, w, gt_per_study, img_per_study):
    """TPR at several FPPI and AP@0.3 for study weights w (all ones = real TEST; bootstrap otherwise)."""
    n_gt, n_img = w @ gt_per_study, w @ img_per_study
    out = {}
    for iou, (tp, study) in tab.items():
        # Cumulative weighted TP / FP down the confidence ranking = the FROC curve.
        dw = w[study]; ctp = np.cumsum(dw * tp); cfp = np.cumsum(dw * ~tp)
        fppis = (0.5, 1, 2) if iou == 0.3 else (1,)
        for f in fppis:
            k = np.searchsorted(cfp, f * n_img + 1e-9, side="right")   # boxes kept while FP <= f per image
            out[f"TPR@{f:g}FPPI_IoU{iou}"] = ctp[k - 1] / n_gt if k > 0 else 0.0
        if iou == 0.3:
            # AP as in average_precision() of the eval scripts: area under the interpolated PR curve.
            rec = np.concatenate([[0], ctp / n_gt, [1]]); prec = np.concatenate([[1], ctp / np.maximum(ctp + cfp, 1e-12), [0]])
            prec = np.maximum.accumulate(prec[::-1])[::-1]
            out["AP@0.3"] = float(np.sum(np.diff(rec) * prec[1:]))
    return out


def compare():
    """Metrics with CIs for every evaluated (run, criterion), paired differences, CSV and markdown."""
    first = next(iter(OUT.glob("*/loss/meta.json")), None)
    if first is None:
        raise SystemExit("nothing evaluated yet")
    # TEST studies, identical for every run (masses TEST split).
    ev = load_module(RUNS["swin_full"][1])
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, test_records = ev.build_dataset_records()
    images = pd.DataFrame({"image_id": [ev.image_key(r["dicom_path"]) for r in test_records],
                           "gt": [len(r["boxes"]) for r in test_records]})
    images["study"] = images.image_id.str.split("/").str[0]
    studies = np.array(sorted(images.study.unique()))
    images["code"] = np.searchsorted(studies, images.study)
    image_study = images.set_index("image_id")["code"]
    # Per-study counts (denominators). The same bootstrap weights are used for every model, so the
    # differences between two models are paired (same resampled studies).
    gt_per_study = np.bincount(images.code, weights=images["gt"], minlength=len(studies))
    img_per_study = np.bincount(images.code, minlength=len(studies)).astype(float)
    rng = np.random.default_rng(SEED)
    weights = np.stack([np.bincount(rng.integers(0, len(studies), len(studies)), minlength=len(studies))
                        for _ in range(N_BOOT)]).astype(float)
    ones = np.ones(len(studies))

    est, samples, rows, diffs = {}, {}, [], []   # point estimates, bootstrap samples, table rows, differences
    entries = []  # (name, run key, criterion, folder, epoch)
    for key, (_, _, first_run, label) in RUNS.items():
        for criterion in ("loss", "tpr", "tpr3"):
            d = OUT / key / criterion
            if (d / "meta.json").exists():
                entries.append((f"{key}/{criterion}", key, criterion, d, json.loads((d / "meta.json").read_text())["selected_epoch"]))
        # Also the best.pt of the first masses run, to measure run-to-run variation.
        if first_run is not None and (OUT / key / "loss/meta.json").exists():
            entries.append((f"{key}/first_run", key, "first run (masses/)", first_run,
                            json.loads((first_run / "meta.json").read_text())["checkpoint_epoch"]))
    for name, key, criterion, d, epoch in entries:
        meta = json.loads((d / "meta.json").read_text())
        if meta["test_images"] != len(images):    # every entry must use the same TEST split
            raise RuntimeError(f"{name}: TEST split mismatch")
        tab = tables(d, image_study)
        est[name] = metric_values(tab, ones, gt_per_study, img_per_study)
        samples[name] = pd.DataFrame([metric_values(tab, w, gt_per_study, img_per_study) for w in weights])
        for m, v in est[name].items():
            rows.append({"run": key, "label": RUNS[key][3], "criterion": criterion, "epoch": epoch, "metric": m,
                         "estimate": v, "ci_low": samples[name][m].quantile(0.025), "ci_high": samples[name][m].quantile(0.975)})
        print(f"{name}: epoch {epoch}", flush=True)
    # Paired differences: each TPR criterion against loss, and this run's loss against the first run.
    pairs = [(f"{k}/tpr", f"{k}/loss") for k in RUNS] + [(f"{k}/tpr3", f"{k}/loss") for k in RUNS] + \
            [(f"{k}/loss", f"{k}/first_run") for k in RUNS]
    for a, b in pairs:
        if a in est and b in est:
            for m in est[a]:
                d = samples[a][m] - samples[b][m]
                diffs.append({"model": a, "minus": b, "metric": m, "delta": est[a][m] - est[b][m],
                              "ci_low": d.quantile(0.025), "ci_high": d.quantile(0.975),
                              # two-sided bootstrap p: how often the difference crosses 0
                              "p_two_sided": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
    rows, diffs = pd.DataFrame(rows), pd.DataFrame(diffs)
    rows.to_csv(OUT / "selected_epochs.csv", index=False); diffs.to_csv(OUT / "selected_epochs_paired_diff.csv", index=False)

    # Markdown summary.
    lines = ["# Masses: TEST results of the epoch chosen by each criterion", "",
             "| Model | Criterion | Epoch | TPR @0.5 / 1 / 2 FPPI | TPR@1FPPI (95 % CI) | TPR@1FPPI IoU 0.5 | AP@0.3 |",
             "|---|---|---|---|---|---|---|"]
    for name, key, criterion, d, epoch in entries:
        e = est[name]; s = samples[name][TPR]
        lines.append(f"| {RUNS[key][3]} | {criterion} | {epoch} | {e['TPR@0.5FPPI_IoU0.3']:.3f} / {e[TPR]:.3f} / "
                     f"{e['TPR@2FPPI_IoU0.3']:.3f} | {e[TPR]:.3f} ({s.quantile(.025):.3f}-{s.quantile(.975):.3f}) | "
                     f"{e['TPR@1FPPI_IoU0.5']:.3f} | {e['AP@0.3']:.3f} |")
    lines += ["", "## Paired differences (TPR@1FPPI, IoU 0.3)", "", "| Model | minus | delta (95 % CI) | p |", "|---|---|---|---|"]
    for _, r in diffs[diffs.metric == TPR].iterrows():
        lines.append(f"| {r.model} | {r.minus} | {r.delta:+.3f} ({r.ci_low:+.3f} to {r.ci_high:+.3f}) | {r.p_two_sided:.3f} |")
    (OUT / "selected_epochs.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", nargs="+", choices=list(RUNS), default=list(RUNS))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    if not args.compare_only:                 # GPU part; the comparison needs CPU only
        run_inference(args.runs, args.device, args.batch, args.workers)
    compare()
