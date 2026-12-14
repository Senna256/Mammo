#!/usr/bin/env python3
"""Example VAL images with the predictions of every step 2 model (positives regime).

Two modes:
    predict <key> [--regime positives|4k|full]
                    runs the checkpoint of the lowest-VAL-loss epoch of one model on every VAL image,
                    with exactly the inference and post-processing of eval_val_epochs.py (NMS 0.70,
                    at most 10 boxes per image, no confidence floor; YOLO12-L through run_nms), and
                    writes outputs/val_examples/[<regime folder>/]<key>/predictions.csv and ground_truth.csv.
    plot            draws a grid: one row per example image, one column per model. Each model is shown
                    at its own 1 FPPI operating point on VAL (IoU 0.30), as visualize_pairs.py did on TEST:
                    ground truth yellow dashed, TP green, FP red, the number is the confidence.

VAL only; TEST is never used. All five models share the same preprocessing, so the image is the same in
every column. Outputs stay in outputs/ (gitignored): they contain VinDr-Mammo images.

    CUDA_VISIBLE_DEVICES="" python val_examples.py predict swin_frcnn
    python val_examples.py plot --n-pos 6 --n-neg 2
"""
import argparse
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
MASSES = HERE.parent / "masses"
OUT = HERE / "outputs" / "val_examples"

# key: (name shown, eval script with data + model definition, run directory)
MODELS = {
    "swin": ("Swin-T + YOLOv8", MASSES / "swin/Test/positives/eval_swin_positives_masses.py", HERE / "swin/Train/positives"),
    "swin_frcnn": ("Swin-T + FPN + Faster R-CNN", HERE / "swin_frcnn/Test/positives/eval_swin_frcnn_positives_masses.py",
                   HERE / "swin_frcnn/Train/positives"),
    "vit": ("ViT-S + YOLOv8", MASSES / "vit/Test/positives/eval_vit_positives_masses.py", HERE / "vit/Train/positives"),
    "vit_frcnn": ("ViT-S + FPN + Faster R-CNN", HERE / "vit_frcnn/Test/positives/eval_vit_frcnn_positives_masses.py",
                  HERE / "vit_frcnn/Train/positives"),
    "yolo12l": ("YOLO12-L", HERE / "yolo12l/Test/positives/eval_yolo12l_positives_masses.py", HERE / "yolo12l/Train/positives"),
    "resnet_frcnn": ("ResNet-50 + FPN + Faster R-CNN (COCO)", HERE / "resnet_frcnn/Test/positives/eval_resnet_frcnn_positives_masses.py",
                     HERE / "resnet_frcnn/Train/positives"),
}
# Folder of each regime and the short name used in the eval script file names (eval_4k_swin_masses.py, ...).
REGIMES = {"positives": ("positives", None), "4k": ("4k images", "4k"), "full": ("full_dataset", "full")}


def model_spec(key, regime):
    """(name, eval script, run directory, output folder) of one model in one regime."""
    name, eval_script, run_dir = MODELS[key]
    if regime == "positives":
        return name, eval_script, run_dir, OUT / key
    folder, short = REGIMES[regime]
    eval_script = eval_script.parent.parent / folder / f"eval_{short}_{key}_masses.py"
    return name, eval_script, run_dir.parent / folder, OUT / folder / key
OPERATING_IOU, OPERATING_FPPI = 0.30, 1.0
GT_COLOR, TP_COLOR, FP_COLOR = "#f5c518", "#1baf7a", "#e5484d"


def load_module(eval_script):
    spec = importlib.util.spec_from_file_location("eval_module", eval_script)
    ev = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(eval_script.parent))
    spec.loader.exec_module(ev)
    return ev


def lowest_loss_epoch(run_dir):
    df = pd.read_csv(run_dir / "outputs" / "val_epochs.csv")
    return int(df.loc[df.val_loss.idxmin(), "epoch"])


def predict(key, threads, workers, regime="positives"):
    from torch.utils.data import DataLoader
    from ultralytics.utils.nms import non_max_suppression
    torch.set_num_threads(threads)
    name, eval_script, run_dir, out = model_spec(key, regime)
    ev = load_module(eval_script)
    epoch = lowest_loss_epoch(run_dir)
    with contextlib.redirect_stdout(io.StringIO()):
        _, val_records, _ = ev.build_dataset_records()
        model = ev.build_model(pretrained=False)
    checkpoint = torch.load(run_dir / "outputs" / "epochs" / f"epoch_{epoch:03d}.pt", map_location=ev.DEVICE,
                            weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(ev.DEVICE).eval()
    loader = DataLoader(ev.VindrDataset(val_records, ev.IMG_SIZE), batch_size=4, shuffle=False,
                        num_workers=workers, collate_fn=ev.collate_fn)
    rows, gt_rows = [], []
    for i, (images, targets, paths) in enumerate(loader):
        keys = [ev.image_key(p) for p in paths]
        boxes = targets["bboxes"].numpy() * ev.IMG_SIZE
        for b, (cx, cy, w, h) in zip(targets["batch_idx"].numpy(), boxes):
            gt_rows.append((keys[int(b)], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        # Same rounding to uint8 as eval_val_epochs.py, so the predictions are the ones behind val_epochs.csv.
        images = (images * 255).round().div(255).to(ev.DEVICE)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=ev.DEVICE.type == "cuda"):
            output = model(images)
        decoded = (output[0] if isinstance(output, (tuple, list)) else output).float()
        if hasattr(ev, "run_nms"):
            detections = ev.run_nms(decoded)
        else:
            # On CPU the NMS is slower than on GPU; without a time limit the result is the GPU one (same NMS).
            detections = non_max_suppression(decoded, conf_thres=ev.CONF_THRESHOLD, iou_thres=ev.NMS_IOU_THRESHOLD,
                                             max_det=ev.MAX_DETECTIONS, max_time_img=3600)
        for image_id, det in zip(keys, detections):
            for x1, y1, x2, y2, conf, _ in det.cpu().numpy().tolist():
                rows.append((image_id, conf, x1, y1, x2, y2))
        if i % 20 == 0:
            print(f"{key}: batch {i}/{len(loader)}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame(rows, columns=["image_id", "confidence", "x1", "y1", "x2", "y2"])
    predictions.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(gt_rows, columns=["image_id", "x1", "y1", "x2", "y2"]).to_csv(out / "ground_truth.csv", index=False)
    # Check against val_epochs.csv: the TPR@1FPPI of these predictions must match the stored one.
    ground_truth = pd.read_csv(out / "ground_truth.csv")
    n_images, total_gt = len(val_records), sum(len(r["boxes"]) for r in val_records)
    tp = ev.match_detections(predictions, ground_truth, OPERATING_IOU)
    tpr = ev.tpr_at_fppi(np.cumsum(tp), np.cumsum(~tp), total_gt, n_images, OPERATING_FPPI)
    stored = pd.read_csv(run_dir / "outputs" / "val_epochs.csv").set_index("epoch").loc[epoch, "TPR@1FPPI_IoU0.3"]
    (out / "meta.txt").write_text(f"{name}\nepoch {epoch}\nn_images {n_images}\ntotal_gt {total_gt}\n"
                                  f"TPR@1FPPI {tpr:.4f} (val_epochs.csv {stored:.4f})\n")
    print(f"{key}: epoch {epoch}, TPR@1FPPI {tpr:.4f} (val_epochs.csv {stored:.4f})", flush=True)


def operating_threshold(ev, predictions, ground_truth, n_images):
    """Lowest confidence kept when the model is at 1 false positive per VAL image (IoU 0.30)."""
    predictions = predictions.sort_values("confidence", ascending=False).reset_index(drop=True)
    tp = ev.match_detections(predictions, ground_truth, OPERATING_IOU)
    cum_fp = np.cumsum(~tp)
    allowed = np.nonzero(cum_fp <= OPERATING_FPPI * n_images)[0]
    return float(predictions.confidence.iloc[allowed[-1]]) if len(allowed) else 1.0


def plot(n_pos, n_neg, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    ev = load_module(MODELS["swin"][1])
    with contextlib.redirect_stdout(io.StringIO()):
        _, val_records, _ = ev.build_dataset_records()
    n_images = len(val_records)
    data = {}
    for key, (name, eval_script, run_dir) in MODELS.items():
        pred = pd.read_csv(OUT / key / "predictions.csv")
        gt = pd.read_csv(OUT / key / "ground_truth.csv")
        data[key] = (name, pred, gt, operating_threshold(ev, pred, gt, n_images))
        print(f"{name}: 1 FPPI threshold {data[key][3]:.4f}")
    gt = data["swin"][2]
    rng = np.random.default_rng(seed)
    keys = {ev.image_key(r["dicom_path"]): r for r in val_records}
    with_mass = sorted(k for k, r in keys.items() if len(r["boxes"]))
    without = sorted(k for k, r in keys.items() if not len(r["boxes"]))
    chosen = list(rng.choice(with_mass, n_pos, replace=False)) + list(rng.choice(without, n_neg, replace=False))
    by_key = {k: keys[k] for k in chosen}
    dataset = ev.VindrDataset([by_key[k] for k in chosen], ev.IMG_SIZE)

    cols = len(MODELS)
    fig, axes = plt.subplots(len(chosen), cols, figsize=(3.2 * cols, 3.4 * len(chosen)))
    for row, image_id in enumerate(chosen):
        image = dataset[row][0][0].numpy()
        for col, (key, (name, pred, gtk, thr)) in enumerate(data.items()):
            ax = axes[row, col]
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            g = gtk[gtk.image_id == image_id]
            for x1, y1, x2, y2 in g[["x1", "y1", "x2", "y2"]].to_numpy():
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=GT_COLOR, lw=1.6, ls="--"))
            p = pred[(pred.image_id == image_id) & (pred.confidence >= thr)]
            found = 0
            for x1, y1, x2, y2, conf in p[["x1", "y1", "x2", "y2", "confidence"]].to_numpy():
                ious = [ev.iou_matrix(np.array([[x1, y1, x2, y2]]), np.array([b]))[0, 0]
                        for b in g[["x1", "y1", "x2", "y2"]].to_numpy()] if len(g) else [0]
                hit = max(ious) >= OPERATING_IOU
                found += hit
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=TP_COLOR if hit else FP_COLOR, lw=1.4))
                ax.text(x1, y1 - 6, f"{conf:.2f}", color=TP_COLOR if hit else FP_COLOR, fontsize=7)
            if row == 0:
                ax.set_title(name, fontsize=9)
            n = len(p)
            mass = ("trobada" if found else "no trobada") if len(g) else "sense massa"
            ax.set_xlabel(f"{n} {'caixa' if n == 1 else 'caixes'} · {mass}", fontsize=8)
    handles = [Line2D([], [], color=GT_COLOR, ls="--", label="massa real"), Line2D([], [], color=TP_COLOR, label="encert (IoU ≥ 0,3)"),
               Line2D([], [], color=FP_COLOR, label="falsa alarma")]
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.suptitle("VAL, règim positives, època de loss de validació més baixa; cada model al seu punt d'1 falsa alarma per imatge",
                 y=0.995, fontsize=11)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.982), ncol=3, fontsize=10, frameon=False)
    path = OUT / "val_examples_positives.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("predict"); p.add_argument("key", choices=MODELS)
    p.add_argument("--regime", choices=REGIMES, default="positives")
    p.add_argument("--threads", type=int, default=20); p.add_argument("--workers", type=int, default=4)
    q = sub.add_parser("plot"); q.add_argument("--n-pos", type=int, default=6); q.add_argument("--n-neg", type=int, default=2)
    q.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    predict(a.key, a.threads, a.workers, a.regime) if a.mode == "predict" else plot(a.n_pos, a.n_neg, a.seed)
