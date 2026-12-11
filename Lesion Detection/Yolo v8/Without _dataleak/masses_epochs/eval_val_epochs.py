#!/usr/bin/env python3
"""Detection metrics on VAL for every saved epoch of one masses_epochs run.

The training scripts of masses_epochs/ save the model weights every SAVE_EVERY epochs in
outputs/epochs/epoch_NNN.pt. This script evaluates each of them on VAL with exactly the TEST
protocol of the evaluation scripts (NMS IoU 0.70, at most 10 boxes per image, no confidence
floor, greedy matching by confidence), so that the epoch can be chosen by a detection metric
instead of the VAL loss. TEST is never used here.

The data, preprocessing and model come from the evaluation script of the same model and regime,
imported as a module (masses/<model>/Test/<regime>/eval_*_masses.py, or the ViT-B one in
masses_epochs/vit_base/Test/positives/). The VAL images are preprocessed once and kept in RAM.

Output: <run>/outputs/val_epochs.csv, one row per epoch (appended, so a rerun skips the epochs
already done):
    epoch, val_loss, TPR@{0.25,0.5,1,2}FPPI at IoU 0.3, TPR@1FPPI at IoU 0.5, AP@0.3, AP@0.5

Usage: python eval_val_epochs.py <eval script> <run folder with outputs/epochs/> [--batch 8]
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
from torch.utils.data import DataLoader
from tqdm import tqdm
from ultralytics.utils.nms import non_max_suppression

parser = argparse.ArgumentParser()
parser.add_argument("eval_script", type=Path)
parser.add_argument("run_dir", type=Path)
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--workers", type=int, default=16)
args = parser.parse_args()

# Load the evaluation script as a module (data, preprocessing, model, matching and metric functions).
spec = importlib.util.spec_from_file_location("eval_module", args.eval_script.resolve())
ev = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(args.eval_script.resolve().parent))
spec.loader.exec_module(ev)

# Saved epochs still to evaluate: those already in val_epochs.csv are skipped (resumable).
epochs_dir = args.run_dir / "outputs" / "epochs"
out_csv = args.run_dir / "outputs" / "val_epochs.csv"
done = set(pd.read_csv(out_csv)["epoch"]) if out_csv.exists() else set()
checkpoints = sorted(p for p in epochs_dir.glob("epoch_*.pt") if int(p.stem.split("_")[1]) not in done)
print(f"{args.run_dir}: {len(checkpoints)} epochs to evaluate ({len(done)} already done)", flush=True)
if not checkpoints:
    sys.exit(0)

# VAL images, preprocessed once (grey uint8, the 3 channels are identical) and the GT boxes.
with contextlib.redirect_stdout(io.StringIO()):
    _, val_records, _ = ev.build_dataset_records()
loader = DataLoader(ev.VindrDataset(val_records, ev.IMG_SIZE), batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, collate_fn=ev.collate_fn)
batches, gt_rows = [], []
for images, targets, paths in tqdm(loader, desc="VAL preprocessing", unit="batch", dynamic_ncols=True):
    # Keep one channel as uint8 (4x less RAM than float); rebuilt to 3 float channels at inference.
    batches.append(((images[:, 0] * 255).round().to(torch.uint8), [ev.image_key(p) for p in paths]))
    # GT boxes from normalised (cx, cy, w, h) to pixel corners.
    boxes = targets["bboxes"].numpy() * ev.IMG_SIZE
    for b, (cx, cy, w, h) in zip(targets["batch_idx"].numpy(), boxes):
        gt_rows.append((ev.image_key(paths[int(b)]), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
ground_truth = pd.DataFrame(gt_rows, columns=["image_id", "x1", "y1", "x2", "y2"])
# Sensitivity is divided by every GT box in the CSV (as in the TEST evaluation), even if preprocessing dropped one.
n_images, total_gt = len(val_records), sum(len(r["boxes"]) for r in val_records)
print(f"VAL: {n_images:,} images, {total_gt} GT boxes ({len(ground_truth)} kept by preprocessing)", flush=True)

# Build the network once (no ImageNet download needed: weights come from each checkpoint).
with contextlib.redirect_stdout(io.StringIO()):
    model = ev.build_model(pretrained=False)
model.eval()

# For each saved epoch: load its weights, predict on the cached VAL batches, compute the metrics.
for path in tqdm(checkpoints, desc="Epochs", unit="epoch", dynamic_ncols=True):
    checkpoint = torch.load(path, map_location=ev.DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    rows = []
    for grey, image_ids in batches:
        # uint8 grey -> float in [0, 1], repeated to the 3 channels the backbone expects.
        images = grey.to(ev.DEVICE).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=ev.DEVICE.type == "cuda"):
            output = model(images)
        decoded = (output[0] if isinstance(output, (tuple, list)) else output).float()
        # Same post-processing as the TEST evaluation (NMS 0.70, at most 10 boxes per image).
        # YOLO12-L's eval script defines run_nms (same NMS on its top-K candidates, see PRE_NMS_TOP_K there).
        if hasattr(ev, "run_nms"):
            detections = ev.run_nms(decoded)
        else:
            detections = non_max_suppression(decoded, conf_thres=ev.CONF_THRESHOLD, iou_thres=ev.NMS_IOU_THRESHOLD,
                                             max_det=ev.MAX_DETECTIONS)
        for image_id, det in zip(image_ids, detections):
            for x1, y1, x2, y2, conf, _ in det.cpu().numpy().tolist():
                rows.append((image_id, conf, x1, y1, x2, y2))
    predictions = pd.DataFrame(rows, columns=["image_id", "confidence", "x1", "y1", "x2", "y2"])

    # The VAL loss was stored in the checkpoint by the training script.
    row = {"epoch": checkpoint["epoch"], "val_loss": checkpoint.get("val_loss")}
    for iou in (0.3, 0.5):
        # TP flag per box, in descending confidence order; cumulative sums give the FROC / PR curve.
        tp = ev.match_detections(predictions, ground_truth, iou)
        cum_tp, cum_fp = np.cumsum(tp), np.cumsum(~tp)
        row[f"AP@{iou}"] = ev.average_precision(cum_tp, cum_fp, total_gt)
        for fppi in ((0.25, 0.5, 1.0, 2.0) if iou == 0.3 else (1.0,)):
            row[f"TPR@{fppi:g}FPPI_IoU{iou}"] = ev.tpr_at_fppi(cum_tp, cum_fp, total_gt, n_images, fppi)
    # Append after every epoch, so an interrupted run loses at most one epoch.
    pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)

# Rewrite the CSV sorted by epoch and print the epoch each rule would pick.
df = pd.read_csv(out_csv).sort_values("epoch")
df.to_csv(out_csv, index=False)
best_loss = df.loc[df.val_loss.idxmin()]
best_tpr = df.loc[df["TPR@1FPPI_IoU0.3"].idxmax()]
print(f"Lowest VAL loss: epoch {best_loss.epoch:.0f} (loss {best_loss.val_loss:.3f}, "
      f"VAL TPR@1FPPI {best_loss['TPR@1FPPI_IoU0.3']:.3f})")
print(f"Best VAL TPR@1FPPI: epoch {best_tpr.epoch:.0f} (TPR {best_tpr['TPR@1FPPI_IoU0.3']:.3f}, "
      f"loss {best_tpr.val_loss:.3f})")
