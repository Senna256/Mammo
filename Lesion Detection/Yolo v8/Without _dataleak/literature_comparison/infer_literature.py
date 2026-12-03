#!/usr/bin/env python3
"""TEST inference with the settings needed to compare with published VinDr-Mammo results.

The standard evaluation keeps at most 10 boxes per image after NMS at IoU 0.70. Published
results use other post-processing:
    - COCO-style mAP50 (Buyukdemirci & Saritas 2026, Mammo-CLIP, Exemplar Med-DETR):
      up to 100 boxes per image.
    - TransReg (Nguyen et al. 2023): NMS at IoU 0.1 (following Ribli et al. 2018).

This script reuses, unchanged, the data, preprocessing, model and checkpoint of one evaluation
script (imported as a module) and writes two prediction files for the same forward pass:
    predictions_nms070.csv   NMS IoU 0.70, at most 100 boxes per image
    predictions_nms010.csv   NMS IoU 0.10, at most 100 boxes per image
plus ground_truth.csv and meta.json, in literature_comparison/outputs/<set>/<experiment>/.

Usage: python infer_literature.py <path to eval_*.py> <set> [--checkpoint F --name N --device cuda:0]
"""
import argparse
import contextlib
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from ultralytics.utils.nms import non_max_suppression

HERE = Path(__file__).resolve().parent
MAX_DETECTIONS = 100                                 # COCO keeps up to 100 boxes per image
NMS_SETTINGS = {"nms070": 0.70, "nms010": 0.10}      # output file suffix -> NMS IoU threshold

parser = argparse.ArgumentParser()
parser.add_argument("eval_script", type=Path)
parser.add_argument("set", help="output set name: lesions, masses, or e.g. masses_epochs_loss")
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--workers", type=int, default=16)
parser.add_argument("--checkpoint", type=Path, default=None,
                    help="checkpoint file (default: best.pt of the eval script's CHECKPOINT_DIR)")
parser.add_argument("--name", default=None, help="output folder name (default: the eval script's EXPERIMENT)")
parser.add_argument("--device", default=None, help="e.g. cuda:0 (default: the eval script's DEVICE)")
args = parser.parse_args()

# Load the evaluation script as a module: same dataset records, preprocessing, model builder and
# constants as the standard evaluation, without copying code. Its main() is not run.
script = args.eval_script.resolve()
sys.path.insert(0, str(script.parent))
spec = importlib.util.spec_from_file_location("eval_module", script)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

if args.device:
    ev.DEVICE = torch.device(args.device)
out_dir = HERE / "outputs" / args.set / (args.name or ev.EXPERIMENT)
out_dir.mkdir(parents=True, exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):     # hide the dataset summary the eval script prints
    _, _, test_records = ev.build_dataset_records()
checkpoint_path = args.checkpoint.resolve() if args.checkpoint else ev.CHECKPOINT_DIR / "best.pt"
model, checkpoint = ev.load_model(checkpoint_path)
print(f"[{args.set}/{args.name or ev.EXPERIMENT}] {checkpoint_path} (epoch {checkpoint.get('epoch')}) | "
      f"TEST images {len(test_records):,}", flush=True)

loader = DataLoader(ev.VindrDataset(test_records, ev.IMG_SIZE), batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True, collate_fn=ev.collate_fn)
rows = {k: [] for k in NMS_SETTINGS}   # one prediction list per NMS setting
gt_rows = []                           # GT boxes as the model sees them (after resize / letterbox)
start = time.time()
for images, targets, paths in tqdm(loader, desc=ev.EXPERIMENT, unit="batch", dynamic_ncols=True):
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=ev.DEVICE.type == "cuda"):
        output = model(images.to(ev.DEVICE, non_blocking=True))
    # In eval mode the YOLOv8 head returns (decoded boxes, raw maps); keep the decoded boxes.
    decoded = (output[0] if isinstance(output, (tuple, list)) else output).float()
    # Same forward pass, two post-processings: only the NMS IoU threshold changes.
    for key, nms_iou in NMS_SETTINGS.items():
        detections = non_max_suppression(decoded, conf_thres=ev.CONF_THRESHOLD, iou_thres=nms_iou,
                                         max_det=MAX_DETECTIONS)
        for i, det in enumerate(detections):
            image_id = ev.image_key(paths[i])
            for x1, y1, x2, y2, conf, _ in det.cpu().numpy().tolist():
                rows[key].append((image_id, conf, x1, y1, x2, y2))
    # GT boxes come normalised as (cx, cy, w, h); convert to pixel corners like the predictions.
    boxes = targets["bboxes"].numpy() * ev.IMG_SIZE
    for batch_index, (cx, cy, w, h) in zip(targets["batch_idx"].numpy(), boxes):
        gt_rows.append((ev.image_key(paths[int(batch_index)]), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))

# Save predictions, GT and a meta.json describing the run (checkpoint, epoch, settings, counts).
for key in NMS_SETTINGS:
    pd.DataFrame(rows[key], columns=["image_id", "confidence", "x1", "y1", "x2", "y2"]).to_csv(
        out_dir / f"predictions_{key}.csv", index=False)
pd.DataFrame(gt_rows, columns=["image_id", "x1", "y1", "x2", "y2"]).to_csv(out_dir / "ground_truth.csv", index=False)
(out_dir / "meta.json").write_text(json.dumps({
    "set": args.set, "experiment": args.name or ev.EXPERIMENT, "label": ev.EXPERIMENT_LABEL,
    "evaluation_script": str(script), "checkpoint": str(checkpoint_path),
    "checkpoint_epoch": checkpoint.get("epoch"), "img_size": ev.IMG_SIZE,
    "test_images": len(test_records), "csv_gt_boxes": sum(len(r["boxes"]) for r in test_records),
    "gt_boxes_after_preprocessing": len(gt_rows), "max_detections": MAX_DETECTIONS,
    "nms_settings": NMS_SETTINGS, "conf_threshold": ev.CONF_THRESHOLD,
    "inference_seconds": round(time.time() - start, 1)}, indent=2))
print(f"[{args.set}/{args.name or ev.EXPERIMENT}] done in {(time.time() - start) / 60:.1f} min -> {out_dir}", flush=True)
