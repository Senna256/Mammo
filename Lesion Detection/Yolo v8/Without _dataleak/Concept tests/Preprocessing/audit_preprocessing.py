#!/usr/bin/env python3
"""Phase A of the preprocessing review: check that the current pipeline does what it should.

Runs the exact preprocessing of the training scripts (functions imported from
train_swin_positives_masses.py, not copied) on every TRAIN / VAL / TEST image of the masses
experiment and saves, without training anything:

    outputs/images.csv   one row per image: photometric, laterality, density, size, background
                         threshold, ROI fallback, share of the canvas that is padding...
    outputs/boxes.csv    one row per CSV mass box: size before / after, share of the box kept by
                         the crop, saturation and contrast inside the box in the final image
    outputs/previews/    final 1024 x 1024 images of the positives (PNG, grey) for the visual grid

Usage:
    python audit_preprocessing.py --limit 50     # quick check
    python audit_preprocessing.py                # all images (CPU, multiprocessing)
    python audit_preprocessing.py --variant bgfix  # same, with background_fix.py (outputs/bgfix/)
"""
import argparse
import contextlib
import importlib.util
import io
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

HERE = Path(__file__).resolve().parent
TRAIN_SCRIPT = HERE.parents[1] / "masses/swin/Train/positives/train_swin_positives_masses.py"
OUT_DIR = HERE / "outputs"
PREVIEW_DIR = OUT_DIR / "previews"

# Load the training script as a module: same preprocessing functions and constants. main() is not run.
sys.path.insert(0, str(TRAIN_SCRIPT.parent))
spec = importlib.util.spec_from_file_location("train_module", TRAIN_SCRIPT)
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
from mammo_prep.artifacts import background_threshold  # same function detect_breast_roi uses

IMG_SIZE = tr.IMG_SIZE


def box_stats(final, x1, y1, x2, y2):
    """Saturation and contrast of one box in the final grey image (pixel coordinates)."""
    h, w = final.shape
    xa, ya, xb, yb = int(np.floor(x1)), int(np.floor(y1)), int(np.ceil(x2)), int(np.ceil(y2))
    xa, ya, xb, yb = max(0, xa), max(0, ya), min(w, xb), min(h, yb)
    inside = final[ya:yb, xa:xb].astype(np.float32)
    # Ring around the box, half the box size wide, only breast pixels (> 0)
    mx, my = max(2, (xb - xa) // 2), max(2, (yb - ya) // 2)
    ra, rb, rc, rd = max(0, xa - mx), max(0, ya - my), min(w, xb + mx), min(h, yb + my)
    ring_mask = np.zeros_like(final, dtype=bool)
    ring_mask[rb:rd, ra:rc] = True
    ring_mask[ya:yb, xa:xb] = False
    ring = final[ring_mask & (final > 0)].astype(np.float32)
    out = {
        "sat_high": float((inside >= 255).mean()) if inside.size else np.nan,
        "sat_low": float((inside <= 0).mean()) if inside.size else np.nan,
        "mean_in": float(inside.mean()) if inside.size else np.nan,
        "mean_ring": float(ring.mean()) if ring.size else np.nan,
        "std_ring": float(ring.std()) if ring.size else np.nan,
    }
    out["contrast"] = ((out["mean_in"] - out["mean_ring"]) / out["std_ring"]
                       if ring.size and out["std_ring"] > 0 else np.nan)
    return out


def audit_one(args):
    split, record, meta = args
    path = record["dicom_path"]
    ds = pydicom.dcmread(str(path), stop_before_pixels=True)

    # --- the exact steps of VindrDataset.__getitem__ (without augmentation) ---
    image = tr.preprocess_dicom(path)
    orig_h, orig_w = image.shape
    labels = tr.boxes_to_yolo(record["boxes"], orig_w, orig_h)
    resized, _ = tr.resize_keep_aspect(image, IMG_SIZE)
    rh, rw = resized.shape
    x1, y1, x2, y2 = tr.detect_breast_roi(resized)
    crop = resized[y1:y2, x1:x2]
    labels_roi = tr.transform_boxes_to_roi(labels, rw, rh, x1, y1, x2, y2)
    final, scale, pad_x, pad_y = tr.resize_and_pad(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR), IMG_SIZE)
    labels_final = tr.transform_boxes_to_padded_image(labels_roi, crop.shape[1], crop.shape[0],
                                                     scale, pad_x, pad_y, IMG_SIZE)
    final = final[:, :, 0]

    content_w, content_h = round(crop.shape[1] * scale), round(crop.shape[0] * scale)
    inside = final[pad_y:pad_y + content_h, pad_x:pad_x + content_w]
    thr = background_threshold(resized)
    breast = inside[inside > thr]
    img_row = {
        "split": split, "study_id": record["study_id"], "image_id": record["image_id"],
        "positive": bool(record["boxes"]), "n_boxes_csv": len(record["boxes"]),
        "n_boxes_final": len(labels_final),
        "photometric": str(getattr(ds, "PhotometricInterpretation", "")),
        "manufacturer": str(getattr(ds, "Manufacturer", "")),
        "laterality": meta.get("laterality", ""), "view": meta.get("view_position", ""),
        "density": meta.get("breast_density", ""),
        "orig_h": orig_h, "orig_w": orig_w,
        "bg_threshold": thr,
        "roi_fallback": (x1, y1, x2, y2) == (0, 0, rw, rh),
        "roi_area_frac": (x2 - x1) * (y2 - y1) / (rw * rh),
        "padding_frac": 1.0 - content_w * content_h / IMG_SIZE ** 2,
        "total_scale": scale * rh / orig_h,  # final px per original px
        "breast_sat_high": float((breast >= 255).mean()) if breast.size else np.nan,
        "breast_mean": float(breast.mean()) if breast.size else np.nan,
    }

    # --- one row per CSV box, followed through the pipeline ---
    box_rows = []
    s_resize = rh / orig_h
    for k, (bx1, by1, bx2, by2) in enumerate(record["boxes"]):
        # Box in the resized image and its part inside the ROI
        rx1, ry1, rx2, ry2 = bx1 * s_resize, by1 * s_resize, bx2 * s_resize, by2 * s_resize
        ix1, iy1 = max(rx1, x1), max(ry1, y1)
        ix2, iy2 = min(rx2, x2), min(ry2, y2)
        area = (rx2 - rx1) * (ry2 - ry1)
        kept = max(0, ix2 - ix1) * max(0, iy2 - iy1) / area if area > 0 else 0.0
        row = {"split": split, "study_id": record["study_id"], "image_id": record["image_id"],
               "box": k, "orig_w": bx2 - bx1, "orig_h": by2 - by1, "kept_frac": kept}
        if kept > 0:
            fx1 = (ix1 - x1) * scale + pad_x
            fy1 = (iy1 - y1) * scale + pad_y
            fx2 = (ix2 - x1) * scale + pad_x
            fy2 = (iy2 - y1) * scale + pad_y
            row.update(final_x1=fx1, final_y1=fy1, final_x2=fx2, final_y2=fy2,
                       final_w=fx2 - fx1, final_h=fy2 - fy1, **box_stats(final, fx1, fy1, fx2, fy2))
        box_rows.append(row)

    if record["boxes"]:
        cv2.imwrite(str(PREVIEW_DIR / f"{record['study_id']}_{record['image_id']}.png"), final)
    return img_row, box_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N images of each split")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--variant", choices=["current", "bgfix"], default="current",
                        help="bgfix: subtract the background before windowing (background_fix.py)")
    parser.add_argument("--window", default=None,
                        help="another windowing method (windowing_variants.py); outputs/window_<method>/")
    parser.add_argument("--positives-only", action="store_true", help="only the mass-positive images")
    args = parser.parse_args()

    global OUT_DIR, PREVIEW_DIR
    if args.variant == "bgfix":
        from background_fix import preprocess_dicom_bgfix
        tr.preprocess_dicom = preprocess_dicom_bgfix  # the workers are forked after this line
        OUT_DIR = HERE / "outputs" / "bgfix"
        PREVIEW_DIR = OUT_DIR / "previews"
    if args.window:
        from windowing_variants import VARIANTS, make_combo, make_preprocess, make_variant
        # a mammo_prep method (LINEAR), a "<method>__<VOI function>" pair, or one of the VARIANTS
        if "__" in args.window:
            tr.preprocess_dicom = make_combo(args.window)  # the workers are forked after this line
        elif args.window in VARIANTS:
            tr.preprocess_dicom = make_variant(args.window)
        else:
            tr.preprocess_dicom = make_preprocess(args.window)
        OUT_DIR = HERE / "outputs" / f"window_{args.window}"
        PREVIEW_DIR = OUT_DIR / "previews"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        train, val, test = tr.build_dataset_records()

    # CSV metadata per image (laterality, view, density): first row of each image
    df = pd.read_csv(tr.ANNOTATIONS_CSV, dtype={"study_id": str, "image_id": str})
    meta = (df.drop_duplicates("image_id").set_index("image_id")
              [["laterality", "view_position", "breast_density"]].to_dict("index"))

    jobs = []
    for split, records in (("train", train), ("val", val), ("test", test)):
        for r in records[:args.limit]:
            if args.positives_only and not r["boxes"]:
                continue
            jobs.append((split, r, meta.get(r["image_id"], {})))
    print(f"Images: {len(jobs):,}", flush=True)

    img_rows, box_rows = [], []
    with Pool(args.workers) as pool:
        for i, (img_row, rows) in enumerate(pool.imap_unordered(audit_one, jobs, chunksize=8), 1):
            img_rows.append(img_row)
            box_rows.extend(rows)
            if i % 1000 == 0 or i == len(jobs):
                print(f"  {i:,}/{len(jobs):,}", flush=True)

    pd.DataFrame(img_rows).to_csv(OUT_DIR / "images.csv", index=False)
    pd.DataFrame(box_rows).to_csv(OUT_DIR / "boxes.csv", index=False)
    print(f"Saved {OUT_DIR / 'images.csv'} and {OUT_DIR / 'boxes.csv'}", flush=True)


if __name__ == "__main__":
    main()
