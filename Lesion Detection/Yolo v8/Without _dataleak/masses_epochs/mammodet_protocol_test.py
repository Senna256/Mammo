"""TEST results under MammoDet's FROC protocol (IoU 0.2), for comparison with MammoDet (masses only).

Uses froc() and sens_at() from MammoDet's own froc_omidb.py on our saved TEST predictions: detections
with score >= 0.01 (MammoDet's inference threshold; also without it, "all 10/image", because the
YOLOv8-type heads give low scores and the cut can end their curve early), IoU >= 0.2, repeated hits on an already found mass
ignored (neither TP nor FP), over all 3,862 TEST images. No model is run.
Output: Test/outputs/step2_comparison/mammodet_protocol.csv
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, "/home/enric/MammoDet")
from froc_omidb import froc, sens_at, FP_POINTS  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "Test" / "outputs"
N_TEST_IMAGES = 3862
MODELS = ["swin", "vit", "swin_fpn_yolo", "swin_frcnn", "vit_frcnn", "yolo12l", "resnet_frcnn"]


def run(key, regime, iou=0.2, min_score=0.01):
    d = OUT / (f"{key}_{regime}" + ("/loss" if key in ("swin", "vit") else ""))
    pred, gt = pd.read_csv(d / "predictions.csv"), pd.read_csv(d / "ground_truth.csv")
    ids = sorted(set(pred.image_id) | set(gt.image_id))
    assert len(ids) <= N_TEST_IMAGES
    images = [{"id": i} for i in ids] + [{"id": f"_no_detections_{k}"} for k in range(N_TEST_IMAGES - len(ids))]
    gt_json = {"images": images, "annotations": [
        {"image_id": r.image_id, "bbox": [r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1]} for r in gt.itertuples()]}
    p = pred[pred.confidence >= min_score]
    dets = [{"image_id": r.image_id, "score": r.confidence, "bbox": [r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1]}
            for r in p.itertuples()]
    fppi, sens, _, n_img, n_les = froc(gt_json, dets, iou)
    return dict(zip([f"FPPI {x:g}" for x in FP_POINTS], sens_at(fppi, sens, FP_POINTS)))


if __name__ == "__main__":
    rows = []
    for k in MODELS:
        for r in ["positives", "4k", "full"]:
            for ms, name in ((0.01, "score >= 0.01"), (0.0, "all 10/image")):
                rows.append({"model": k, "regime": r, "detections": name, **{a: round(b, 3) for a, b in run(k, r, min_score=ms).items()}})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "step2_comparison" / "mammodet_protocol.csv", index=False)
