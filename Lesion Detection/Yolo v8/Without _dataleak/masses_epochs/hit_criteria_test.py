"""Sensitivity analysis of the hit criterion on TEST (masses only). NOT ADOPTED: pending discussion.

The protocol counts a detection as a hit if IoU >= 0.3 with a mass not yet found. A box well inside a
mass but much smaller (or larger) can fall below 0.3 and count as a false alarm. This script recomputes
TPR@1FPPI from the saved TEST predictions (no model is run) with three more permissive criteria:
IoU >= 0.1, the box centre inside the mass, and intersection over the predicted box >= 0.5. Greedy
matching by confidence and one hit per mass, as in the protocol. It also counts, at the IoU 0.3
operating point, the false alarms whose centre lies inside a mass ("FP dins massa").
Output: Test/outputs/step2_comparison/hit_criteria.csv (and a text table, hit_criteria.md).
"""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
N_IMG, OUT = 3862, HERE / "Test" / "outputs"
def load(k, r):
    d = OUT / (f"{k}_{r}" + ("/loss" if k in ("swin", "vit") else ""))
    return pd.read_csv(f"{d}/predictions.csv"), pd.read_csv(f"{d}/ground_truth.csv")
def iou(b, G):
    iw = np.clip(np.minimum(b[2], G[:, 2]) - np.maximum(b[0], G[:, 0]), 0, None)
    ih = np.clip(np.minimum(b[3], G[:, 3]) - np.maximum(b[1], G[:, 1]), 0, None)
    I = iw * ih; a = (b[2]-b[0])*(b[3]-b[1]); A = (G[:, 2]-G[:, 0])*(G[:, 3]-G[:, 1])
    return I / (a + A - I), I / a          # IoU, intersection over the prediction
def evaluate(pred, gt, crit):
    G = {i: g[["x1","y1","x2","y2"]].to_numpy() for i, g in gt.groupby("image_id")}
    found = {i: np.zeros(len(g), bool) for i, g in G.items()}
    pred = pred.sort_values("confidence", ascending=False, kind="stable")
    tp = []; kinds = []
    for i, x1, y1, x2, y2 in pred[["image_id","x1","y1","x2","y2"]].itertuples(index=False):
        g = G.get(i); hit = False; kind = "fora"
        if g is not None:
            b = np.array([x1, y1, x2, y2]); v, iop = iou(b, g)
            cx, cy = (x1+x2)/2, (y1+y2)/2
            inside = (g[:,0] <= cx) & (cx <= g[:,2]) & (g[:,1] <= cy) & (cy <= g[:,3])
            if crit == "iou0.3": ok = v >= 0.3
            elif crit == "iou0.1": ok = v >= 0.1
            elif crit == "centre": ok = inside
            elif crit == "iop0.5": ok = iop >= 0.5
            if inside.any() and not (v >= 0.3).any(): kind = "dins<0.3"
            cand = np.where(ok & ~found[i], v, -1)
            k = int(np.argmax(cand))
            if cand[k] >= 0 and ok[k]:
                found[i][k] = True; hit = True
        tp.append(hit); kinds.append(kind)
    tp = np.array(tp); cfp = np.cumsum(~tp); ctp = np.cumsum(tp)
    kept = np.searchsorted(cfp, 1.0 * N_IMG, side="right")
    fps_inside = sum(1 for t, k in zip(tp[:kept], kinds[:kept]) if not t and k == "dins<0.3")
    return ctp[kept-1] / len(gt), fps_inside, kept - ctp[kept-1]
rows = []
for k in ["swin", "swin_fpn_yolo", "swin_frcnn", "vit", "vit_frcnn", "yolo12l", "resnet_frcnn"]:
    for r in ["positives", "4k", "full"]:
        try: pred, gt = load(k, r)
        except FileNotFoundError: continue
        res = {c: evaluate(pred, gt, c) for c in ["iou0.3", "iou0.1", "centre", "iop0.5"]}
        rows.append([k, r] + [round(res[c][0], 3) for c in res] + [res["iou0.3"][1], res["iou0.3"][2]])
df = pd.DataFrame(rows, columns=["model", "regime", "IoU>=0.3", "IoU>=0.1", "centre dins", "IoP>=0.5", "FP dins massa", "FP totals"])
print(df.to_string(index=False))
df.to_csv(OUT / "step2_comparison" / "hit_criteria.csv", index=False)
(OUT / "step2_comparison" / "hit_criteria.md").write_text(df.to_string(index=False) + "\n")
