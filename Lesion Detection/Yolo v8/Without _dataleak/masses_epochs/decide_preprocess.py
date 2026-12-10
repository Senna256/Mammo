#!/usr/bin/env python3
"""Step 2: choose the preprocessing for the other detectors with the rule fixed on 10/12/2026, before the
resolution results were known (Swin-T positives, VAL only, epoch with the lowest VAL loss of each run):

    A candidate (fullres, fullres_bgfix) is adopted if its TPR@1FPPI (IoU 0.3) is at least 0.03 above the
    current pipeline AND its AP@0.3 is not lower. If both qualify, the one with the higher TPR@1FPPI wins
    (tie: fullres_bgfix). Otherwise the current pipeline is kept. A run that failed is not a candidate.

Prints the decision and writes it to outputs/phase2_preprocess.txt (first line = the choice).
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = {
    "current": HERE / "swin/Train/positives/outputs/val_epochs.csv",
    "fullres": HERE.parent / "Concept tests/Preprocessing/resolution_runs/fullres/outputs/val_epochs.csv",
    "fullres_bgfix": HERE.parent / "Concept tests/Preprocessing/resolution_runs/fullres_bgfix/outputs/val_epochs.csv",
}
MIN_GAIN = 0.03
TPR, AP = "TPR@1FPPI_IoU0.3", "AP@0.3"


def at_lowest_loss(csv):
    df = pd.read_csv(csv)
    if len(df) < 100:
        raise ValueError(f"{csv}: only {len(df)} epochs evaluated")
    row = df.loc[df.val_loss.idxmin()]
    return int(row.epoch), float(row[TPR]), float(row[AP])


def main():
    lines, res = [], {}
    for name, csv in RUNS.items():
        try:
            res[name] = at_lowest_loss(csv)
            e, t, a = res[name]
            lines.append(f"{name:14s} epoch {e:3d}  TPR@1FPPI {t:.3f}  AP@0.3 {a:.3f}")
        except Exception as exc:  # missing or incomplete run
            lines.append(f"{name:14s} not available ({exc})")
    if "current" not in res:
        raise SystemExit("reference run missing: " + RUNS["current"].as_posix())
    _, ref_tpr, ref_ap = res["current"]
    ok = [(t, n == "fullres_bgfix", n) for n, (_, t, a) in res.items()
          if n != "current" and t - ref_tpr >= MIN_GAIN - 1e-9 and a >= ref_ap]
    choice = max(ok)[2] if ok else "current"
    lines.append(f"rule: candidate adopted if TPR@1FPPI >= current + {MIN_GAIN} and AP@0.3 >= current")
    lines.append(f"qualifying: {[n for _, _, n in ok] or 'none'}")
    text = choice + "\n" + "\n".join(lines) + "\n"
    out = HERE / "outputs" / "phase2_preprocess.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
