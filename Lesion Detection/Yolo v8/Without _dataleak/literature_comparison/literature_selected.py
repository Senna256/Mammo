#!/usr/bin/env python3
"""Literature protocols (compare_literature.py) for the masses_epochs checkpoints chosen on VAL.

Sets (from run_selected_inference.sh):
    masses        first masses run, best.pt (lowest VAL loss); already in outputs/masses/
    masses_epochs_loss   second run, best.pt (lowest VAL loss)
    masses_epochs_tpr3   second run, epoch with the best 3-epoch mean of VAL TPR@1FPPI
Same metrics and bootstrap as compare_literature.py. Outputs:
    outputs/literature_selected.csv, outputs/literature_selected.md
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_literature as cl  # noqa: E402

# The two extra ablation runs are not in compare_literature.MODELS: add their labels.
cl.LABELS.update({"swin_positives_600ep": "Swin-T · positives · 600 ep", "vit_base_positives": "ViT-B · positives"})
RUNS = ["swin_full", "swin_4k", "swin_positives", "swin_positives_600ep",
        "vit_full", "vit_4k", "vit_positives", "vit_base_positives"]
SETS = {"masses": "first run, lowest VAL loss", "masses_epochs_loss": "second run, lowest VAL loss",
        "masses_epochs_tpr3": "second run, best VAL TPR (3-epoch mean)"}
# Metric names as written by compare_literature.evaluate(); TR is formatted with the FPPI value.
AP = "A: mAP50, mass/lesion-positive images (COCO)"
TR = "B: recall@{f:g} FPPI, NMS 0.1, IoU>0.2, FPPI over whole TEST"

# Evaluate every (set, run) that has predictions, and record the epoch of the checkpoint used.
rows = []
for set_name in SETS:
    for run in RUNS:
        if (cl.OUT / set_name / run / "meta.json").exists():
            print(f"{set_name}/{run}", flush=True)
            for r in cl.evaluate(set_name, run):
                r["epoch"] = json.loads((cl.OUT / set_name / run / "meta.json").read_text())["checkpoint_epoch"]
                rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(cl.OUT / "literature_selected.csv", index=False)

# Markdown: one column per selection criterion, so the same model can be read across criteria.
get = lambda s, m, k: df[(df.set == s) & (df.experiment == m) & (df.metric == k)].iloc[0]
lines = ["# Masses: literature protocols by checkpoint-selection criterion", "",
         "## COCO mAP50 on the 219 mass-positive TEST images", "",
         "| Model | " + " | ".join(SETS.values()) + " |", "|---|" + "---|" * len(SETS)]
for run in RUNS:
    cells = []
    for s in SETS:
        sub = df[(df.set == s) & (df.experiment == run)]
        # "—" when that run was not inferred for this criterion.
        cells.append("—" if sub.empty else (lambda r: f"{r.estimate:.3f} ({r.ci_low:.3f}-{r.ci_high:.3f}), ep {r.epoch}")(get(s, run, AP)))
    lines.append(f"| {cl.LABELS[run]} | " + " | ".join(cells) + " |")
lines += [f"| *{n}* | *{v:.3f}* | | |" for n, v in cl.PUBLISHED_MAP50]
lines += ["", "## TransReg protocol: recall at 0.5 / 1 / 2 FPPI (NMS 0.1, IoU > 0.2, FPPI over whole TEST)", "",
          "| Model | " + " | ".join(SETS.values()) + " |", "|---|" + "---|" * len(SETS)]
for run in RUNS:
    cells = []
    for s in SETS:
        sub = df[(df.set == s) & (df.experiment == run)]
        cells.append("—" if sub.empty else " / ".join(f"{get(s, run, TR.format(f=f)).estimate:.3f}" for f in (0.5, 1, 2)))
    lines.append(f"| {cl.LABELS[run]} | " + " | ".join(cells) + " |")
lines += [f"| *{n}* | *{' / '.join(f'{x:.3f}' for x in v)}* | | |" for n, v in cl.PUBLISHED_TRANSREG]
(cl.OUT / "literature_selected.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
