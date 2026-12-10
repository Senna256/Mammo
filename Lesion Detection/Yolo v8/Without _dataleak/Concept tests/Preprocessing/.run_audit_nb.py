import matplotlib; matplotlib.use('Agg')

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

HERE = Path("/home/enric/Mammo/Lesion Detection/Yolo v8/Without _dataleak/Concept tests/Preprocessing")
OUT = HERE / "outputs"
images = pd.read_csv(OUT / "images.csv", dtype={"study_id": str, "image_id": str})
boxes = pd.read_csv(OUT / "boxes.csv", dtype={"study_id": str, "image_id": str})
images = images.merge(images.groupby("split").size().rename("n_split"), on="split")
print(f"{len(images):,} images ({images.positive.sum():,} positive), {len(boxes):,} mass boxes")

summary = {
    "MONOCHROME1 (inverted)": (images.photometric == "MONOCHROME1").sum(),
    "ROI fallback = whole image": images.roi_fallback.sum(),
    "grey background (threshold > 5)": (images.bg_threshold > 5).sum(),
    "positive images that lose a box": (images.n_boxes_final < images.n_boxes_csv).sum(),
    "boxes kept < 100 %": (boxes.kept_frac < 0.999).sum(),
    "boxes kept < 90 %": (boxes.kept_frac < 0.90).sum(),
    "boxes kept < 50 %": (boxes.kept_frac < 0.50).sum(),
    "boxes lost (0 %)": (boxes.kept_frac <= 0).sum(),
}
print(pd.Series(summary).to_string())
print()
print(images.groupby("manufacturer").agg(images=("image_id", "size"), monochrome1=("photometric", lambda s: (s == "MONOCHROME1").sum()),
                                         roi_fallback=("roi_fallback", "sum"), grey_bg=("bg_threshold", lambda s: (s > 5).sum())).to_string())

print(images[["roi_area_frac", "padding_frac", "total_scale"]].describe(percentiles=[.05, .25, .5, .75, .95]).round(3).to_string())
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].hist(images.padding_frac * 100, bins=50); axes[0].set_xlabel("% of the 1024 x 1024 canvas that is padding")
axes[1].hist(images.total_scale, bins=50); axes[1].set_xlabel("final px per original px")
for ax in axes: ax.set_ylabel("images"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "canvas_use.png", dpi=130); plt.show()

b = boxes.dropna(subset=["final_w"]).copy()
b["side"] = np.sqrt(b.final_w * b.final_h)
b["side_orig"] = np.sqrt(b.orig_w * b.orig_h)
print(b[["side_orig", "side"]].describe(percentiles=[.05, .1, .25, .5, .75, .95]).round(1).to_string())
for t in (16, 24, 32, 48):
    print(f"masses smaller than {t:2d} px (side): {(b.side < t).mean() * 100:5.1f} %  -> at 1536: {(b.side * 1.5 < t).mean() * 100:5.1f} %")
plt.figure(figsize=(6, 3.5))
plt.hist(b.side, bins=60); plt.xlabel("mass side after preprocessing (px, sqrt(w*h))"); plt.ylabel("boxes")
for t in (16, 32): plt.axvline(t, color="k", ls="--", lw=1)
plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(OUT / "mass_size.png", dpi=130); plt.show()

b = boxes.dropna(subset=["final_w"]).merge(images[["image_id", "density", "manufacturer"]], on="image_id")
print("Mass boxes with any pixel at 255:", f"{(b.sat_high > 0).mean() * 100:.1f} %",
      "| with > 10 % at 255:", f"{(b.sat_high > 0.10).mean() * 100:.1f} %",
      "| with > 10 % at 0:", f"{(b.sat_low > 0.10).mean() * 100:.1f} %")
print()
print("By breast density (masses):")
print(b.groupby("density").agg(boxes=("box", "size"), sat255_gt10pct=("sat_high", lambda s: (s > .1).mean()),
                               mean_in=("mean_in", "mean"), contrast=("contrast", "median")).round(3).to_string())
print()
print("Whole breast, share of pixels at 255 (all images), by density:")
print(images.groupby("density").breast_sat_high.describe(percentiles=[.5, .9, .99]).round(4).to_string())

print(pd.crosstab(images.laterality, images.split, margins=True).to_string())

GRID = "random"   # "random", "cut" or "saturated"
N, SEED = 12, 0

b = boxes.dropna(subset=["final_w"])
if GRID == "random":
    ids = b.drop_duplicates("image_id").sample(N, random_state=SEED)
elif GRID == "cut":
    ids = boxes.sort_values("kept_frac").drop_duplicates("image_id").head(N)
else:
    ids = b.sort_values("sat_high", ascending=False).drop_duplicates("image_id").head(N)

fig, axes = plt.subplots(2, N // 2, figsize=(3 * N // 2, 6.5))
for ax, (_, r) in zip(axes.ravel(), ids.iterrows()):
    img = cv2.imread(str(OUT / "previews" / f"{r.study_id}_{r.image_id}.png"), cv2.IMREAD_GRAYSCALE)
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    for _, bb in b[b.image_id == r.image_id].iterrows():
        ax.add_patch(Rectangle((bb.final_x1, bb.final_y1), bb.final_w, bb.final_h, fill=False, ec="lime", lw=1.5))
    ax.set_title(f"kept {r.kept_frac:.2f}", fontsize=8); ax.axis("off")
plt.tight_layout(); plt.savefig(OUT / f"grid_{GRID}.png", dpi=110, bbox_inches="tight"); plt.show()

GRID = "cut"   # "random", "cut" or "saturated"
N, SEED = 12, 0

b = boxes.dropna(subset=["final_w"])
if GRID == "random":
    ids = b.drop_duplicates("image_id").sample(N, random_state=SEED)
elif GRID == "cut":
    ids = boxes.sort_values("kept_frac").drop_duplicates("image_id").head(N)
else:
    ids = b.sort_values("sat_high", ascending=False).drop_duplicates("image_id").head(N)

fig, axes = plt.subplots(2, N // 2, figsize=(3 * N // 2, 6.5))
for ax, (_, r) in zip(axes.ravel(), ids.iterrows()):
    img = cv2.imread(str(OUT / "previews" / f"{r.study_id}_{r.image_id}.png"), cv2.IMREAD_GRAYSCALE)
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    for _, bb in b[b.image_id == r.image_id].iterrows():
        ax.add_patch(Rectangle((bb.final_x1, bb.final_y1), bb.final_w, bb.final_h, fill=False, ec="lime", lw=1.5))
    ax.set_title(f"kept {r.kept_frac:.2f}", fontsize=8); ax.axis("off")
plt.tight_layout(); plt.savefig(OUT / f"grid_{GRID}.png", dpi=110, bbox_inches="tight"); plt.show()

GRID = "saturated"   # "random", "cut" or "saturated"
N, SEED = 12, 0

b = boxes.dropna(subset=["final_w"])
if GRID == "random":
    ids = b.drop_duplicates("image_id").sample(N, random_state=SEED)
elif GRID == "cut":
    ids = boxes.sort_values("kept_frac").drop_duplicates("image_id").head(N)
else:
    ids = b.sort_values("sat_high", ascending=False).drop_duplicates("image_id").head(N)

fig, axes = plt.subplots(2, N // 2, figsize=(3 * N // 2, 6.5))
for ax, (_, r) in zip(axes.ravel(), ids.iterrows()):
    img = cv2.imread(str(OUT / "previews" / f"{r.study_id}_{r.image_id}.png"), cv2.IMREAD_GRAYSCALE)
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    for _, bb in b[b.image_id == r.image_id].iterrows():
        ax.add_patch(Rectangle((bb.final_x1, bb.final_y1), bb.final_w, bb.final_h, fill=False, ec="lime", lw=1.5))
    ax.set_title(f"kept {r.kept_frac:.2f}", fontsize=8); ax.axis("off")
plt.tight_layout(); plt.savefig(OUT / f"grid_{GRID}.png", dpi=110, bbox_inches="tight"); plt.show()