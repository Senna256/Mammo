"""
Nearest neighbours in the EmbeddingGemma space: for a query mammogram, the K images whose
embeddings are most similar (cosine), drawn side by side.

Uses the image embeddings already computed by embed_vindr.py (output/full). The search pool is
VinDr TEST by default (images the model never saw in pretraining); images of the query's own
study are left out. Masses (the only target of this work) are drawn as red boxes.

Usage (in emb_env):
  python similar_examples.py                       # 2 queries with a mass + 1 without, seed 42
  python similar_examples.py --query <image_id>    # a given TEST image
  python similar_examples.py --pool training       # search among TRAINING images instead
"""
import argparse
import ast
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from mammo_prep import detect_breast_roi, resize_keep_aspect, window_dicom

VINDR = Path("/home/enric/Datasets/Original/vindr")
EMB = Path("/home/enric/Mammo/Embeddings/output/full")
OUT = Path("/home/enric/Mammo/Embeddings/figures")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--query", nargs="*", help="TEST image_id(s) to use as queries")
    p.add_argument("--pool", choices=["test", "training"], default="test")
    p.add_argument("--k", type=int, default=5, help="neighbours per query")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--img-size", type=int, default=1024, help="same as in embed_vindr.py")
    return p.parse_args()


def load(split):
    emb = np.load(EMB / f"{split}_image.npy").astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    with open(EMB / f"{split}_image.csv") as f:
        meta = list(csv.DictReader(f))
    return emb, meta


def mass_boxes():
    boxes = defaultdict(list)
    with open(VINDR / "finding_annotations.csv") as f:
        for r in csv.DictReader(f):
            if "Mass" in ast.literal_eval(r["finding_categories"]):
                boxes[r["image_id"]].append([float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")])
    return boxes


def image_as_model_saw_it(r, boxes, img_size):
    """Same preprocessing as embed_vindr.py; boxes moved from the DICOM onto the crop."""
    img = window_dicom(VINDR / "images" / r["study_id"] / f"{r['image_id']}.dicom")
    img, scale = resize_keep_aspect(img, img_size)
    x1, y1, x2, y2 = detect_breast_roi(img)
    bxs = [[b[0] * scale - x1, b[1] * scale - y1, b[2] * scale - x1, b[3] * scale - y1]
           for b in boxes.get(r["image_id"], [])]
    return img[y1:y2, x1:x2], bxs


def describe(r):
    mass = "MASSA" if r["mass"] == "1" else "sense massa"
    return (f"{mass}\n{r['laterality']}-{r['view_position']}  "
            f"{r['breast_density'].replace('DENSITY ', 'dens. ')}  {r['breast_birads']}")


def main():
    args = parse_args()
    q_emb, q_meta = load("test")
    p_emb, p_meta = (q_emb, q_meta) if args.pool == "test" else load(args.pool)
    boxes = mass_boxes()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.query:
        idx = {r["image_id"]: i for i, r in enumerate(q_meta)}
        queries = [idx[q] for q in args.query]
    else:
        rng = np.random.default_rng(args.seed)
        pos = [i for i, r in enumerate(q_meta) if r["mass"] == "1"]
        neg = [i for i, r in enumerate(q_meta) if r["mass"] == "0"]
        queries = list(rng.choice(pos, 2, replace=False)) + list(rng.choice(neg, 1, replace=False))

    for qi in queries:
        q = q_meta[qi]
        sims = p_emb @ q_emb[qi]
        order = [j for j in np.argsort(-sims) if p_meta[j]["study_id"] != q["study_id"]][:args.k]

        fig, axes = plt.subplots(1, args.k + 1, figsize=(3.2 * (args.k + 1), 5.2))
        panels = [(q, None, "CONSULTA")] + [(p_meta[j], sims[j], f"#{n + 1}") for n, j in enumerate(order)]
        for ax, (r, sim, tag) in zip(axes, panels):
            img, bxs = image_as_model_saw_it(r, boxes, args.img_size)
            ax.imshow(img, cmap="gray")
            for b in bxs:
                ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                       fill=False, edgecolor="red", linewidth=1.5))
            head = tag if sim is None else f"{tag}   similitud {sim:.3f}"
            ax.set_title(f"{head}\n{describe(r)}", fontsize=9,
                         color="black" if sim is None else ("firebrick" if r["mass"] == "1" else "dimgray"),
                         fontweight="bold" if sim is None else "normal")
            ax.axis("off")
        for s in axes[0].spines.values():
            s.set_visible(True)
        n_mass = sum(p_meta[j]["mass"] == "1" for j in order)
        fig.suptitle(f"Imatges més semblants a l'espai d'EmbeddingGemma (pool: {args.pool}, sense el mateix estudi)"
                     f" — {n_mass}/{args.k} veïnes amb massa. Caixes vermelles: masses anotades.", fontsize=10)
        fig.tight_layout()
        out = OUT / f"similar_{q['image_id']}_{args.pool}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f"{out}   consulta: {'massa' if q['mass'] == '1' else 'sense massa'}, "
              f"veïnes amb massa: {n_mass}/{args.k}, similitud {sims[order[0]]:.3f}-{sims[order[-1]]:.3f}")


if __name__ == "__main__":
    main()
