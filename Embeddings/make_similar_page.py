"""
Builds figures/similars.html: real VinDr TEST mammograms and their nearest neighbours in the
EmbeddingGemma space, each with its 768-d embedding (L2-normalised) drawn as a colour grid,
plus what those neighbours share over the whole TEST split.

Images are embedded in the page (JPEG data URIs), so the HTML is VinDr data: keep it within
people with PhysioNet access to VinDr-Mammo.

Usage (in emb_env):  python make_similar_page.py
"""
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from similar_examples import EMB, image_as_model_saw_it, mass_boxes

HERE = Path(__file__).parent
OUT = HERE / "figures" / "similars.html"
K, SEED, N_MASS, N_NEG, THUMB_H = 5, 42, 6, 3, 300


def thumb(img):
    im = Image.fromarray(img)
    im = im.resize((max(1, round(im.width * THUMB_H / im.height)), THUMB_H), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def card(r, sim, boxes, vec):
    img, bxs = image_as_model_saw_it(r, boxes, 1024)
    h, w = img.shape
    return {"src": thumb(img), "ratio": w / h, "sim": None if sim is None else round(float(sim), 3),
            "mass": r["mass"] == "1", "view": f"{r['laterality']}-{r['view_position']}",
            "density": r["breast_density"].replace("DENSITY ", ""),
            "birads": r["breast_birads"].replace("BI-RADS ", ""),
            "emb": [round(float(v), 4) for v in vec],
            "boxes": [[b[0] / w * 100, b[1] / h * 100, (b[2] - b[0]) / w * 100, (b[3] - b[1]) / h * 100]
                      for b in bxs]}


def main():
    emb = np.load(EMB / "test_image.npy").astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    with open(EMB / "test_image.csv") as f:
        meta = list(csv.DictReader(f))
    boxes = mass_boxes()

    st = np.array([r["study_id"] for r in meta])
    y = np.array([r["mass"] == "1" for r in meta])
    S = emb @ emb.T
    allpairs = S[np.triu_indices(len(emb), 1)]
    S[st[:, None] == st[None, :]] = -9          # never the query's own study
    nn = np.argsort(-S, axis=1)[:, :K]

    def share(col):
        a = np.array([col(r) for r in meta])
        _, counts = np.unique(a, return_counts=True)
        return float((a[nn] == a[:, None]).mean()), float(((counts / len(a)) ** 2).sum())

    stats = {
        "n": len(meta), "n_mass": int(y.sum()), "k": K,
        "share": {
            "view_lat": share(lambda r: r["laterality"] + r["view_position"]),
            "lat": share(lambda r: r["laterality"]),
            "view": share(lambda r: r["view_position"]),
            "density": share(lambda r: r["breast_density"]),
        },
        "mass_if_mass": float(y[nn[y]].mean()),
        "mass_if_neg": float(y[nn[~y]].mean()),
        "base_mass": float(y.mean()),
        "sim_p1": float(np.percentile(allpairs, 1)), "sim_med": float(np.median(allpairs)),
        "sim_p99": float(np.percentile(allpairs, 99)),
    }

    rng = np.random.default_rng(SEED)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    picks = list(rng.choice(pos, N_MASS, replace=False)) + list(rng.choice(neg, N_NEG, replace=False))
    queries = []
    for qi in picks:
        print(f"  query {meta[qi]['image_id']}")
        queries.append({"query": card(meta[qi], None, boxes, emb[qi]),
                        "neigh": [card(meta[j], S[qi, j], boxes, emb[j]) for j in nn[qi]]})

    page = (HERE / "similars_template.html").read_text()
    data = json.dumps({"stats": stats, "queries": queries}).replace("</", "<\\/")
    OUT.write_text(page.replace("__DATA__", data))
    print(f"{OUT}  ({OUT.stat().st_size / 1e6:.1f} MB)")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
