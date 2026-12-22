"""
VinDr-Mammo embeddings with EmbeddingGemma for Biomedicine (google/embeddinggemma-biomed).

The only target is masses: every label in this script is "the image / study has a mass"
(finding_categories contains 'Mass'), not "has any lesion".

Steps:
  1. Reads the VinDr DICOMs of one split and preprocesses them as in the detection
     experiments (mammo_prep): windowing -> long side 1024 -> breast crop. No padding:
     the model keeps the aspect ratio.
  2. Image embeddings: one 768-d vector per image.
  3. Study embeddings: one 768-d vector per study, from its 4 views in one sequence
     (L-CC, L-MLO, R-CC, R-MLO, as the model card prescribes).
  4. Saves the vectors (.npy) and their metadata (.csv) to --out. Embeddings already
     computed are loaded instead of recomputed.
  5. Evaluation on TEST (mass vs. no mass):
       - zero-shot: similarity to a "mass" text minus similarity to a "no mass" text -> AUROC
       - linear probe: logistic regression trained on TRAINING embeddings -> AUROC on TEST
         (only if the TRAINING embeddings exist). Its regularisation C is chosen by 5-fold
         cross-validation on TRAINING only (folds grouped by study, stratified by mass);
         TEST is used once, with the chosen C.
     Every TEST AUROC comes with a 95 % bootstrap interval.

Caveat: the model was pretrained on the VinDr-Mammo TRAINING split. TRAINING images are
therefore not new to it; evaluate only on TEST, and expect optimistic numbers anyway.

Usage (in emb_env):
  python embed_vindr.py --split test
  python embed_vindr.py --split training     # then rerun --split test to get the linear probe
  python embed_vindr.py --split test --limit 20   # quick check
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from mammo_prep import detect_breast_roi, resize_keep_aspect, window_dicom

VINDR = Path("/home/enric/Datasets/Original/vindr")
MODEL = "/home/enric/Models/embeddinggemma-biomed"
VIEW_ORDER = ["LCC", "LMLO", "RCC", "RMLO"]
PROBE_CS = np.logspace(-5, 1, 13)   # C grid searched by cross-validation on TRAINING
CV_FOLDS = 5
SEED = 42

# Zero-shot texts. Queries use the SearchQuery prefix (text <-> image search in the model card).
POS_TEXTS = ["mammogram showing a breast mass",
             "breast mass",
             "mammography with a suspicious mass"]
NEG_TEXTS = ["normal mammogram without any mass",
             "no breast mass",
             "mammography with no suspicious findings"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["test", "training"], default="test")
    p.add_argument("--out", type=Path, default=Path("/home/enric/Mammo/Embeddings/output"))
    p.add_argument("--device", default="cuda", help="e.g. cuda:0, cuda:1 or cpu")
    p.add_argument("--batch-size", type=int, default=16, help="images per batch (studies: batch / 4)")
    p.add_argument("--workers", type=int, default=8, help="processes reading the DICOMs")
    p.add_argument("--img-size", type=int, default=1024, help="long side after windowing, before the crop")
    p.add_argument("--limit", type=int, default=None, help="only the first N studies (for a quick check)")
    p.add_argument("--no-study", action="store_true", help="skip the 4-view study embeddings")
    return p.parse_args()


# ---------------------------------------------------------------- data

def read_split(split, limit):
    """Rows of breast-level_annotations.csv of the split, plus a mass label per image."""
    with open(VINDR / "breast-level_annotations.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]

    mass_images = set()
    with open(VINDR / "finding_annotations.csv") as f:
        for r in csv.DictReader(f):
            if "Mass" in r["finding_categories"]:
                mass_images.add(r["image_id"])

    studies = defaultdict(dict)
    for r in rows:
        r["view"] = r["laterality"] + r["view_position"]
        r["mass"] = int(r["image_id"] in mass_images)
        r["path"] = str(VINDR / "images" / r["study_id"] / f"{r['image_id']}.dicom")
        studies[r["study_id"]][r["view"]] = r

    study_ids = sorted(s for s, v in studies.items() if set(v) == set(VIEW_ORDER))
    skipped = len(studies) - len(study_ids)
    if skipped:
        print(f"  {skipped} studies without the 4 standard views are left out")
    if limit:
        study_ids = study_ids[:limit]
    images = [studies[s][v] for s in study_ids for v in VIEW_ORDER]
    return images, study_ids, studies


class DicomDataset(torch.utils.data.Dataset):
    def __init__(self, paths, img_size):
        self.paths, self.img_size = paths, img_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = window_dicom(self.paths[i])                    # uint8, tissue bright
        img, _ = resize_keep_aspect(img, self.img_size)
        x1, y1, x2, y2 = detect_breast_roi(img)
        return np.ascontiguousarray(img[y1:y2, x1:x2])


def load_images(paths, args):
    """Preprocessed PIL images, in order, read in parallel."""
    loader = torch.utils.data.DataLoader(DicomDataset(paths, args.img_size), batch_size=args.batch_size,
                                         num_workers=args.workers, collate_fn=lambda b: b)
    for batch in loader:
        for arr in batch:
            yield Image.fromarray(arr).convert("RGB")


# ---------------------------------------------------------------- embeddings

def embed_images(model, images, args):
    paths = [r["path"] for r in images]
    out, buf = [], []
    for k, im in enumerate(load_images(paths, args), 1):
        buf.append({"image": im})
        if len(buf) == args.batch_size or k == len(paths):
            out.append(model.encode(buf, batch_size=len(buf)))
            buf = []
            print(f"\r  images {k}/{len(paths)}", end="", flush=True)
    print()
    return np.concatenate(out).astype(np.float32)


def embed_studies(model, images, args):
    """images is ordered study by study in VIEW_ORDER, so every 4 images are one study."""
    paths = [r["path"] for r in images]
    per_batch = max(1, args.batch_size // 4)
    out, views, buf = [], [], []
    for k, im in enumerate(load_images(paths, args), 1):
        views.append(im)
        if len(views) == 4:
            buf.append({"text": "<|image|>" * 4, "image": views})
            views = []
        if buf and (len(buf) == per_batch or k == len(paths)):
            out.append(model.encode(buf, batch_size=len(buf)))
            buf = []
            print(f"\r  studies {k // 4}/{len(paths) // 4}", end="", flush=True)
    print()
    return np.concatenate(out).astype(np.float32)


def save(out, name, emb, meta_rows, fields):
    np.save(out / f"{name}.npy", emb)
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(meta_rows)


def load(out, name):
    if not (out / f"{name}.npy").exists():
        return None, None
    with open(out / f"{name}.csv") as f:
        meta = list(csv.DictReader(f))
    return np.load(out / f"{name}.npy"), meta


# ---------------------------------------------------------------- evaluation

def auroc_ci(labels, score, n_boot=2000):
    """AUROC and its 95 % bootstrap interval (resampling the evaluated units)."""
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(labels), len(labels))
        if 0 < labels[i].sum() < len(i):
            boots.append(roc_auc_score(labels[i], score[i]))
    return {"auroc": float(roc_auc_score(labels, score)),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def zero_shot(model, emb, labels):
    pos = model.encode(POS_TEXTS, prompt_name="SearchQuery").mean(0)
    neg = model.encode(NEG_TEXTS, prompt_name="SearchQuery").mean(0)
    score = emb @ pos - emb @ neg
    return auroc_ci(labels, score)


def linear_probe(train_emb, train_y, train_groups, test_emb, test_y):
    """C chosen by grouped, stratified CV on TRAINING; then one fit on all TRAINING, one TEST evaluation."""
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipe, {"logisticregression__C": PROBE_CS}, scoring="roc_auc", cv=cv, n_jobs=-1)
    search.fit(train_emb, train_y, groups=train_groups)  # refit on all TRAINING with the best C
    res = auroc_ci(test_y, search.predict_proba(test_emb)[:, 1])
    res["C"] = float(search.best_params_["logisticregression__C"])
    res["cv_train_auroc"] = float(search.best_score_)
    res["cv_grid"] = {f"{c:g}": float(m) for c, m in zip(PROBE_CS, search.cv_results_["mean_test_score"])}
    return res


# ---------------------------------------------------------------- main

def main():
    args = parse_args()
    out = args.out / (f"limit{args.limit}" if args.limit else "full")
    out.mkdir(parents=True, exist_ok=True)

    print(f"Reading VinDr {args.split} split")
    images, study_ids, studies = read_split(args.split, args.limit)
    print(f"  {len(study_ids)} studies, {len(images)} images, "
          f"{sum(r['mass'] for r in images)} images with a mass")

    model = SentenceTransformer(MODEL, device=args.device,
                                model_kwargs={"dtype": torch.bfloat16},
                                config_kwargs={"audio_config": None})

    img_fields = ["study_id", "image_id", "laterality", "view_position",
                  "breast_birads", "breast_density", "mass", "split"]
    img_name = f"{args.split}_image"
    img_emb, img_meta = load(out, img_name)
    if img_emb is None:
        print("Image embeddings")
        img_emb = embed_images(model, images, args)
        save(out, img_name, img_emb, images, img_fields)
        img_meta = [{k: str(r[k]) for k in img_fields} for r in images]
    else:
        print(f"Image embeddings loaded from {out / img_name}.npy")

    study_rows = [{"study_id": s, "split": args.split,
                   "mass": int(any(studies[s][v]["mass"] for v in VIEW_ORDER))} for s in study_ids]
    st_name = f"{args.split}_study"
    st_emb, st_meta = load(out, st_name)
    if st_emb is None and not args.no_study:
        print("Study embeddings (4 views)")
        st_emb = embed_studies(model, images, args)
        save(out, st_name, st_emb, study_rows, ["study_id", "mass", "split"])
        st_meta = [{k: str(v) for k, v in r.items()} for r in study_rows]
    elif st_emb is not None:
        print(f"Study embeddings loaded from {out / st_name}.npy")

    if args.split != "test":
        print(f"Done. Embeddings in {out}. Run --split test to evaluate.")
        return

    print("Evaluation on TEST (mass vs. no mass)")
    results = {"split": "test", "n_studies": len(study_ids), "n_images": len(images)}
    y_img = np.array([int(r["mass"]) for r in img_meta])
    if 0 < y_img.sum() < len(y_img):
        results["zero_shot_image"] = zero_shot(model, img_emb, y_img)
    if st_emb is not None:
        y_st = np.array([int(r["mass"]) for r in st_meta])
        if 0 < y_st.sum() < len(y_st):
            results["zero_shot_study"] = zero_shot(model, st_emb, y_st)

    for level, test_emb, test_meta in [("image", img_emb, img_meta), ("study", st_emb, st_meta)]:
        tr_emb, tr_meta = load(out, f"training_{level}")
        if tr_emb is None or test_emb is None:
            continue
        y_tr = np.array([int(r["mass"]) for r in tr_meta])
        g_tr = np.array([r["study_id"] for r in tr_meta])
        y_te = np.array([int(r["mass"]) for r in test_meta])
        if 0 < y_te.sum() < len(y_te):
            print(f"  linear probe ({level}): choosing C by {CV_FOLDS}-fold CV on TRAINING")
            results[f"linear_probe_{level}"] = linear_probe(tr_emb, y_tr, g_tr, test_emb, y_te)

    if not any(k.startswith("linear_probe") for k in results):
        print("  (no TRAINING embeddings yet: run --split training for the linear probe)")
    for k, v in results.items():
        if isinstance(v, dict):
            extra = f"  (C={v['C']:g}, CV AUROC on TRAINING {v['cv_train_auroc']:.3f})" if "C" in v else ""
            print(f"  {k}: AUROC {v['auroc']:.3f} [{v['ci95'][0]:.3f}-{v['ci95'][1]:.3f}]{extra}")
        else:
            print(f"  {k}: {v}")
    with open(out / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results in {out / 'results.json'}")


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer  # slow import: after the --help
    main()
