"""Candidate fix for the windowing of images whose background is not 0 (IMS in VinDr-Mammo).

Problem: preprocess_window(..., exclude_background=True) only ignores pixels <= 0. In IMS images
the background is a constant grey level (2, 954, 4466... depending on the image) that covers
60-70 % of the pixels, so the 25th percentile of "breast_tissue" falls on the background and the
window squeezes the whole breast into the bright end.

Fix, the same rule for every vendor (no vendor names in the code): find the background as the
dominant histogram peak in the dark half of the range. If it is at 0, nothing changes (Siemens,
Planmed: identical to the current pipeline). Otherwise subtract the Otsu threshold of the image,
so the background becomes <= 0 and preprocess_window excludes it as it already does for 0.
"""
import numpy as np

from mammo_prep.io import load_dicom
from mammo_prep.windowing import preprocess_window


def background_level(image, drop=0.01):
    """Last grey level of the background peak (0 when the background is 0)."""
    values = np.rint(image).astype(np.int64)
    lo = int(values.min())
    hist = np.bincount((values - lo).ravel())
    half = max(1, (int(values.max()) - lo) // 2)
    peak = int(np.argmax(hist[:half]))  # dark half, where the background is
    end = peak
    while end + 1 < len(hist) and hist[end + 1] >= drop * hist[peak]:
        end += 1
    return float(end + lo)


def otsu_threshold(image, bins=1024):
    """Otsu threshold of the whole image (numpy; cv2 Otsu only takes 8-bit images)."""
    hist, edges = np.histogram(image, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(edges[int(np.argmax(between[:-1])) + 1])


def background_cut(image):
    """Grey level to subtract: 0 when the background is already 0, else the Otsu threshold.

    VERSION 2. The first version (subtract background_level) left most IMS images compressed:
    their background peak has a long right tail, and the 1 % rule stops inside it. Between that
    tail and the tissue there is a wide, nearly empty valley, which is where Otsu cuts.
    """
    if background_level(image) <= 0:
        return 0.0
    return otsu_threshold(image)


def preprocess_dicom_bgfix(dicom_path):
    """preprocess_dicom of the training scripts with the background subtracted before windowing."""
    image, ds = load_dicom(dicom_path)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        image = image.max() - image
    image = image - background_cut(image)
    return preprocess_window(image, dicom_dataset=ds, method="breast_tissue", voi_func="LINEAR",
                             exclude_background=True, output_dtype=np.uint8)
