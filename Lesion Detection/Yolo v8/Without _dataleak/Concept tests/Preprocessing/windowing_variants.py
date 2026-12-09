"""preprocess_dicom of the training scripts with another windowing method (phase B of the review).

Only the `method` argument of preprocess_window changes; inversion, VOI function, background
exclusion and uint8 output stay as in the training scripts. Methods: mammo_prep WINDOW_METHODS.

"dicom" (window stored in the header) needs one extra step: the header window refers to the stored
pixel values, so for MONOCHROME1 images, which the pipeline inverts first, the centre is mirrored
(c -> max - c). Without it every Planmed image would get a window on the wrong side.
"""
import numpy as np

from mammo_prep.io import load_dicom
from mammo_prep.windowing import WINDOW_METHODS, apply_windowing, get_dicom_voi_lut_params, preprocess_window

METHODS = [m for m in WINDOW_METHODS]


def make_preprocess(method):
    """Return a preprocess_dicom(dicom_path) -> uint8 image using `method`."""
    if method not in WINDOW_METHODS:
        raise ValueError(f"unknown method {method}")

    def preprocess_dicom(dicom_path):
        image, ds = load_dicom(dicom_path)
        inverted = getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1"
        raw_max = float(image.max())
        if inverted:
            image = image.max() - image
        if method != "dicom":
            return preprocess_window(image, dicom_dataset=ds, method=method, voi_func="LINEAR",
                                     exclude_background=True, output_dtype=np.uint8)
        params = get_dicom_voi_lut_params(ds)
        center = params["window_center"]
        if inverted and params["source"] == "dicom":
            center = raw_max - center  # header window is on the stored (non-inverted) values
        out = apply_windowing(image, window_width=params["window_width"], window_center=center,
                              voi_func="LINEAR", y_min=0, y_max=255)
        return np.rint(np.clip(out, 0, 255)).astype(np.uint8)

    return preprocess_dicom
