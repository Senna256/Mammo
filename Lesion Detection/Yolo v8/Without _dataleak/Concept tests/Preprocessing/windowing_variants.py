"""preprocess_dicom of the training scripts with another windowing method (phase B of the review).

Only the `method` argument of preprocess_window changes; inversion, VOI function, background
exclusion and uint8 output stay as in the training scripts. Methods: mammo_prep WINDOW_METHODS.

"dicom" (window stored in the header) needs one extra step: the header window refers to the stored
pixel values, so for MONOCHROME1 images, which the pipeline inverts first, the centre is mirrored
(c -> max - c). Without it every Planmed image would get a window on the wrong side.
"""
import numpy as np

from background_fix import background_cut
from mammo_prep.io import load_dicom
from mammo_prep.windowing import VOI_FUNCTIONS, WINDOW_METHODS, apply_windowing, get_dicom_voi_lut_params, preprocess_window

METHODS = [m for m in WINDOW_METHODS]


def make_preprocess(method, voi_func="LINEAR", bgfix=False):
    """Return a preprocess_dicom(dicom_path) -> uint8 image using `method` and `voi_func` (mammo_prep VOI_FUNCTIONS).

    bgfix: subtract the grey background of IMS before computing the window (background_fix.py). Not applied to
    "dicom": the header window already accounts for it. Siemens and Planmed (background 0) do not change.
    """
    if method not in WINDOW_METHODS:
        raise ValueError(f"unknown method {method}")

    def preprocess_dicom(dicom_path):
        image, ds = load_dicom(dicom_path)
        inverted = getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1"
        raw_max = float(image.max())
        if inverted:
            image = image.max() - image
        if bgfix and method != "dicom":
            image = image - background_cut(image)
        if method != "dicom":
            return preprocess_window(image, dicom_dataset=ds, method=method, voi_func=voi_func,
                                     exclude_background=True, output_dtype=np.uint8)
        params = get_dicom_voi_lut_params(ds)
        center = params["window_center"]
        if inverted and params["source"] == "dicom":
            center = raw_max - center  # header window is on the stored (non-inverted) values
        out = apply_windowing(image, window_width=params["window_width"], window_center=center,
                              voi_func=voi_func, y_min=0, y_max=255)
        return np.rint(np.clip(out, 0, 255)).astype(np.uint8)

    return preprocess_dicom


def make_combo(name):
    """"<method>__<VOI function>[__bgfix]", e.g. "breast_tissue__SIGMOID__bgfix": WINDOW_METHODS x VOI_FUNCTIONS pairs."""
    parts = name.split("__")
    method, voi_func, bgfix = parts[0], parts[1], parts[2:] == ["bgfix"]
    if voi_func not in VOI_FUNCTIONS:
        raise ValueError(f"unknown VOI function {voi_func}")
    return make_preprocess(method, voi_func, bgfix=bgfix)


# ============================================================
# Other hyperparameters of the windowing (added 10 Dec)
# ============================================================
# The phase-B comparison only changed the method, always with voi_func="LINEAR" and
# exclude_background=True. These variants change the other parameters one at a time.
#   voi_func              shape of the curve that maps the window to 0-255: LINEAR (straight line,
#                         clips outside the window) or SIGMOID (S curve, compresses the tails, no hard clip).
#                         LINEAR_EXACT differs from LINEAR by half a grey level: not tested.
#   exclude_background    compute the window statistics on pixels > 0 only, or on every pixel.
#   breast_tissue params  percentiles (25, 95) and width factor 1.5, fixed in mammo_prep.
#   dicom_lut             the manufacturer's own VOI LUT, as a viewer would show it (pydicom apply_voi_lut):
#                         Siemens stores 5 non-linear LUTs (the first is "High Contrast"), IMS 5 linear
#                         windows (the first is "CURRENT"), Planmed one linear window.

from mammo_prep.windowing import calculate_windowing  # noqa: E402

VARIANTS = {
    # name: (method, voi_func, exclude_background, (low percentile, high percentile, width factor) or None)
    "bt_sigmoid": ("breast_tissue", "SIGMOID", True, None),
    "bt_all_pixels": ("breast_tissue", "LINEAR", False, None),
    "bt_factor1.0": ("custom", "LINEAR", True, (25, 95, 1.0)),
    "bt_factor2.0": ("custom", "LINEAR", True, (25, 95, 2.0)),
    "bt_p10_95": ("custom", "LINEAR", True, (10, 95, 1.5)),
    "bt_p25_99": ("custom", "LINEAR", True, (25, 99, 1.5)),
    "dicom_sigmoid": ("dicom", "SIGMOID", True, None),
    "dicom_lut": ("dicom_lut", None, None, None),
}


def window_image(image, ds, raw_max, inverted, method, voi_func, exclude_background, custom):
    """(center, width) of one variant on an already inverted image."""
    if method == "dicom":
        params = get_dicom_voi_lut_params(ds)
        center = params["window_center"]
        if inverted and params["source"] == "dicom":
            center = raw_max - center  # header window is on the stored (non-inverted) values
        return center, params["window_width"]
    if method == "custom":
        low_p, high_p, factor = custom
        pixels = image[image > 0] if exclude_background else image.ravel()
        low, high = np.percentile(pixels, [low_p, high_p])
        return (low + high) / 2, (high - low) * factor
    return calculate_windowing(image, method=method, exclude_background=exclude_background)


def make_variant(name):
    """Return a preprocess_dicom(dicom_path) -> uint8 image for one of VARIANTS."""
    method, voi_func, exclude_background, custom = VARIANTS[name]

    def preprocess_dicom(dicom_path):
        image, ds = load_dicom(dicom_path)
        inverted = getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1"
        if method == "dicom_lut":
            from pydicom.pixels import apply_voi_lut
            out = apply_voi_lut(image.astype(np.uint16), ds, index=0, prefer_lut=True).astype(np.float32)
            if "VOILUTSequence" in ds:
                top = 2 ** int(ds.VOILUTSequence[0].LUTDescriptor[2]) - 1
            else:
                top = 2 ** int(ds.BitsStored) - 1
            out = out / top * 255.0
            if inverted:
                out = 255.0 - out  # the LUT is applied to the stored values; invert after
            return np.rint(np.clip(out, 0, 255)).astype(np.uint8)
        raw_max = float(image.max())
        if inverted:
            image = image.max() - image
        center, width = window_image(image, ds, raw_max, inverted, method, voi_func, exclude_background, custom)
        out = apply_windowing(image, window_width=width, window_center=center, voi_func=voi_func, y_min=0, y_max=255)
        return np.rint(np.clip(out, 0, 255)).astype(np.uint8)

    return preprocess_dicom
