#!/usr/bin/env python3
"""Generates the step-2 scripts (other detectors) for the three TRAIN regimes.

Every script is a copy of an existing masses_epochs script with only the model, the regime, the
preprocessing (option) and the paths changed, so the experiments stay comparable:

    yolo12l     Ultralytics YOLO12-L (26.4 M params, closest to Swin-T + YOLOv8, 28.8 M), COCO-pretrained
                <- yolo12/Train/positives/train_yolo12_positives_masses.py (YOLO12-s), size changed
    swin_frcnn  Swin-T + FPN + Faster R-CNN (same backbone as Swin-T + YOLOv8)
                <- swin_frcnn/Train/positives/train_swin_frcnn_positives_masses.py
    vit_frcnn   ViT-S + FPN + Faster R-CNN (same backbone and P3/P4/P5 adapters as ViT-S + YOLOv8)
                <- vit/Train/positives/train_vit_positives_masses.py, YOLOv8 head replaced by Faster R-CNN

Regimes (as the existing Swin / ViT experiments): positives (100 % positive), 4k (30 %), full (10 %).
Preprocessing: --preprocess current | fullres | fullres_bgfix (the resolution comparison of the
preprocessing review; see Concept tests/Preprocessing/resolution_runs). Re-run this script with the
chosen one before launching: it overwrites the generated scripts.

Usage: python make_phase2.py --preprocess current
"""
import argparse
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent  # masses_epochs/
REGIMES = {  # regime: (folder, file prefix style, TRAIN_POSITIVE_FRACTION line)
    "positives": ("positives", "TRAIN_POSITIVE_FRACTION = 1.0  # only the mass-positive TRAIN images"),
    "4k": ("4k images", "TRAIN_POSITIVE_FRACTION = 0.30  # all mass-positive TRAIN images + random negatives: 30 % positives / 70 % negatives"),
    "full": ("full_dataset", "TRAIN_POSITIVE_FRACTION = 0.10  # all mass-positive TRAIN images + random negatives: 10 % positives / 90 % negatives"),
}


TEMPLATE_COMMIT = "61f33ee"  # templates are read from git (this commit), never from the generated files


def read_template(path):
    rel = path.resolve().relative_to(HERE.parents[3])  # path inside the Mammo repository
    return subprocess.run(["git", "show", f"{TEMPLATE_COMMIT}:{rel}"], cwd=HERE, check=True,
                          capture_output=True, text=True).stdout


def file_names(model, regime):
    if regime == "positives":
        return f"train_{model}_positives_masses.py", f"eval_{model}_positives_masses.py"
    return f"train_{regime}_{model}_masses.py", f"eval_{regime}_{model}_masses.py"


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old[:80], text.count(old))
    return text.replace(old, new)


def set_regime(text, regime):
    """positives -> 4k / full: the same lines that differ between the existing Swin regime scripts."""
    if regime == "positives":
        return text
    text = sub(text, 'REGIME = "positives"', f'REGIME = "{regime}"')
    text = sub(text, REGIMES["positives"][1], REGIMES[regime][1])
    text = text.replace('TRAIN regime "positives"', f'TRAIN regime "{regime}"')
    text = text.replace("[TRAIN positives]", f"[TRAIN {regime}]")
    text = re.sub(r"TRAIN regime: positives", f"TRAIN regime: {regime}", text)
    text = re.sub(r"TRAIN regime positives", f"TRAIN regime {regime}", text)
    return text


# ---------------------------------------------------------------- preprocessing (resolution review)
CROP_OLD = """        image, _ = resize_keep_aspect(image, self.img_size)
        resized_h, resized_w = image.shape
        x1, y1, x2, y2 = detect_breast_roi(image)
        crop = image[y1:y2, x1:x2]
        labels = transform_boxes_to_roi(labels, resized_w, resized_h, x1, y1, x2, y2)
"""
CROP_NEW = """        # FULLRES: the crop box is still found on the image reduced to img_size (same ROI as before),
        # but the crop is taken from the original image, so it is reduced only once (in resize_and_pad).
        small, small_scale = resize_keep_aspect(image, self.img_size)
        x1, y1, x2, y2 = detect_breast_roi(small)
        orig_h, orig_w = image.shape
        X1, Y1 = max(0, int(np.floor(x1 / small_scale))), max(0, int(np.floor(y1 / small_scale)))
        X2, Y2 = min(orig_w, int(np.ceil(x2 / small_scale))), min(orig_h, int(np.ceil(y2 / small_scale)))
        crop = image[Y1:Y2, X1:X2]
        labels = transform_boxes_to_roi(labels, orig_w, orig_h, X1, Y1, X2, Y2)
"""
BGFIX_OLD = """        image = image.max() - image
    return preprocess_window("""
BGFIX_NEW = """        image = image.max() - image
    image = image - background_cut(image)  # BGFIX: IMS grey background removed (background_fix.py)
    return preprocess_window("""
BGFIX_IMPORT_OLD = "from mammo_prep.windowing import preprocess_window\n"
BGFIX_IMPORT_NEW = ("from mammo_prep.windowing import preprocess_window\n\n"
                    "# BGFIX: IMS background correction of the preprocessing review\n"
                    "import sys  # noqa: E402\n"
                    "sys.path.insert(0, str(Path(__file__).resolve().parents[4] / \"Concept tests\" / \"Preprocessing\"))\n"
                    "from background_fix import background_cut  # noqa: E402\n")


def set_preprocess(text, preprocess):
    if preprocess in ("fullres", "fullres_bgfix"):
        text = sub(text, CROP_OLD, CROP_NEW)
    if preprocess == "fullres_bgfix":
        text = sub(text, BGFIX_OLD, BGFIX_NEW)
        text = sub(text, BGFIX_IMPORT_OLD, BGFIX_IMPORT_NEW)
    return text


# ---------------------------------------------------------------- ViT-S + Faster R-CNN
VIT_FRCNN_MODEL = '''class ViTPyramid(nn.Module):
    """ViT-S P3 / P4 / P5 exactly as in ViT-S + YOLOv8 (blocks 3 / 7 / 11, 1x1 adapters, strides 8 / 16 / 32) + FPN."""

    def __init__(self, img_size=IMG_SIZE, pretrained=True):
        super().__init__()
        self.body = ViTBackbone(pretrained=pretrained, img_size=img_size)
        self.fpn = FeaturePyramidNetwork(list(VIT_FEATURE_CHANNELS), FPN_CHANNELS, extra_blocks=LastLevelMaxPool())
        self.out_channels = FPN_CHANNELS

    def forward(self, x):
        p3, p4, p5 = (adapter(feature) for adapter, feature in zip(self.body.feature_adapters, self.body(x)))
        height, width = x.shape[-2:]
        p3 = F.interpolate(p3, size=(height // 8, width // 8), mode="bilinear", align_corners=False)
        p4 = F.interpolate(p4, size=(height // 16, width // 16), mode="bilinear", align_corners=False)
        p5 = self.body.p5_downsample(p5)
        return self.fpn(OrderedDict((str(i), f) for i, f in enumerate((p3, p4, p5))))


class ViTFasterRCNN(nn.Module):
    """ViT-S + FPN + Faster R-CNN (torchvision): the same backbone as ViT-S + YOLOv8, another detector head.

    Same interface as Swin-T + Faster R-CNN (swin_frcnn): in training mode model(images) returns the images and
    the criterion runs Faster R-CNN with the targets; in eval() it returns the detections in the YOLOv8
    decoded layout (B, 4 + nc, N), so the same NMS 0.70, top 10 and metrics apply.
    """

    def __init__(self, img_size=IMG_SIZE, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        self.backbone = ViTPyramid(img_size=img_size, pretrained=pretrained)
        cfg = timm.get_pretrained_cfg(MODEL_NAME)
        anchors = AnchorGenerator(sizes=ANCHOR_SIZES, aspect_ratios=((0.5, 1.0, 2.0),) * len(ANCHOR_SIZES))
        self.frcnn = FasterRCNN(self.backbone, num_classes=num_classes + 1,  # + background
                                min_size=img_size, max_size=img_size,
                                image_mean=list(cfg.mean), image_std=list(cfg.std),
                                rpn_anchor_generator=anchors,
                                box_roi_pool=MultiScaleRoIAlign(["0", "1", "2"], output_size=7, sampling_ratio=2),
                                box_score_thresh=0.0, box_nms_thresh=0.70,
                                box_detections_per_img=DETECTIONS_PER_IMAGE)

    def forward(self, x):
        if self.training:
            return x  # the criterion runs Faster R-CNN with the targets (see create_loss)
        outputs = self.frcnn(list(x))
        decoded = x.new_zeros((len(outputs), 4 + NUM_CLASSES, DETECTIONS_PER_IMAGE))
        for i, out in enumerate(outputs):
            n, b = len(out["boxes"]), out["boxes"]
            decoded[i, 0, :n] = (b[:, 0] + b[:, 2]) / 2
            decoded[i, 1, :n] = (b[:, 1] + b[:, 3]) / 2
            decoded[i, 2, :n] = b[:, 2] - b[:, 0]
            decoded[i, 3, :n] = b[:, 3] - b[:, 1]
            decoded[i, 4, :n] = out["scores"]
        return decoded


MODEL_CLASS = ViTFasterRCNN


def build_model(img_size=IMG_SIZE, pretrained=True):
    return MODEL_CLASS(img_size=img_size, num_classes=NUM_CLASSES, pretrained=pretrained).to(DEVICE)
'''
FRCNN_CONSTS = ('FPN_CHANNELS = 256\n'
                'ANCHOR_SIZES = ((32,), (64,), (128,), (256,))  # one per FPN level (strides 8 / 16 / 32 + max-pool 64); masses: median 97 px\n'
                'DETECTIONS_PER_IMAGE = 100  # boxes kept by Faster R-CNN per image, before the protocol NMS + top 10\n')
FRCNN_IMPORTS = ("from torchvision.models.detection import FasterRCNN\n"
                 "from torchvision.models.detection.anchor_utils import AnchorGenerator\n"
                 "from torchvision.ops import MultiScaleRoIAlign\n"
                 "from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool\n")


def frcnn_loss_block(text):
    """The Faster R-CNN loss block of swin_frcnn (FasterRCNNLoss, create_loss, compute_loss)."""
    a = text.index("class FasterRCNNLoss:")
    b = text.index("    return loss\n", text.index("def compute_loss(")) + len("    return loss\n")
    return text[a:b]


def vit_to_frcnn(text, frcnn_train_text, is_train):
    a = text.index("class ViTYOLO(nn.Module):")
    b = text.index("    return model\n", text.index("def build_model(")) + len("    return model\n")
    text = text[:a] + VIT_FRCNN_MODEL + text[b:]
    text = sub(text, "from ultralytics.nn.modules import Detect\n", FRCNN_IMPORTS)
    text = sub(text, "from pathlib import Path\n", "from collections import OrderedDict\nfrom pathlib import Path\n")
    text = sub(text, 'MODEL_DESCRIPTION = "ViT-Small"', 'MODEL_DESCRIPTION = "ViT-Small + Faster R-CNN"')
    anchor = "VIT_FEATURE_CHANNELS = (192, 384, 768)"
    i = text.index("\n", text.index(anchor)) + 1
    text = text[:i] + FRCNN_CONSTS + text[i:]
    if is_train:
        a = text.index("class DetectionLossModel(nn.Module):")
        b = text.index("    return loss.sum()\n") + len("    return loss.sum()\n")
        text = text[:a] + frcnn_loss_block(frcnn_train_text) + text[b:]
        text = sub(text, "from ultralytics.utils.loss import v8DetectionLoss\n", "")
        text = sub(text, "from types import SimpleNamespace\n", "")
        text = sub(text, "    The Detect head must stay in train() mode: in eval() it returns decoded\n    boxes, not the raw outputs v8DetectionLoss expects.",
                   "    Faster R-CNN must stay in train() mode: in eval() it returns detections, not\n    losses.")
        text = text.replace('    print(f"{MODEL_DESCRIPTION.upper()} + YOLOv8 TRAINING', '    print(f"{MODEL_DESCRIPTION.upper()} TRAINING')
        text = text.replace('description=f"Train {MODEL_DESCRIPTION} + YOLOv8 (TRAIN', 'description=f"Train {MODEL_DESCRIPTION} (TRAIN')
    return text


# ---------------------------------------------------------------- per model
def header(text, model, regime, preprocess, source):
    note = (f'"""STEP 2 ({model}, regime {regime}, preprocessing {preprocess}), generated by masses_epochs/make_phase2.py\n'
            f'from {source}: only the model, the regime, the preprocessing and the paths change.\n\n')
    i = text.index('"""') + 3  # after the opening quotes of the module docstring (there may be a shebang first)
    return text[:i] + note[3:] + text[i:]


def eval_paths(text, model, regime, train_name):
    a = text.index("EXPERIMENTS_ROOT = Path(__file__)")
    b = text.index("\n", text.index("OUTPUT_DIR = ")) + 1
    folder = REGIMES[regime][0]
    new = (f'EXPERIMENTS_ROOT = Path(__file__).resolve().parents[3]  # Without _dataleak/masses_epochs/\n'
           f'TRAIN_SCRIPT = EXPERIMENTS_ROOT / "{model}" / "Train" / "{folder}" / "{train_name}"\n'
           f'CHECKPOINT_DIR = TRAIN_SCRIPT.parent / "outputs"\n'
           f'OUTPUT_DIR = EXPERIMENTS_ROOT / "Test" / "outputs" / "{model}_{regime}"\n')
    text = text[:a] + new + text[b:]
    text = re.sub(r'EXPERIMENT = "[^"]*"\nEXPERIMENT_LABEL = "[^"]*"\n',
                  f'EXPERIMENT = "{model}_{regime}"\nEXPERIMENT_LABEL = "{model} · {regime}"\n', text)
    return text


def generate(preprocess):
    sources = {
        "yolo12l": (HERE / "yolo12/Train/positives/train_yolo12_positives_masses.py",
                    HERE / "yolo12/Test/positives/eval_yolo12_positives_masses.py"),
        "swin_frcnn": (HERE / "swin_frcnn/Train/positives/train_swin_frcnn_positives_masses.py",
                       HERE / "swin_frcnn/Test/positives/eval_swin_frcnn_positives_masses.py"),
        "vit_frcnn": (HERE / "vit/Train/positives/train_vit_positives_masses.py",
                      HERE.parent / "masses/vit/Test/positives/eval_vit_positives_masses.py"),
    }
    frcnn_train = read_template(sources["swin_frcnn"][0])
    made = []
    for model, (src_train, src_eval) in sources.items():
        for regime, (folder, _) in REGIMES.items():
            train_name, eval_name = file_names(model, regime)
            t, e = read_template(src_train), read_template(src_eval)
            if model == "yolo12l":
                t = sub(t, 'MODEL_DESCRIPTION = "YOLO12-s"\nMODEL_NAME = "yolo12s"', 'MODEL_DESCRIPTION = "YOLO12-L"\nMODEL_NAME = "yolo12l"')
                t = sub(t, 'weights/yolo12s.pt")', 'weights/yolo12l.pt")')
                e = sub(e, 'MODEL_DESCRIPTION = "YOLO12-s"\nMODEL_NAME = "yolo12s"', 'MODEL_DESCRIPTION = "YOLO12-L"\nMODEL_NAME = "yolo12l"')
                e = sub(e, 'weights/yolo12s.pt")', 'weights/yolo12l.pt")')
                e = sub(e, 'MAX_DETECTIONS = 10\n',
                        'MAX_DETECTIONS = 10\n# YOLO12-L gives every one of its 21,504 candidates a non-zero score: Ultralytics NMS on all of them takes\n# ~25 s per image and stops at its time limit, leaving the rest of the batch without detections. Greedy NMS\n# keeps boxes in score order and each decision depends only on higher-scoring boxes, so the MAX_DETECTIONS\n# boxes kept from the PRE_NMS_TOP_K best candidates are exactly the ones kept from all candidates; if fewer\n# are kept, K grows up to all candidates. Same function and thresholds as the other models (CONF_THRESHOLD 0);\n# checked on VAL images: identical to NMS on all candidates.\nPRE_NMS_TOP_K = 100\n')
                e = sub(e, '        detections = non_max_suppression(decoded.float(), conf_thres=CONF_THRESHOLD,\n                                         iou_thres=NMS_IOU_THRESHOLD, max_det=MAX_DETECTIONS)\n',
                        '        detections = run_nms(decoded)\n')
                e = sub(e, 'def load_model(checkpoint_path):\n',
                        'def run_nms(decoded):\n    """Ultralytics NMS (CONF_THRESHOLD, NMS_IOU_THRESHOLD, MAX_DETECTIONS) of each image on its top-K candidates."""\n    results = []\n    for pred in decoded.float():\n        k = PRE_NMS_TOP_K\n        while True:\n            k = min(k, pred.shape[1])\n            top = pred[4:].amax(0).topk(k).indices\n            det = non_max_suppression(pred[None, :, top], conf_thres=CONF_THRESHOLD, iou_thres=NMS_IOU_THRESHOLD,\n                                      max_det=MAX_DETECTIONS, max_time_img=3600)[0]\n            if len(det) == MAX_DETECTIONS or k == pred.shape[1]:\n                break\n            k *= 4\n        results.append(det)\n    return results\n\n\ndef load_model(checkpoint_path):\n')
            if model == "vit_frcnn":
                t = vit_to_frcnn(t, frcnn_train, is_train=True)
                e = vit_to_frcnn(e, frcnn_train, is_train=False)
            t = set_preprocess(set_regime(t, regime), preprocess)
            e = set_preprocess(eval_paths(e, model, regime, train_name), preprocess)
            t, e = header(t, model, regime, preprocess, src_train.relative_to(HERE.parent)), header(e, model, regime, preprocess, src_eval.relative_to(HERE.parent))
            for kind, name, text in (("Train", train_name, t), ("Test", eval_name, e)):
                d = HERE / model / kind / folder
                d.mkdir(parents=True, exist_ok=True)
                (d / name).write_text(text)
                made.append(d / name)
    return made


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preprocess", choices=["current", "fullres", "fullres_bgfix"], required=True)
    args = p.parse_args()
    for f in generate(args.preprocess):
        print(f.relative_to(HERE))
