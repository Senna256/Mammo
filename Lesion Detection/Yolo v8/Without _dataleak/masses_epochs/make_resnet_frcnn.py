#!/usr/bin/env python3
"""Generates the standard Faster R-CNN scripts (resnet_frcnn/) from the Swin-T + Faster R-CNN ones (swin_frcnn/).

resnet_frcnn is torchvision's fasterrcnn_resnet50_fpn_v2 as it comes: ResNet-50 + FPN + Faster R-CNN, the whole
detector pretrained on COCO (like YOLO12-L), with its own anchors. It is the external reference on the two-stage
side, as YOLO12-L is on the one-stage side.

Only the model changes. Everything else is copied from swin_frcnn for the three regimes (positives, 4k, full):
data, split, preprocessing (current), augmentation, recipe (AdamW 1e-4, 100 epochs, batch 8 x 4, seed 42), the
weights saved every epoch, the per-epoch VAL evaluation and the TEST protocol. Settings kept equal to swin_frcnn:
input 1024 x 1024 with no internal resizing, no score floor, Faster R-CNN NMS 0.70 and at most 100 boxes per image
before the protocol NMS 0.70 + top 10. The whole network is trained (trainable_backbone_layers=5), as every other
model is fine-tuned end to end.

    python make_resnet_frcnn.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = "/home/enric/Mammo/weights/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
REGIMES = {"positives": ("positives", "positives"), "4k images": ("4k", "4k images"), "full_dataset": ("full", "full_dataset")}

NEW_MODEL = '''class ResNetFasterRCNN(nn.Module):
    """torchvision fasterrcnn_resnet50_fpn_v2 (ResNet-50 + FPN + Faster R-CNN), whole detector pretrained on COCO.

    Same interface as SwinFasterRCNN (SWIN_DIR), so the training loop and the evaluation are unchanged:
    - training: model(images) returns the images, and the criterion (create_loss) runs Faster R-CNN with
      the targets and returns the sum of its four losses (RPN + ROI heads, classification + box);
    - eval(): model(images) returns the detections in the YOLOv8 decoded layout (B, 4 + nc, N), boxes as
      centre x, centre y, width, height in pixels, zero-padded, so the same Ultralytics NMS (0.70, top 10)
      and metrics apply.
    The COCO box predictor (91 classes) is replaced by one with 2 outputs (mass + background); the rest keeps
    the COCO weights, including torchvision's own anchors and ImageNet normalisation.
    `backbone` is the ResNet-50 body + FPN (validate() puts it in eval mode, as in the other scripts).
    """

    def __init__(self, img_size=IMG_SIZE, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        # Images are already 1024 x 1024: min_size = max_size = IMG_SIZE means no resizing inside.
        self.frcnn = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, trainable_backbone_layers=5,
                                                min_size=img_size, max_size=img_size,
                                                box_score_thresh=0.0, box_nms_thresh=0.70,
                                                box_detections_per_img=DETECTIONS_PER_IMAGE)
        if pretrained:
            self.frcnn.load_state_dict(torch.load(COCO_WEIGHTS, map_location="cpu", weights_only=True))
        in_features = self.frcnn.roi_heads.box_predictor.cls_score.in_features
        self.frcnn.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)  # + background
        self.backbone = self.frcnn.backbone

    def forward(self, x):
        if self.training:
            return x  # the criterion runs Faster R-CNN with the targets (see create_loss)
        outputs = self.frcnn(list(x))
        decoded = x.new_zeros((len(outputs), 4 + NUM_CLASSES, DETECTIONS_PER_IMAGE))
        for i, out in enumerate(outputs):
            n = len(out["boxes"])
            b = out["boxes"]
            decoded[i, 0, :n] = (b[:, 0] + b[:, 2]) / 2
            decoded[i, 1, :n] = (b[:, 1] + b[:, 3]) / 2
            decoded[i, 2, :n] = b[:, 2] - b[:, 0]
            decoded[i, 3, :n] = b[:, 3] - b[:, 1]
            decoded[i, 4, :n] = out["scores"]
        return decoded


MODEL_CLASS = ResNetFasterRCNN
'''


def sub(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"expected {count} x {old[:70]!r}, found {text.count(old)}")
    return text.replace(old, new)


def convert(text, regime_short, is_train):
    a = text.index("class SwinFPNBackbone(nn.Module):")
    b = text.index("MODEL_CLASS = SwinFasterRCNN\n") + len("MODEL_CLASS = SwinFasterRCNN\n")
    text = text[:a] + NEW_MODEL + text[b:]
    text = sub(text, 'MODEL_DESCRIPTION = "Swin-Tiny + Faster R-CNN"\n'
                     'MODEL_NAME = "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k"  # ImageNet-21k pretraining + 1k fine-tune, as ViT\n'
                     'SWIN_CHANNELS = (192, 384, 768)  # channels of Swin stages 1-3 (strides 8 / 16 / 32)\n',
               'MODEL_DESCRIPTION = "ResNet-50 + FPN + Faster R-CNN (COCO)"\n'
               f'COCO_WEIGHTS = "{WEIGHTS}"  # torchvision FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1\n')
    # torchvision's own FPN, anchors and RoI pooling are used: drop the Swin-specific constants and imports.
    text = re.sub(r"FPN_CHANNELS = 256\n", "", text, count=1)
    text = re.sub(r"ANCHOR_SIZES = .*\n", "", text, count=1)
    text = sub(text, "from torchvision.models.detection import FasterRCNN\n"
                     "from torchvision.models.detection.anchor_utils import AnchorGenerator\n"
                     "from torchvision.ops import MultiScaleRoIAlign\n"
                     "from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool\n",
               "from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2\n"
               "from torchvision.models.detection.faster_rcnn import FastRCNNPredictor\n")
    text = sub(text, "import timm\n", "")
    text = text.replace("(see SwinFasterRCNN)", "(see ResNetFasterRCNN)")
    if is_train:
        text = sub(text, "DROP_PATH_RATE = 0.1  # stochastic depth in the backbone; set explicitly so Swin and ViT match\n",
                   "DROP_PATH_RATE = 0.1  # kept for the printout only: ResNet-50 has no stochastic depth\n")
    # Paths and names of the experiment.
    text = text.replace("swin_frcnn", "resnet_frcnn").replace("SWIN_DIR", "swin_frcnn")
    head = text.index('"""') + 3
    text = text[:head] + (f"STANDARD FASTER R-CNN (resnet_frcnn, regime {regime_short}), generated by masses_epochs/make_resnet_frcnn.py\n"
                          f"from the swin_frcnn script of the same regime: only the model changes (ResNet-50 + FPN + Faster R-CNN,\n"
                          f"torchvision fasterrcnn_resnet50_fpn_v2, whole detector pretrained on COCO). The description below is\n"
                          f"inherited from swin_frcnn; for this script read Swin-T as ResNet-50.\n\n") + text[head:]
    return text


for regime_dir, (short, _) in REGIMES.items():
    for kind, prefix in (("Train", "train"), ("Test", "eval")):
        src_dir = HERE / "swin_frcnn" / kind / regime_dir
        (src,) = list(src_dir.glob(f"{prefix}_*.py"))
        out_dir = HERE / "resnet_frcnn" / kind / regime_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / src.name.replace("swin_frcnn", "resnet_frcnn")
        out.write_text(convert(src.read_text(), short, kind == "Train"))
        print(out.relative_to(HERE))
