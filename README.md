# Mammo

Research code for **mass detection in mammography** on the [VinDr-Mammo](https://physionet.org/content/vindr-mammo/) dataset: DICOM preprocessing, dataset handling, and a controlled comparison of transformer backbones (Swin-T, ViT-S) and detectors (YOLOv8 head, Faster R-CNN, YOLO12-L).

This repository is part of the [IMPACT project](https://github.com/IMPACT-project-UdG) (PID2024-157201OB-C21).

> ⚠️ Research use only. Not a medical device and not intended for clinical decisions.

## Repository structure

```
Mammo/
├── mammo_prep/                       # Mammography preprocessing package
├── vindr_dataset/                    # VinDr-Mammo utilities (annotations, windowing tests)
└── Lesion Detection/
    └── Yolo v8/
        ├── Without _dataleak/        # Current work (patient-level validation split)
        │   ├── masses_epochs/        # Main experiments: every model, weights saved every epoch
        │   ├── masses/               # First masses-only runs (Swin-T and ViT-S + YOLOv8)
        │   ├── Concept tests/        # Preprocessing review, Weighted Box Fusion test
        │   ├── literature_comparison/  # Evaluation with the protocols of published papers
        │   └── Test/                 # Cross-model comparison scripts
        └── ...                       # Earlier experiments (kept for reference)
```

### `mammo_prep/`
Preprocessing of full-field digital mammograms, shared by every model (see [`mammo_prep/README.md`](mammo_prep/README.md)):
1. DICOM reading; MONOCHROME1 images are inverted.
2. Intensity windowing to 8 bits (`breast_tissue`: percentiles 25–95 of the non-background pixels, widened by 50 %).
3. Resize to 1024 px (longest side, aspect ratio kept).
4. Breast detection: adaptive background threshold, morphological closing and opening, largest contour.
5. Crop to the breast, resize and pad to 1024 × 1024.
6. Training only: horizontal flip and contrast/brightness augmentation.

Each step was reviewed against alternatives (other windowing methods, VOI functions, a background fix for one vendor, cropping at full resolution); none detected more masses on validation, so the pipeline above is kept. The scripts are in `Concept tests/Preprocessing/`.

### `masses_epochs/`: the models

| Folder | Model | Backbone pretraining |
|---|---|---|
| `swin/` | Swin-T + YOLOv8 detection head | ImageNet |
| `vit/` | ViT-S (with P3/P4/P5 adapters) + YOLOv8 detection head | ImageNet |
| `swin_frcnn/` | Swin-T + FPN + Faster R-CNN | ImageNet |
| `vit_frcnn/` | ViT-S + FPN + Faster R-CNN | ImageNet |
| `yolo12l/` | YOLO12-L ([Ultralytics](https://github.com/ultralytics/ultralytics)), whole detector | COCO |
| `resnet_frcnn/` | ResNet-50 + FPN + Faster R-CNN (torchvision `fasterrcnn_resnet50_fpn_v2`), whole detector | COCO |

The models are meant to be compared in pairs, changing one part at a time: Swin-T vs ViT-S with the same head isolates the backbone; YOLOv8 head vs Faster R-CNN with the same backbone isolates the detector (neck and head together). YOLO12-L and the ResNet-50 Faster R-CNN are off-the-shelf references, one-stage and two-stage.

Each model has `Train/` and `Test/` folders with one script per training regime:
- `positives`: only the 811 training images that contain a mass;
- `4k images`: those 811 plus images without a mass, 2,703 in total (30 % with a mass);
- `full_dataset`: 8,110 images in total (10 % with a mass).

The images without a mass are drawn with a fixed seed (42).

Within a model, the scripts are identical except for the regime and the paths. Across models, only the model definition changes: data, split, preprocessing, augmentation, recipe (AdamW, learning rate 1e-4, 100 epochs, effective batch 32, seed 42) and evaluation are the same.

## Evaluation protocol

The same protocol is used for every model and has not changed:
- Only `Mass` boxes are lesions; images whose only findings are not masses are excluded.
- Validation: 10 % of the official training studies (split by study, seed 42). The official test split is used only once a model and epoch have been chosen on validation.
- Post-processing: no confidence floor, NMS at IoU 0.70, at most 10 boxes per image.
- Metrics: sensitivity (TPR) at 0.25, 0.5, 1 and 2 false positives per image, and average precision, with a detection counted as correct at IoU ≥ 0.3 (also reported at 0.5).
- Epoch selection: the epoch with the lowest validation loss.

## Getting started

### 1. Requirements
- Python 3.10+
- PyTorch with CUDA
- `timm`, `ultralytics`, `torchvision`, `pydicom`, `opencv-python`, `numpy`, `pandas`

```bash
git clone https://github.com/Senna256/Mammo.git
cd Mammo
pip install torch torchvision timm ultralytics pydicom opencv-python numpy pandas
pip install -e mammo_prep
```

### 2. Data
Download VinDr-Mammo from PhysioNet (credentialed access required). The image folder and the annotations CSV are set at the top of each script (`NETWORK_IMAGES`, `ANNOTATIONS_CSV`).

### 3. Training and validation

```bash
cd "Lesion Detection/Yolo v8/Without _dataleak/masses_epochs"

# One forward/backward check
python swin_frcnn/Train/positives/train_swin_frcnn_positives_masses.py --test

# Train, then evaluate every saved epoch on validation
CUDA_VISIBLE_DEVICES=0 ./run_detector.sh \
    swin_frcnn/Train/positives/train_swin_frcnn_positives_masses.py \
    swin_frcnn/Test/positives/eval_swin_frcnn_positives_masses.py
```

`run_detector.sh` can send a phone notification when a run ends; it reads the notification topic from a local `notify_done.sh`, which is not part of the repository.

## Dataset

Nguyen, H. T. et al. *VinDr-Mammo: A large-scale benchmark dataset for computer-aided diagnosis in full-field digital mammography.* Scientific Data, 2023. The dataset is **not** included in this repository and is subject to its own license; no images from it are stored here.

## Status

Work in progress: the Faster R-CNN and YOLO12-L runs are being trained and evaluated.

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

This repository is part of my PhD thesis, carried out at [ViCOROB](https://vicorob.udg.edu/) (University of Girona) under the supervision of Dr. Robert Martí, within the [IMPACT project](https://github.com/IMPACT-project-UdG).

This work was funded by Proyecto PID2024-157201OB-C21 (IMPACT), financed by MICIU/AEI/10.13039/501100011033 and by FEDER, UE.

## Authors

- **Enric** ([@Senna256](https://github.com/Senna256)) — PhD student, [ViCOROB](https://vicorob.udg.edu/), University of Girona · [ORCID](https://orcid.org/0009-0005-6355-2165)
- **Dr. Robert Martí** ([@rmartimarly](https://github.com/rmartimarly)) (supervisor)  — [ViCOROB](https://vicorob.udg.edu/), University of Girona · [ORCID](https://orcid.org/0000-0002-8080-2710)
