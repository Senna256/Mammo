# Our models with the protocols of published VinDr-Mammo work

## masses

### A. COCO mAP50 on positive TEST images (Buyukdemirci & Saritas protocol)

| Model | Epoch | mAP50 positive images | mAP50 whole TEST | AR@100 (0.50:0.95) |
|---|---|---|---|---|
| Swin-T · full | 13 | 0.389 (0.332-0.452) | 0.213 (0.159-0.280) | 0.500 (0.466-0.532) |
| Swin-T · 4k | 57 | 0.400 (0.333-0.478) | 0.244 (0.179-0.324) | 0.397 (0.355-0.445) |
| Swin-T · positives | 91 | 0.465 (0.388-0.556) | 0.147 (0.108-0.211) | 0.426 (0.389-0.467) |
| ViT-S · full | 11 | 0.262 (0.213-0.327) | 0.172 (0.123-0.235) | 0.454 (0.415-0.492) |
| ViT-S · 4k | 67 | 0.276 (0.225-0.352) | 0.163 (0.110-0.229) | 0.299 (0.260-0.340) |
| ViT-S · positives | 96 | 0.318 (0.258-0.401) | 0.123 (0.078-0.186) | 0.291 (0.255-0.328) |
| *Buyukdemirci & Saritas 2026 (DINO + ConvNeXt-S, 1280x1600)* | | *0.709* | | |
| *Bhat et al. 2025, Exemplar Med-DETR (Swin)* | | *0.700* | | |
| *Bulatovic et al.* | | *0.671* | | |
| *Mammo-CLIP (Ghosh et al., MICCAI 2024)* | | *0.580* | | |

### B. TransReg protocol (NMS 0.1, IoU > 0.2): recall at 0.5 / 1 / 2 FPPI

| Model | FPPI over whole TEST | FPPI over positive images only |
|---|---|---|
| Swin-T · full | 0.624 / 0.688 / 0.759 | 0.612 / 0.684 / 0.759 |
| Swin-T · 4k | 0.582 / 0.658 / 0.709 | 0.544 / 0.595 / 0.671 |
| Swin-T · positives | 0.633 / 0.705 / 0.768 | 0.646 / 0.713 / 0.768 |
| ViT-S · full | 0.532 / 0.671 / 0.759 | 0.498 / 0.624 / 0.734 |
| ViT-S · 4k | 0.523 / 0.620 / 0.650 | 0.477 / 0.595 / 0.633 |
| ViT-S · positives | 0.494 / 0.582 / 0.671 | 0.523 / 0.629 / 0.696 |
| *Faster R-CNN + ResNet-50 FPN (single view)* | *0.747 / 0.810 / 0.869* | |
| *Faster R-CNN + Swin-T FPN (single view)* | *0.781 / 0.834 / 0.878* | |
| *TransReg + Swin-T (dual view)* | *0.797 / 0.852 / 0.895* | |

## lesions

### A. COCO mAP50 on positive TEST images (Buyukdemirci & Saritas protocol)

| Model | Epoch | mAP50 positive images | mAP50 whole TEST | AR@100 (0.50:0.95) |
|---|---|---|---|---|
| Swin-T · full | 10 | 0.194 (0.162-0.242) | 0.141 (0.109-0.187) | 0.456 (0.428-0.484) |
| Swin-T · 4k | 37 | 0.298 (0.247-0.354) | 0.201 (0.154-0.254) | 0.375 (0.346-0.404) |
| Swin-T · positives | 97 | 0.360 (0.305-0.418) | 0.161 (0.121-0.216) | 0.367 (0.338-0.397) |
| ViT-S · full | 88 | 0.129 (0.091-0.174) | 0.119 (0.080-0.164) | 0.171 (0.143-0.198) |
| ViT-S · 4k | 38 | 0.217 (0.172-0.266) | 0.142 (0.099-0.189) | 0.269 (0.240-0.297) |
| ViT-S · positives | 96 | 0.252 (0.202-0.308) | 0.116 (0.075-0.163) | 0.238 (0.210-0.266) |

### B. TransReg protocol (NMS 0.1, IoU > 0.2): recall at 0.5 / 1 / 2 FPPI

| Model | FPPI over whole TEST | FPPI over positive images only |
|---|---|---|
| Swin-T · full | 0.478 / 0.560 / 0.639 | 0.385 / 0.491 / 0.611 |
| Swin-T · 4k | 0.504 / 0.580 / 0.619 | 0.420 / 0.518 / 0.593 |
| Swin-T · positives | 0.524 / 0.573 / 0.635 | 0.507 / 0.558 / 0.622 |
| ViT-S · full | 0.314 / 0.347 / 0.392 | 0.246 / 0.288 / 0.336 |
| ViT-S · 4k | 0.429 / 0.496 / 0.573 | 0.367 / 0.460 / 0.533 |
| ViT-S · positives | 0.394 / 0.489 / 0.562 | 0.414 / 0.507 / 0.577 |
