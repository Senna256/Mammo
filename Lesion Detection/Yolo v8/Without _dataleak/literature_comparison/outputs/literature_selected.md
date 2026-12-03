# Masses: literature protocols by checkpoint-selection criterion

## COCO mAP50 on the 219 mass-positive TEST images

| Model | first run, lowest VAL loss | second run, lowest VAL loss | second run, best VAL TPR (3-epoch mean) |
|---|---|---|---|
| Swin-T · full | 0.389 (0.332-0.452), ep 13 | 0.318 (0.272-0.380), ep 17 | 0.343 (0.296-0.408), ep 13 |
| Swin-T · 4k | 0.400 (0.333-0.478), ep 57 | 0.413 (0.341-0.503), ep 60 | 0.447 (0.381-0.522), ep 12 |
| Swin-T · positives | 0.465 (0.388-0.556), ep 91 | 0.473 (0.394-0.562), ep 96 | 0.467 (0.391-0.561), ep 74 |
| Swin-T · positives · 600 ep | — | 0.380 (0.302-0.467), ep 342 | 0.472 (0.399-0.563), ep 70 |
| ViT-S · full | 0.262 (0.213-0.327), ep 11 | 0.260 (0.211-0.325), ep 18 | 0.242 (0.198-0.299), ep 10 |
| ViT-S · 4k | 0.276 (0.225-0.352), ep 67 | 0.266 (0.208-0.340), ep 68 | 0.304 (0.260-0.364), ep 9 |
| ViT-S · positives | 0.318 (0.258-0.401), ep 96 | 0.312 (0.250-0.390), ep 97 | 0.317 (0.261-0.401), ep 7 |
| ViT-B · positives | — | 0.337 (0.272-0.421), ep 97 | 0.324 (0.271-0.392), ep 8 |
| *Buyukdemirci & Saritas 2026 (DINO + ConvNeXt-S, 1280x1600)* | *0.709* | | |
| *Bhat et al. 2025, Exemplar Med-DETR (Swin)* | *0.700* | | |
| *Bulatovic et al.* | *0.671* | | |
| *Mammo-CLIP (Ghosh et al., MICCAI 2024)* | *0.580* | | |

## TransReg protocol: recall at 0.5 / 1 / 2 FPPI (NMS 0.1, IoU > 0.2, FPPI over whole TEST)

| Model | first run, lowest VAL loss | second run, lowest VAL loss | second run, best VAL TPR (3-epoch mean) |
|---|---|---|---|
| Swin-T · full | 0.624 / 0.688 / 0.759 | 0.536 / 0.620 / 0.705 | 0.641 / 0.692 / 0.747 |
| Swin-T · 4k | 0.582 / 0.658 / 0.709 | 0.574 / 0.646 / 0.696 | 0.646 / 0.730 / 0.802 |
| Swin-T · positives | 0.633 / 0.705 / 0.768 | 0.629 / 0.700 / 0.764 | 0.633 / 0.713 / 0.755 |
| Swin-T · positives · 600 ep | — | 0.549 / 0.612 / 0.658 | 0.620 / 0.700 / 0.759 |
| ViT-S · full | 0.532 / 0.671 / 0.759 | 0.578 / 0.633 / 0.709 | 0.515 / 0.599 / 0.700 |
| ViT-S · 4k | 0.523 / 0.620 / 0.650 | 0.498 / 0.553 / 0.591 | 0.582 / 0.654 / 0.722 |
| ViT-S · positives | 0.494 / 0.582 / 0.671 | 0.489 / 0.591 / 0.675 | 0.553 / 0.654 / 0.755 |
| ViT-B · positives | — | 0.489 / 0.591 / 0.688 | 0.561 / 0.667 / 0.747 |
| *Faster R-CNN + ResNet-50 FPN (single view)* | *0.747 / 0.810 / 0.869* | | |
| *Faster R-CNN + Swin-T FPN (single view)* | *0.781 / 0.834 / 0.878* | | |
| *TransReg + Swin-T (dual view)* | *0.797 / 0.852 / 0.895* | | |
