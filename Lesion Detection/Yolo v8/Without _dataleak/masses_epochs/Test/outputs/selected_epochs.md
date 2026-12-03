# Masses: TEST results of the epoch chosen by each criterion

| Model | Criterion | Epoch | TPR @0.5 / 1 / 2 FPPI | TPR@1FPPI (95 % CI) | TPR@1FPPI IoU 0.5 | AP@0.3 |
|---|---|---|---|---|---|---|
| Swin-T · full | loss | 17 | 0.494 / 0.578 / 0.667 | 0.578 (0.500-0.656) | 0.519 | 0.220 |
| Swin-T · full | tpr | 13 | 0.591 / 0.646 / 0.692 | 0.646 (0.572-0.727) | 0.578 | 0.218 |
| Swin-T · full | tpr3 | 13 | 0.591 / 0.646 / 0.692 | 0.646 (0.572-0.727) | 0.578 | 0.218 |
| Swin-T · full | first run (masses/) | 13 | 0.574 / 0.637 / 0.700 | 0.637 (0.565-0.713) | 0.595 | 0.237 |
| Swin-T · 4k | loss | 60 | 0.536 / 0.603 / 0.658 | 0.603 (0.525-0.677) | 0.544 | 0.275 |
| Swin-T · 4k | tpr | 12 | 0.620 / 0.667 / 0.747 | 0.667 (0.597-0.737) | 0.612 | 0.246 |
| Swin-T · 4k | tpr3 | 12 | 0.620 / 0.667 / 0.747 | 0.667 (0.597-0.737) | 0.612 | 0.246 |
| Swin-T · 4k | first run (masses/) | 57 | 0.557 / 0.616 / 0.692 | 0.616 (0.538-0.689) | 0.557 | 0.282 |
| Swin-T · positives | loss | 96 | 0.612 / 0.684 / 0.738 | 0.684 (0.617-0.749) | 0.620 | 0.191 |
| Swin-T · positives | tpr | 43 | 0.654 / 0.717 / 0.764 | 0.717 (0.655-0.781) | 0.662 | 0.191 |
| Swin-T · positives | tpr3 | 74 | 0.620 / 0.684 / 0.738 | 0.684 (0.620-0.747) | 0.620 | 0.182 |
| Swin-T · positives | first run (masses/) | 91 | 0.620 / 0.675 / 0.743 | 0.675 (0.606-0.744) | 0.608 | 0.168 |
| Swin-T · positives · 600 ep | loss | 342 | 0.540 / 0.578 / 0.637 | 0.578 (0.505-0.649) | 0.523 | 0.214 |
| Swin-T · positives · 600 ep | tpr | 75 | 0.629 / 0.675 / 0.734 | 0.675 (0.607-0.743) | 0.599 | 0.175 |
| Swin-T · positives · 600 ep | tpr3 | 70 | 0.616 / 0.675 / 0.734 | 0.675 (0.602-0.744) | 0.624 | 0.205 |
| ViT-S · full | loss | 18 | 0.481 / 0.578 / 0.624 | 0.578 (0.502-0.647) | 0.532 | 0.180 |
| ViT-S · full | tpr | 10 | 0.460 / 0.540 / 0.608 | 0.540 (0.465-0.617) | 0.481 | 0.140 |
| ViT-S · full | tpr3 | 10 | 0.460 / 0.540 / 0.608 | 0.540 (0.465-0.617) | 0.481 | 0.140 |
| ViT-S · full | first run (masses/) | 11 | 0.477 / 0.574 / 0.688 | 0.574 (0.502-0.644) | 0.502 | 0.192 |
| ViT-S · 4k | loss | 68 | 0.477 / 0.523 / 0.586 | 0.523 (0.451-0.594) | 0.443 | 0.225 |
| ViT-S · 4k | tpr | 9 | 0.502 / 0.599 / 0.654 | 0.599 (0.523-0.678) | 0.536 | 0.185 |
| ViT-S · 4k | tpr3 | 9 | 0.502 / 0.599 / 0.654 | 0.599 (0.523-0.678) | 0.536 | 0.185 |
| ViT-S · 4k | first run (masses/) | 67 | 0.460 / 0.553 / 0.608 | 0.553 (0.477-0.623) | 0.477 | 0.215 |
| ViT-S · positives | loss | 97 | 0.464 / 0.561 / 0.650 | 0.561 (0.492-0.635) | 0.456 | 0.157 |
| ViT-S · positives | tpr | 7 | 0.498 / 0.586 / 0.684 | 0.586 (0.519-0.660) | 0.544 | 0.099 |
| ViT-S · positives | tpr3 | 7 | 0.498 / 0.586 / 0.684 | 0.586 (0.519-0.660) | 0.544 | 0.099 |
| ViT-S · positives | first run (masses/) | 96 | 0.464 / 0.544 / 0.637 | 0.544 (0.475-0.622) | 0.456 | 0.168 |
| ViT-B · positives | loss | 97 | 0.460 / 0.549 / 0.641 | 0.549 (0.470-0.621) | 0.447 | 0.205 |
| ViT-B · positives | tpr | 7 | 0.426 / 0.532 / 0.646 | 0.532 (0.466-0.602) | 0.477 | 0.053 |
| ViT-B · positives | tpr3 | 8 | 0.489 / 0.599 / 0.662 | 0.599 (0.525-0.677) | 0.536 | 0.125 |

## Paired differences (TPR@1FPPI, IoU 0.3)

| Model | minus | delta (95 % CI) | p |
|---|---|---|---|
| swin_full/tpr | swin_full/loss | +0.068 (+0.020 to +0.122) | 0.009 |
| swin_4k/tpr | swin_4k/loss | +0.063 (+0.005 to +0.126) | 0.038 |
| swin_positives/tpr | swin_positives/loss | +0.034 (+0.005 to +0.066) | 0.023 |
| swin_positives_600ep/tpr | swin_positives_600ep/loss | +0.097 (+0.049 to +0.147) | 0.000 |
| vit_full/tpr | vit_full/loss | -0.038 (-0.084 to +0.018) | 0.261 |
| vit_4k/tpr | vit_4k/loss | +0.076 (+0.023 to +0.132) | 0.005 |
| vit_positives/tpr | vit_positives/loss | +0.025 (-0.029 to +0.091) | 0.362 |
| vit_base_positives/tpr | vit_base_positives/loss | -0.017 (-0.086 to +0.059) | 0.748 |
| swin_full/tpr3 | swin_full/loss | +0.068 (+0.020 to +0.122) | 0.009 |
| swin_4k/tpr3 | swin_4k/loss | +0.063 (+0.005 to +0.126) | 0.038 |
| swin_positives/tpr3 | swin_positives/loss | +0.000 (-0.016 to +0.017) | 1.000 |
| swin_positives_600ep/tpr3 | swin_positives_600ep/loss | +0.097 (+0.047 to +0.148) | 0.000 |
| vit_full/tpr3 | vit_full/loss | -0.038 (-0.084 to +0.018) | 0.261 |
| vit_4k/tpr3 | vit_4k/loss | +0.076 (+0.023 to +0.132) | 0.005 |
| vit_positives/tpr3 | vit_positives/loss | +0.025 (-0.029 to +0.091) | 0.362 |
| vit_base_positives/tpr3 | vit_base_positives/loss | +0.051 (+0.000 to +0.105) | 0.057 |
| swin_full/loss | swin_full/first_run | -0.059 (-0.116 to -0.004) | 0.047 |
| swin_4k/loss | swin_4k/first_run | -0.013 (-0.049 to +0.023) | 0.552 |
| swin_positives/loss | swin_positives/first_run | +0.008 (-0.034 to +0.041) | 0.892 |
| vit_full/loss | vit_full/first_run | +0.004 (-0.049 to +0.056) | 1.000 |
| vit_4k/loss | vit_4k/first_run | -0.030 (-0.080 to +0.024) | 0.378 |
| vit_positives/loss | vit_positives/first_run | +0.017 (-0.029 to +0.059) | 0.570 |
