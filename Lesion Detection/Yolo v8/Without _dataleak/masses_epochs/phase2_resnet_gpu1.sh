#!/usr/bin/env bash
# Standard Faster R-CNN (resnet_frcnn: torchvision ResNet-50 + FPN + Faster R-CNN, COCO) on the A30, added
# 2026-12-11 after the step 2 list was fixed. It waits until the phase2_queue.sh worker of GPU 1 has no jobs left
# (after ViT-S + Faster R-CNN full), then runs positives, 4k and full one at a time with run_detector.sh.
# A separate script, because a running bash script must not be edited. Run in tmux: ./phase2_resnet_gpu1.sh
cd "$(dirname "$(readlink -f "$0")")"
export CUDA_VISIBLE_DEVICES=1
log() { echo "[$(date '+%d/%m %H:%M')] GPU1 $*"; }
log "waiting for the GPU1 queue worker (phase2_gpu1) to finish"
until grep -q "GPU1 no jobs left" logs/phase2_gpu1.log 2>/dev/null; do sleep 120; done
for f in "positives|resnet_frcnn_positives_masses|resnet_frcnn_positives_masses" \
         "4k images|4k_resnet_frcnn_masses|4k_resnet_frcnn_masses" \
         "full_dataset|full_resnet_frcnn_masses|full_resnet_frcnn_masses"; do
  r="${f%%|*}"; n="$(echo "$f" | cut -d'|' -f2)"
  log "START resnet_frcnn/Train/$r/train_$n.py"
  ./run_detector.sh "resnet_frcnn/Train/$r/train_$n.py" "resnet_frcnn/Test/$r/eval_$n.py"
  log "END resnet_frcnn/Train/$r/train_$n.py (exit $?)"
done
log "no jobs left"
