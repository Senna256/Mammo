#!/usr/bin/env bash
# Swin-T + FPN + YOLOv8, 4k then full, on GPU1: train + VAL of every epoch (run_detector.sh, with its
# notification), then the TEST evaluation of best.pt (lowest VAL loss). positives runs separately on GPU0.
cd "$(dirname "$(readlink -f "$0")")"
PY=/home/enric/Mammo/mammo_env/bin/python
for r in "4k images|4k" "full_dataset|full"; do
  folder="${r%%|*}"; short="${r##*|}"
  train="swin_fpn_yolo/Train/$folder/train_${short}_swin_fpn_yolo_masses.py"
  eval="swin_fpn_yolo/Test/$folder/eval_${short}_swin_fpn_yolo_masses.py"
  CUDA_VISIBLE_DEVICES=1 ./run_detector.sh "$train" "$eval" || continue
  echo "[$(date '+%d/%m %H:%M')] TEST $eval"
  (cd "swin_fpn_yolo/Test/$folder" && CUDA_VISIBLE_DEVICES=1 "$PY" "eval_${short}_swin_fpn_yolo_masses.py") || echo "FAILED TEST $short"
  echo "[$(date '+%d/%m %H:%M')] TEST DONE $short"
done
echo "[$(date '+%d/%m %H:%M')] GPU1 SEQUENCE DONE"
