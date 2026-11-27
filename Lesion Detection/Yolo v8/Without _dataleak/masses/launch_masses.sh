#!/bin/bash
# Masses-only experiment: the 6 models ({Swin-T, ViT-S} x {full 10 % / 4k 30 % / positives 100 %})
# trained with Mass boxes only. Images whose only findings are not masses are excluded everywhere.
# One job per GPU; each session waits for the previous one in its queue.
ROOT="/home/enric/Mammo/Lesion Detection/Yolo v8/Without _dataleak/masses"
PY=/home/enric/Mammo/mammo_env/bin/python
launch() {  # session gpu script [session_to_wait_for]
  local session=$1 gpu=$2 script=$3 wait_for=$4
  local dir="$ROOT/$(dirname "$script")" name=$(basename "$script" .py)
  local cmd="cd \"$dir\""
  [ -n "$wait_for" ] && cmd="$cmd; while tmux has-session -t $wait_for 2>/dev/null; do sleep 60; done"
  cmd="$cmd; CUDA_VISIBLE_DEVICES=$gpu $PY $name.py --train > $name.log 2>&1"
  tmux new-session -d -s "$session" "$cmd"
}
# GPU 0 (A40): ~15 h
launch masses_swin_full_gpu0       0 "swin/Train/full_dataset/train_full_swin_masses.py"
launch masses_swin_4k_gpu0         0 "swin/Train/4k images/train_4k_swin_masses.py"          masses_swin_full_gpu0
# GPU 1 (A30): ~16 h
launch masses_vit_full_gpu1        1 "vit/Train/full_dataset/train_full_vit_masses.py"
launch masses_vit_4k_gpu1          1 "vit/Train/4k images/train_4k_vit_masses.py"            masses_vit_full_gpu1
launch masses_swin_positives_gpu1  1 "swin/Train/positives/train_swin_positives_masses.py"   masses_vit_4k_gpu1
launch masses_vit_positives_gpu1   1 "vit/Train/positives/train_vit_positives_masses.py"     masses_swin_positives_gpu1
tmux ls
