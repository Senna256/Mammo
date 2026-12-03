#!/usr/bin/env bash
# Waits for each masses_epochs training queue to finish, then evaluates on TEST the epochs chosen
# by each criterion (eval_test_selected.py) on the GPU that queue used, and redraws the VAL curves.
# One job per GPU: the ViT runs go to GPU1 after masses_epochs_gpu1 ends, the Swin runs to GPU0
# after masses_epochs_gpu0 ends. Log: logs/test_selected.log
cd "$(dirname "$(readlink -f "$0")")"    # work from masses_epochs/
PY=/home/enric/Mammo/mammo_env/bin/python
wait_for() {  # $1 = tmux session; returns when it no longer exists (checked every minute)
 while tmux has-session -t "$1" 2>/dev/null; do sleep 60; done; }
echo "[$(date '+%d/%m %H:%M')] waiting for masses_epochs_gpu1"
wait_for masses_epochs_gpu1
echo "[$(date '+%d/%m %H:%M')] TEST, ViT runs on cuda:1"
"$PY" eval_test_selected.py --device cuda:1 --runs vit_full vit_4k vit_positives vit_base_positives || echo "FAILED ViT runs"
"$PY" plot_val_epochs.py                 # redraw the curves with the runs finished so far
# GPU1 queue (ViT) usually ends first; then wait for the Swin queue on GPU0.
echo "[$(date '+%d/%m %H:%M')] waiting for masses_epochs_gpu0"
wait_for masses_epochs_gpu0
echo "[$(date '+%d/%m %H:%M')] TEST, Swin runs on cuda:0"
"$PY" eval_test_selected.py --device cuda:0 --runs swin_full swin_4k swin_positives swin_positives_600ep || echo "FAILED Swin runs"
"$PY" plot_val_epochs.py
echo "[$(date '+%d/%m %H:%M')] ALL DONE"
