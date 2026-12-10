#!/usr/bin/env bash
# Controlled comparison of the preprocessing review (resolution): train Swin-T positives with fullres_bgfix
# (same recipe as masses_epochs/swin/Train/positives, weights saved every epoch), then evaluate every
# epoch on VAL with masses_epochs/eval_val_epochs.py. Reference: masses_epochs/swin/Train/positives/outputs/val_epochs.csv
# At the end, one generic ntfy notification (topic read from the gitignored masses_epochs/notify_done.sh).
# Usage (in tmux, one GPU): CUDA_VISIBLE_DEVICES=0 ./run_resolution.sh
cd "$(dirname "$(readlink -f "$0")")"
PY=/home/enric/Mammo/mammo_env/bin/python
EPOCHS_DIR=../../../../masses_epochs
TOPIC=$(grep -m1 '^TOPIC=' "$EPOCHS_DIR/notify_done.sh" | cut -d= -f2)
notify() { curl -sS --max-time 30 -H "Title: Mammo - $1" -H "Tags: $2" -d "Concept tests/Preprocessing/resolution_runs/fullres_bgfix" "https://ntfy.sh/$TOPIC" > /dev/null; }

echo "[$(date '+%d/%m %H:%M')] TRAIN"
"$PY" train_swin_positives_masses_fullres_bgfix.py --train > train_swin_positives_masses_fullres_bgfix.log 2>&1 \
  || { echo "FAILED training"; notify "fullres_bgfix entrenament amb errors" warning; exit 1; }
echo "[$(date '+%d/%m %H:%M')] VAL epochs"
"$PY" "$EPOCHS_DIR/eval_val_epochs.py" eval_swin_positives_masses_fullres_bgfix.py . > outputs/val_epochs.log 2>&1 \
  || { echo "FAILED VAL"; notify "fullres_bgfix VAL amb errors" warning; exit 1; }
tail -2 outputs/val_epochs.log
echo "[$(date '+%d/%m %H:%M')] ALL DONE"
notify "fullres_bgfix acabat" white_check_mark
