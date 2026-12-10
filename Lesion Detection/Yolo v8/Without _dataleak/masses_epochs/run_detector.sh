#!/usr/bin/env bash
# Step 2 (other detectors): train one masses_epochs model (weights saved every epoch), then evaluate every
# epoch on VAL with eval_val_epochs.py, and send one generic ntfy notification (topic from the gitignored
# notify_done.sh). Same flow as launch_masses_epochs.sh, one model per call. TEST is not touched.
# Usage (in tmux, one GPU each):
#   CUDA_VISIBLE_DEVICES=0 ./run_detector.sh yolo12/Train/positives/train_yolo12_positives_masses.py yolo12/Test/positives/eval_yolo12_positives_masses.py
#   CUDA_VISIBLE_DEVICES=1 ./run_detector.sh swin_frcnn/Train/positives/train_swin_frcnn_positives_masses.py swin_frcnn/Test/positives/eval_swin_frcnn_positives_masses.py
cd "$(dirname "$(readlink -f "$0")")"
PY=/home/enric/Mammo/mammo_env/bin/python
TOPIC=$(grep -m1 '^TOPIC=' notify_done.sh | cut -d= -f2)
notify() { curl -sS --max-time 30 -H "Title: Mammo - $1" -H "Tags: $2" -d "masses_epochs/$(dirname "$TRAIN")" "https://ntfy.sh/$TOPIC" > /dev/null; }
TRAIN="$1"; EVAL="$2"; dir="$(dirname "$TRAIN")"; name="$(basename "$TRAIN" .py)"
echo "[$(date '+%d/%m %H:%M')] TRAIN $TRAIN"
(cd "$dir" && "$PY" "$name.py" --train > "$name.log" 2>&1) || { echo "FAILED training"; notify "$name entrenament amb errors" warning; exit 1; }
echo "[$(date '+%d/%m %H:%M')] VAL epochs $TRAIN"
"$PY" eval_val_epochs.py "$EVAL" "$dir" > "$dir/outputs/val_epochs.log" 2>&1 || { echo "FAILED VAL"; notify "$name VAL amb errors" warning; exit 1; }
tail -2 "$dir/outputs/val_epochs.log"
echo "[$(date '+%d/%m %H:%M')] ALL DONE"
notify "$name acabat" white_check_mark
