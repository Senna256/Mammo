#!/usr/bin/env bash
# YOLO12-L on the A40 after the NMS fix (2026-12-11: CONF_THRESHOLD 0 as every model, NMS on the top-K candidates
# with run_nms, identical to NMS on all candidates), one job at a time:
#   1. VAL of every saved epoch of YOLO12-L positives again (the first VAL run lost detections to the NMS time limit);
#   2. YOLO12-L 4k, 3. YOLO12-L full (train + VAL, with run_detector.sh).
# These two jobs were taken off the shared phase2_queue.sh list. Run in tmux: ./phase2_yolo12l_gpu0.sh
cd "$(dirname "$(readlink -f "$0")")"
export CUDA_VISIBLE_DEVICES=0
PY=/home/enric/Mammo/mammo_env/bin/python
TOPIC=$(grep -m1 '^TOPIC=' notify_done.sh | cut -d= -f2)
log() { echo "[$(date '+%d/%m %H:%M')] GPU0 $*"; }
D=yolo12l/Train/positives
log "VAL epochs again $D"
if "$PY" eval_val_epochs.py yolo12l/Test/positives/eval_yolo12l_positives_masses.py "$D" > "$D/outputs/val_epochs.log" 2>&1; then
  tail -2 "$D/outputs/val_epochs.log"
  curl -sS --max-time 30 -H "Title: Mammo - YOLO12-L positives VAL refet" -H "Tags: white_check_mark" -d "masses_epochs/$D" "https://ntfy.sh/$TOPIC" > /dev/null
else
  log "FAILED VAL $D"
  curl -sS --max-time 30 -H "Title: Mammo - YOLO12-L positives VAL amb errors" -H "Tags: warning" -d "masses_epochs/$D" "https://ntfy.sh/$TOPIC" > /dev/null
fi
for f in "4k images|4k_yolo12l_masses" "full_dataset|full_yolo12l_masses"; do
  r="${f%%|*}"; n="${f#*|}"
  log "START yolo12l/Train/$r/train_$n.py"
  ./run_detector.sh "yolo12l/Train/$r/train_$n.py" "yolo12l/Test/$r/eval_$n.py"
  log "END yolo12l/Train/$r/train_$n.py (exit $?)"
done
log "no jobs left"
