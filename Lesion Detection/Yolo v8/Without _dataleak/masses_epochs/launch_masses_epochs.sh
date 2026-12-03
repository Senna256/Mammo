#!/usr/bin/env bash
# masses_epochs: retrain the masses models saving the weights every epoch (every 5 for the
# 600-epoch run), then evaluate every saved epoch on VAL (eval_val_epochs.py).
#   GPU0 (A40): Swin-T full, 4k, positives, positives 600 epochs
#   GPU1 (A30): ViT-S full, 4k, positives, ViT-B positives
# First a sequential read of the TRAIN+VAL DICOMs into the page cache (the RAID is slow with
# random reads), then one tmux queue per GPU. Logs: train_*.log next to each script and
# val_epochs.log in each outputs/.
# Usage: ./launch_masses_epochs.sh
cd "$(dirname "$(readlink -f "$0")")"    # work from masses_epochs/
# HERE = masses_epochs/, M = masses/ (where the eval scripts of the first run live)
HERE="$PWD"; M="$(cd ../masses && pwd)"; PY=/home/enric/Mammo/mammo_env/bin/python

run() {  # $1 = training script, $2 = eval script (data + model definition for the VAL evaluation)
  local dir name; dir="$(dirname "$1")"; name="$(basename "$1" .py)"
  echo "[$(date '+%d/%m %H:%M')] TRAIN $1"
  # Train from the script's own folder (its outputs/ are relative to it); skip VAL if training fails.
  (cd "$dir" && "$PY" "$name.py" --train > "$name.log" 2>&1) || { echo "FAILED training $1"; return; }
  echo "[$(date '+%d/%m %H:%M')] VAL epochs $1"
  "$PY" eval_val_epochs.py "$2" "$dir" > "$dir/outputs/val_epochs.log" 2>&1 || echo "FAILED VAL $1"
  tail -2 "$dir/outputs/val_epochs.log"   # the two lines with the epoch each rule picks
}
# One queue per GPU, runs one after the other (one job per GPU).
queue_swin() {
  run "swin/Train/full_dataset/train_full_swin_masses.py" "$M/swin/Test/full_dataset/eval_full_swin_masses.py"
  run "swin/Train/4k images/train_4k_swin_masses.py" "$M/swin/Test/4k images/eval_4k_swin_masses.py"
  run "swin/Train/positives/train_swin_positives_masses.py" "$M/swin/Test/positives/eval_swin_positives_masses.py"
  run "swin/Train/positives_600ep/train_swin_positives_600ep_masses.py" "$M/swin/Test/positives/eval_swin_positives_masses.py"
  echo "[$(date '+%d/%m %H:%M')] QUEUE DONE"
}
queue_vit() {
  run "vit/Train/full_dataset/train_full_vit_masses.py" "$M/vit/Test/full_dataset/eval_full_vit_masses.py"
  run "vit/Train/4k images/train_4k_vit_masses.py" "$M/vit/Test/4k images/eval_4k_vit_masses.py"
  run "vit/Train/positives/train_vit_positives_masses.py" "$M/vit/Test/positives/eval_vit_positives_masses.py"
  run "vit_base/Train/positives/train_vit_base_positives_masses.py" "$HERE/vit_base/Test/positives/eval_vit_base_positives_masses.py"
  echo "[$(date '+%d/%m %H:%M')] QUEUE DONE"
}
prewarm() {  # TRAIN+VAL DICOMs (the official "training" split) read sequentially once
  echo "[$(date '+%d/%m %H:%M')] prewarm start"
  # Python prints the path of every TRAIN+VAL DICOM once; cat reads them all and discards the bytes,
  # which leaves them in the Linux page cache so training does not wait on the disk.
  "$PY" -c "
import csv
seen = set()
for r in csv.DictReader(open('/home/enric/Datasets/Original/vindr/finding_annotations.csv')):
    if r['split'].strip().lower() == 'training' and (r['study_id'], r['image_id']) not in seen:
        seen.add((r['study_id'], r['image_id']))
        print(f\"/home/enric/Datasets/Original/vindr/images/{r['study_id']}/{r['image_id']}.dicom\")
" | xargs -d '\n' cat > /dev/null
  echo "[$(date '+%d/%m %H:%M')] prewarm done"
}

case "$1" in
  __lib) return 0 2>/dev/null || exit 0 ;;  # sourced by the tmux sessions: only define the functions
  *)
    # Three tmux sessions: prewarm, then each GPU queue waits until prewarm has finished.
    mkdir -p logs
    tmux new-session -d -s masses_epochs_prewarm "bash -c 'source ./launch_masses_epochs.sh __lib; prewarm' > logs/prewarm.log 2>&1"
    tmux new-session -d -s masses_epochs_gpu0 "while tmux has-session -t masses_epochs_prewarm 2>/dev/null; do sleep 30; done; CUDA_VISIBLE_DEVICES=0 bash -c 'source ./launch_masses_epochs.sh __lib; queue_swin' > logs/gpu0.log 2>&1"
    tmux new-session -d -s masses_epochs_gpu1 "while tmux has-session -t masses_epochs_prewarm 2>/dev/null; do sleep 30; done; CUDA_VISIBLE_DEVICES=1 bash -c 'source ./launch_masses_epochs.sh __lib; queue_vit' > logs/gpu1.log 2>&1"
    tmux ls ;;
esac
