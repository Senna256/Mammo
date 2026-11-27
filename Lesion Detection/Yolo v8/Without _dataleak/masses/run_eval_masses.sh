#!/bin/bash
# Masses-only experiment (logs in Test/outputs/logs_eval/): wait for the 6 trainings (masses_*_gpu* tmux sessions), evaluate the 6 models
# (Swin on GPU0, ViT on GPU1) and run the comparisons. Same pipeline as Test/outputs/logs_eval/run_eval_all.sh.
ROOT="/home/enric/Mammo/Lesion Detection/Yolo v8/Without _dataleak/masses"
PY=/home/enric/Mammo/mammo_env/bin/python
LOG="$ROOT/Test/outputs/logs_eval"
while tmux ls 2>/dev/null | grep -qE "^masses_.*_gpu[01]:"; do sleep 120; done
cd "$ROOT"
run() { echo "[$(date +%H:%M)] $2"; "${@:3}" > "$LOG/$1.log" 2>&1 || echo "[$(date +%H:%M)] FAILED $2 (see $LOG/$1.log)"; }

( for s in "swin/Test/full_dataset/eval_full_swin_masses.py" "swin/Test/4k images/eval_4k_swin_masses.py" "swin/Test/positives/eval_swin_positives_masses.py"; do
    run "$(basename "$s" .py)" "$s (GPU0)" env CUDA_VISIBLE_DEVICES=0 $PY "$s"; done ) &
( for s in "vit/Test/full_dataset/eval_full_vit_masses.py" "vit/Test/4k images/eval_4k_vit_masses.py" "vit/Test/positives/eval_vit_positives_masses.py"; do
    run "$(basename "$s" .py)" "$s (GPU1)" env CUDA_VISIBLE_DEVICES=1 $PY "$s"; done ) &
wait

cd "$ROOT/Test"
run compare_all "compare_all.py" $PY compare_all.py
cd "$ROOT/Test/outputs/comparison"
run froc "froc.py" $PY froc.py
run bootstrap "bootstrap_ci.py" $PY bootstrap_ci.py
run pairs "visualize_pairs.py (positives)" $PY visualize_pairs.py --n 5
run pairs_negatives "visualize_pairs.py (negatives)" $PY visualize_pairs.py --n 5 --negatives --output-dir pairs_negatives
echo "[$(date +%H:%M)] ALL DONE"
touch "$LOG/all.done"
