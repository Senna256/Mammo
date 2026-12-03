#!/usr/bin/env bash
# Literature-protocol inference (infer_literature.py) for the masses_epochs checkpoints chosen on VAL
# by the VAL loss (best.pt) and by the 3-epoch mean of VAL TPR@1FPPI (tpr3). The checkpoint of each
# run and criterion is read from masses_epochs/Test/outputs/<run>/<criterion>/meta.json.
# Swin runs on GPU0, ViT runs on GPU1 (one tmux session each). Output sets: masses_epochs_loss and
# masses_epochs_tpr3 in outputs/. Logs: outputs/logs/selected_gpu{0,1}.log
cd "$(dirname "$(readlink -f "$0")")"    # work from literature_comparison/ (path has spaces: quoted)
PY=/home/enric/Mammo/mammo_env/bin/python
ME="$(cd ../masses_epochs && pwd)"; MA="$(cd ../masses && pwd)"
# Run name -> eval script that defines its data and model. The 600-epoch run uses the same script as
# swin_positives (only the checkpoint changes); ViT-B has its own script in masses_epochs/.
declare -A EVAL=(
  [swin_full]="$MA/swin/Test/full_dataset/eval_full_swin_masses.py" [swin_4k]="$MA/swin/Test/4k images/eval_4k_swin_masses.py"
  [swin_positives]="$MA/swin/Test/positives/eval_swin_positives_masses.py" [swin_positives_600ep]="$MA/swin/Test/positives/eval_swin_positives_masses.py"
  [vit_full]="$MA/vit/Test/full_dataset/eval_full_vit_masses.py" [vit_4k]="$MA/vit/Test/4k images/eval_4k_vit_masses.py"
  [vit_positives]="$MA/vit/Test/positives/eval_vit_positives_masses.py" [vit_base_positives]="$ME/vit_base/Test/positives/eval_vit_base_positives_masses.py")
queue() {  # $1 = device, rest = runs. For each run, infer with the loss and the tpr3 checkpoint.
  local device=$1; shift
  for run in "$@"; do for crit in loss tpr3; do
    # Checkpoint chosen by eval_test_selected.py for this run and criterion.
    ckpt=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['checkpoint'])" "$ME/Test/outputs/$run/$crit/meta.json")
    echo "[$(date '+%H:%M')] $run/$crit $ckpt"
    "$PY" infer_literature.py "${EVAL[$run]}" "masses_epochs_$crit" --checkpoint "$ckpt" --name "$run" --device "$device" \
      2>&1 | grep -v "batch/s" || echo "FAILED $run/$crit"   # drop tqdm progress lines from the log
  done; done
  echo "[$(date '+%H:%M')] QUEUE DONE"
}
# No argument: open the two tmux sessions, each calling this script again with gpu0 / gpu1.
case "$1" in
  gpu0) queue cuda:0 swin_full swin_4k swin_positives swin_positives_600ep ;;
  gpu1) queue cuda:1 vit_full vit_4k vit_positives vit_base_positives ;;
  *) mkdir -p outputs/logs
     tmux new-session -d -s lit_selected_gpu0 "./run_selected_inference.sh gpu0 > outputs/logs/selected_gpu0.log 2>&1"
     tmux new-session -d -s lit_selected_gpu1 "./run_selected_inference.sh gpu1 > outputs/logs/selected_gpu1.log 2>&1"
     tmux ls ;;
esac
