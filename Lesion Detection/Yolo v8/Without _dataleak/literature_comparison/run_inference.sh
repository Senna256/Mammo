#!/usr/bin/env bash
# Runs infer_literature.py for the 12 models (6 lesions + 6 masses): Swin on GPU0, ViT on GPU1.
# Usage: ./run_inference.sh   (creates two tmux sessions, lit_swin_gpu0 and lit_vit_gpu1)
cd "$(dirname "$0")"                     # work from literature_comparison/
PY=/home/enric/Mammo/mammo_env/bin/python
R="$(cd .. && pwd)"                      # Without _dataleak/, where the eval scripts live
mkdir -p outputs/logs
queue() {  # $1 = model (swin|vit). Runs its 6 models one after the other on the same GPU.
  for regime in "full_dataset" "4k images" "positives"; do
    for set in lesions masses; do
      if [ "$set" = lesions ]; then dir="$R/$1/Test/$regime"; else dir="$R/masses/$1/Test/$regime"; fi
      script=$(ls "$dir"/eval_*.py)        # the single eval script of that folder
      echo "[$(date +%H:%M)] $set $script"
      "$PY" infer_literature.py "$script" "$set" || echo "FAILED: $set $script"   # a failure does not stop the queue
    done
  done
  echo "[$(date +%H:%M)] QUEUE DONE"
}
export -f queue; export PY R             # make queue and the paths visible inside tmux
# Two tmux sessions, one per GPU. INNER=1 marks the inner shell (kept from the first version).
if [ -z "$INNER" ]; then
  tmux new-session -d -s lit_swin_gpu0 "INNER=1 CUDA_VISIBLE_DEVICES=0 bash -c 'queue swin' 2>&1 | tee outputs/logs/swin.log"
  tmux new-session -d -s lit_vit_gpu1  "INNER=1 CUDA_VISIBLE_DEVICES=1 bash -c 'queue vit'  2>&1 | tee outputs/logs/vit.log"
fi
