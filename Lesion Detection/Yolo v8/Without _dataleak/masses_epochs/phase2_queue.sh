#!/usr/bin/env bash
# Step 2 queue: one worker per GPU (run each in its own tmux session).
#   1. waits until both resolution runs (fullres, fullres_bgfix) have finished (ALL DONE or FAILED);
#   2. the first worker applies decide_preprocess.py and generates the scripts with make_phase2.py;
#   3. each worker takes the next job of the shared list that it can run, and runs it with run_detector.sh.
# YOLO12-L needs ~30 GB (measured, batch 8 + AMP): only the A40 (GPU 0) takes it.
# Usage: ./phase2_queue.sh 0    (A40)        ./phase2_queue.sh 1    (A30)
cd "$(dirname "$(readlink -f "$0")")"
GPU="$1"
PY=/home/enric/Mammo/mammo_env/bin/python
RES="../Concept tests/Preprocessing/resolution_runs"
STATE=outputs/phase2
mkdir -p "$STATE"
log() { echo "[$(date '+%d/%m %H:%M')] GPU$GPU $*"; }

# Order: every positives run first, then 4k, then full.
JOBS=(
  "yolo12l|positives" "swin_frcnn|positives" "vit_frcnn|positives"
  "yolo12l|4k images" "swin_frcnn|4k images" "vit_frcnn|4k images"
  "yolo12l|full_dataset" "swin_frcnn|full_dataset" "vit_frcnn|full_dataset"
)
scripts() {  # model folder -> train and eval script paths
  local m="$1" f="$2" r
  case "$f" in positives) r="${m}_positives_masses" ;; "4k images") r="4k_${m}_masses" ;; full_dataset) r="full_${m}_masses" ;; esac
  case "$f" in positives) TRAIN="$m/Train/$f/train_${m}_positives_masses.py"; EVAL="$m/Test/$f/eval_${m}_positives_masses.py" ;;
               *) TRAIN="$m/Train/$f/train_${r}.py"; EVAL="$m/Test/$f/eval_${r}.py" ;; esac
}

# 1. wait for the resolution runs
log "waiting for fullres and fullres_bgfix"
until grep -qE "ALL DONE|FAILED" "$RES/fullres/run_resolution.log" 2>/dev/null && \
      grep -qE "ALL DONE|FAILED" "$RES/fullres_bgfix/run_resolution.log" 2>/dev/null; do sleep 120; done

# 2. decide the preprocessing and generate the scripts (once)
(
  flock 9
  if [ ! -f "$STATE/generated" ]; then
    log "deciding the preprocessing"
    "$PY" decide_preprocess.py || { log "decide_preprocess.py FAILED"; exit 1; }
    choice=$(head -1 outputs/phase2_preprocess.txt)
    "$PY" make_phase2.py --preprocess "$choice" > "$STATE/generated_files.txt" || { log "make_phase2.py FAILED"; exit 1; }
    echo "$choice" > "$STATE/generated"
    log "scripts generated with preprocessing: $choice"
  fi
) 9> "$STATE/lock" || exit 1

# 3. take jobs from the shared list
while true; do
  job=""
  {
    flock 9
    for j in "${JOBS[@]}"; do
      key="${j//[ |]/_}"
      [ -e "$STATE/$key" ] && continue                      # already taken
      [ "$GPU" != "0" ] && [ "${j%%|*}" = "yolo12l" ] && continue  # YOLO12-L only fits the A40
      echo "GPU$GPU $(date '+%d/%m %H:%M')" > "$STATE/$key"; job="$j"; break
    done
  } 9> "$STATE/lock"
  [ -z "$job" ] && { log "no jobs left"; break; }
  scripts "${job%%|*}" "${job#*|}"
  log "START $TRAIN"
  CUDA_VISIBLE_DEVICES="$GPU" ./run_detector.sh "$TRAIN" "$EVAL"
  log "END $TRAIN (exit $?)"
done
