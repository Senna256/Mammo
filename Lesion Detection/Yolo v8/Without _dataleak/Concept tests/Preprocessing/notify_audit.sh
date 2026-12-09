#!/usr/bin/env bash
# Waits for the prep_audit tmux session to end, builds the summary and sends one generic ntfy
# notification (no data or results). The topic is read from masses_epochs/notify_done.sh, which is
# gitignored, so this file holds no private topic.
cd "$(dirname "$(readlink -f "$0")")"
TOPIC=$(grep -m1 '^TOPIC=' ../../masses_epochs/notify_done.sh | cut -d= -f2)
while tmux has-session -t prep_audit 2>/dev/null; do sleep 30; done
if grep -q "Saved" audit.log && ! grep -q "Traceback" audit.log; then
  /home/enric/Mammo/mammo_env/bin/python "$1" > outputs/summary.txt 2>&1
  curl -sS --max-time 30 -H "Title: Mammo - auditoria preproces acabada" -H "Tags: white_check_mark" \
       -d "Resultats a Concept tests/Preprocessing/outputs" "https://ntfy.sh/$TOPIC" > /dev/null
else
  curl -sS --max-time 30 -H "Title: Mammo - auditoria preproces amb errors" -H "Tags: warning" \
       -d "Mira audit.log" "https://ntfy.sh/$TOPIC" > /dev/null
fi
