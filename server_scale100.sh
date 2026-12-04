#!/usr/bin/env bash
# Host-side control of the existing Docker; execute on astra.
set -euo pipefail
ENVFILE=${1:?deployment env file}
ACTION=${2:?inventory audit smoke start resume status tail analyze archive}
shift 2
source "$ENVFILE"
PY=/opt/venv/bin/python
ENV=(-e "CODE_COMMIT=$CODE_COMMIT" -e "DELIVERY_SHA256=$DELIVERY_SHA256"
     -e "PYTHONPATH=$SCALE_CODE:$SCALE_CODE/forecasting_task" -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2)
if [[ "$ACTION" == status ]]; then
  docker exec "${ENV[@]}" -w "$SCALE_CODE" "$SCALE_CTR" "$PY" run_scale100.py status --output "$SCALE_OUT"
  exit
fi
if [[ "$ACTION" == tail ]]; then
  docker exec "$SCALE_CTR" bash -c 'f=$(ls -1t "$1"/logs/queue_*.log 2>/dev/null | head -n 1); test -n "$f"; exec tail -n 80 -F "$f"' _ "$SCALE_OUT"
  exit
fi
if ! PROCESSES=$(docker top "$SCALE_CTR" -eo pid,args); then
  echo 'Process inspection failed; nothing started'; exit 1
fi
printf '%s\n' "$PROCESSES"
if grep -E 'run_.*[.](py|sh)|forecasting_task[.]run|mean_router_experiment[.]py|router_budget[.]py|scale100[.](full_worker|q1_worker|router_ops)' <<< "$PROCESSES"; then
  echo 'FinTexTS process already active; nothing started'; exit 1
else
  status=$?
  [[ "$status" == 1 ]] || { echo 'Process filtering failed'; exit "$status"; }
fi
docker exec "$SCALE_CTR" mkdir -p "$SCALE_OUT/logs"
STAMP=$(date -u +%Y%m%dT%H%M%S%N)_$$
if [[ "$ACTION" == start || "$ACTION" == resume ]]; then
  docker exec "$SCALE_CTR" test -f "$SCALE_OUT/smoke/completed.json"
  LOG="$SCALE_OUT/logs/queue_$STAMP.log"
  docker exec -d "${ENV[@]}" -w "$SCALE_CODE" "$SCALE_CTR" bash -c '
    set -euo pipefail; set -o noclobber
    output=$1; log=$2; shift 2
    exec /opt/venv/bin/python -u run_scale100.py queue --output "$output" --resume "$@" >"$log" 2>&1
  ' _ "$SCALE_OUT" "$LOG" "$@"
  printf 'DETACHED_QUEUE_STARTED log=%s\n' "$LOG"
else
  case "$ACTION" in inventory|audit|smoke|analyze|archive|train-full|train-q1|cache|train-router|prepare-missing) ;; *) echo 'Unknown action'; exit 1;; esac
  LOG="$SCALE_OUT/logs/${ACTION}_$STAMP.log"
  printf 'FOREGROUND log=%s\n' "$LOG"
  if docker exec "${ENV[@]}" -w "$SCALE_CODE" "$SCALE_CTR" bash -c '
    set -euo pipefail; set -o noclobber
    output=$1; log=$2; action=$3; shift 3
    exec /opt/venv/bin/python -u run_scale100.py "$action" --output "$output" --resume "$@" >"$log" 2>&1
  ' _ "$SCALE_OUT" "$LOG" "$ACTION" "$@"; then
    docker exec "$SCALE_CTR" tail -n 40 "$LOG"
  else
    docker exec "$SCALE_CTR" tail -n 80 "$LOG"
    echo "STOP: send this log: $LOG"; exit 1
  fi
fi
