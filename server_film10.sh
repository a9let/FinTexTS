#!/usr/bin/env bash
# One branch in the existing container. Read-only reports may run during training.
set -euo pipefail
ENVFILE=${1:?env file from deployment}
ACTION=${2:?plan preflight audit smoke queue status analyze tail}
GPU=${3:-0}
if (( $# >= 3 )); then shift 3; else shift 2; fi
source "$ENVFILE"
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo 'Choose one physical GPU id'; exit 1; }
ENV=(-e "CODE_COMMIT=$CODE_COMMIT" -e "CUDA_VISIBLE_DEVICES=$GPU" -e CUDA_DEVICE_ORDER=PCI_BUS_ID
     -e "PYTHONPATH=$FILM10_CODE:$FILM10_CODE/forecasting_task" -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2
     -e "FINTEXTS_COHORT_FILE=$FILM10_CODE/film10/cohort.json")
if [[ -n "${FILM10_PACKAGE_SHA256:-}" ]]; then ENV+=(-e "FILM10_PACKAGE_SHA256=$FILM10_PACKAGE_SHA256"); fi
if [[ "$ACTION" == tail ]]; then
  docker exec "$FILM10_CTR" bash -c 'f=$(ls -1t "$1"/logs/queue_"$2"_*.log 2>/dev/null | head -n1); test -n "$f"; exec tail -n80 -F "$f"' _ "$FILM10_RESULTS" "$FILM10_SERIES"
  exit
fi
case "$ACTION" in plan|preflight|audit|smoke|queue|status|analyze|check-imports) ;; *) echo 'Unknown action'; exit 1;; esac
if [[ "$ACTION" == plan || "$ACTION" == status || "$ACTION" == analyze || "$ACTION" == check-imports ]]; then
  docker exec "${ENV[@]}" -w "$FILM10_CODE" "$FILM10_CTR" /opt/venv/bin/python -u run_film10.py "$ACTION" --results "$FILM10_RESULTS" --data "$FILM10_DATA" "$@"
  exit
fi
docker exec "$FILM10_CTR" mkdir -p "$FILM10_RESULTS/logs"
LOG="$FILM10_RESULTS/logs/${ACTION}_${FILM10_SERIES}_$(date -u +%Y%m%dT%H%M%S%N)_$$.log"
echo "FOREGROUND $ACTION $FILM10_SERIES gpu=$GPU LOG=$LOG"
if docker exec "${ENV[@]}" -w "$FILM10_CODE" "$FILM10_CTR" bash -c '
  set -euo pipefail; set -o noclobber
  action=$1; results=$2; data=$3; gpu=$4; log=$5; shift 5
  exec /opt/venv/bin/python -u run_film10.py "$action" --results "$results" --data "$data" --gpu-label "$gpu" --resume "$@" >"$log" 2>&1
' _ "$ACTION" "$FILM10_RESULTS" "$FILM10_DATA" "$GPU" "$LOG" "$@"; then
  docker exec "$FILM10_CTR" tail -n40 "$LOG"
else
  docker exec "$FILM10_CTR" tail -n80 "$LOG"
  echo "STOP $ACTION: inspect $LOG"; exit 1
fi
