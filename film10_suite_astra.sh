#!/usr/bin/env bash
# Host orchestrator. check = preflight+audit+3 smokes; start/resume = background 570 fits.
set -euo pipefail
ACTION=${1:?check start resume run analyze tail}
BENV=${2:?baseline env}
GENV=${3:?gate env}
HENV=${4:?head env}
GPU=${5:-0}
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo 'Choose one physical GPU id'; exit 1; }
source "$BENV"
CTL="$FILM10_HOST_CODE/server_film10.sh"
LOGROOT="$HOME/film10_suite_logs"
mkdir -p "$LOGROOT"
if [[ "$ACTION" == start || "$ACTION" == resume ]]; then
  LOG="$LOGROOT/suite_gpu${GPU}_$(date -u +%Y%m%dT%H%M%S%N)_$$.log"
  nohup bash "$(realpath "$0")" run "$BENV" "$GENV" "$HENV" "$GPU" >"$LOG" 2>&1 < /dev/null &
  printf 'SUITE_STARTED PID=%s GPU=%s LOG=%s\n' "$!" "$GPU" "$LOG"
  exit
fi
if [[ "$ACTION" == tail ]]; then
  LOG=$(ls -1t "$LOGROOT"/suite_gpu"$GPU"_*.log | head -n1)
  exec tail -n80 -F "$LOG"
fi
if [[ "$ACTION" == analyze ]]; then bash "$CTL" "$BENV" analyze "$GPU"; exit; fi
if [[ "$ACTION" == check ]]; then
  for ENVFILE in "$BENV" "$GENV" "$HENV"; do
    bash "$CTL" "$ENVFILE" plan "$GPU"
    bash "$CTL" "$ENVFILE" preflight "$GPU"
    bash "$CTL" "$ENVFILE" audit "$GPU"
    bash "$CTL" "$ENVFILE" smoke "$GPU"
  done
  echo 'ALL THREE PREFLIGHT/AUDIT/SMOKE CHECKS PASSED; main training not started'
  exit
fi
[[ "$ACTION" == run ]] || { echo 'Unknown action'; exit 1; }
exec 9>"$LOGROOT/suite_gpu${GPU}.lock"
flock -n 9 || { echo 'Another FiLM10 suite holds this GPU lease'; exit 1; }
for ENVFILE in "$BENV" "$GENV" "$HENV"; do
  bash "$CTL" "$ENVFILE" queue "$GPU"
done
bash "$CTL" "$BENV" analyze "$GPU"
echo 'ALL 570 FILM10 MAIN RUNS COMPLETED'
