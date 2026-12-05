#!/usr/bin/env bash
# Run in the existing server Git checkout after git fetch origin. No training here.
set -euo pipefail
BASELINE_SHA=${1:?baseline full SHA}
GATE_SHA=${2:?gate full SHA}
HEAD_SHA=${3:?head full SHA}
CTR=${FILM10_CTR:-kondyurin-fintexts-compare}
DATA=/auto/datasets/kondyurin/FinTexTS/minilm_reproduction_v1/fintexts
RESULTS=/auto/datasets/kondyurin/FinTexTS/runs/film10_news_price_attention_v1
PY=/opt/venv/bin/python
REPO=$(git rev-parse --show-toplevel)
docker inspect "$CTR" >/dev/null
docker exec "$CTR" test -x "$PY"
docker exec "$CTR" test -d "$DATA"
docker inspect "$CTR" --format '{{json .Mounts}}' | docker exec -i "$CTR" "$PY" -c '
import json,os,sys
mounts=json.load(sys.stdin); out=os.path.realpath(sys.argv[1])
print("MOUNTS",json.dumps(mounts,indent=2))
assert any(m.get("RW") and (out==m["Destination"] or out.startswith(m["Destination"].rstrip("/")+"/")) for m in mounts), "Results lack a persistent writable mount"
' "$RESULTS"
docker exec "$CTR" mkdir -p "$RESULTS/logs" /workspace/variants
mkdir -p "$HOME/fintexts_variants"
COMMON=
for SERIES in baseline gate head; do
  case "$SERIES" in baseline) SHA=$BASELINE_SHA;; gate) SHA=$GATE_SHA;; head) SHA=$HEAD_SHA;; esac
  [[ "$SHA" =~ ^[a-f0-9]{40}$ ]] || { echo 'Full SHA required'; exit 1; }
  git -C "$REPO" cat-file -e "$SHA^{commit}"
  NAME="FiLM10_${SERIES}_${SHA:0:12}"
  HOST_CODE="$HOME/fintexts_variants/$NAME"
  if [[ -e "$HOST_CODE" ]]; then
    [[ "$(git -C "$HOST_CODE" rev-parse HEAD)" == "$SHA" && -z "$(git -C "$HOST_CODE" status --porcelain)" ]] || { echo "Existing worktree preserved: $HOST_CODE"; exit 1; }
  else
    git -C "$REPO" worktree add --detach "$HOST_CODE" "$SHA"
  fi
  CODE="/workspace/variants/$NAME"
  if docker exec "$CTR" test -e "$CODE"; then
    [[ "$(docker exec "$CTR" cat "$CODE/FILM10_SERVER_REVISION")" == "$SHA" ]] || { echo "Existing container code preserved: $CODE"; exit 1; }
  else
    docker exec "$CTR" mkdir "$CODE"
    docker cp "$HOST_CODE/." "$CTR:$CODE"
    printf '%s\n' "$SHA" | docker exec -i "$CTR" sh -c 'cat > "$1/FILM10_SERVER_REVISION"' _ "$CODE"
  fi
  RESOLVED=$(docker exec -e CODE_COMMIT="$SHA" -e "PYTHONPATH=$CODE:$CODE/forecasting_task" -w "$CODE" "$CTR" "$PY" -c 'from film10 import common as c; print(c.series()); c.verify_base(); print(c.implementation())')
  [[ "$RESOLVED" == "$SERIES"$'\n'"$SHA" ]] || { echo 'Code/variant mismatch'; exit 1; }
  DIGEST=$(docker exec -e "PYTHONPATH=$CODE:$CODE/forecasting_task" -w "$CODE" "$CTR" "$PY" -c 'import json,hashlib; from film10.common import computation_hashes; print(hashlib.sha256(json.dumps(computation_hashes(),sort_keys=True).encode()).hexdigest())')
  if [[ -z "$COMMON" ]]; then COMMON=$DIGEST; else [[ "$COMMON" == "$DIGEST" ]] || { echo 'Shared mathematical/training sources differ'; exit 1; }; fi
  ENVFILE="$HOME/$NAME.env"
  printf 'export FILM10_CTR=%q FILM10_CODE=%q FILM10_HOST_CODE=%q CODE_COMMIT=%q FILM10_RESULTS=%q FILM10_DATA=%q FILM10_SERIES=%q FILM10_PACKAGE_SHA256=%q\n' \
    "$CTR" "$CODE" "$HOST_CODE" "$SHA" "$RESULTS" "$DATA" "$SERIES" '' > "$ENVFILE"
  echo "DEPLOY_OK $SERIES SHA=$SHA ENV=$ENVFILE SHARED_CODE=$DIGEST"
  docker exec -e CODE_COMMIT="$SHA" -e "PYTHONPATH=$CODE:$CODE/forecasting_task" -w "$CODE" "$CTR" "$PY" run_film10.py plan
done
docker exec "$CTR" nvidia-smi
docker exec "$CTR" df -h "$DATA" "$RESULTS" /workspace/variants
echo 'No training started. Choose one free physical GPU before preflight/smoke/queue.'
