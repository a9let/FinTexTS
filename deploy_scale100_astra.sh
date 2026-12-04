#!/usr/bin/env bash
# Execute on astra. No GitHub connection or host-to-container mount assumption.
set -euo pipefail
PACKAGE=$(realpath -- "${1:?archive path}")
EXPECTED=${2:?expected SHA256 printed by local build}
SCOPE=${SCALE_SCOPE:-all}
[[ "$SCOPE" == all || "$SCOPE" == full ]] || { echo 'Invalid SCALE_SCOPE'; exit 1; }
[[ "$EXPECTED" =~ ^[a-fA-F0-9]{64}$ ]] || { echo 'Invalid expected SHA256'; exit 1; }
ACTUAL=$(sha256sum "$PACKAGE" | cut -d' ' -f1)
[[ "$ACTUAL" == "$EXPECTED" ]] || { echo 'Delivery checksum mismatch'; exit 1; }
CTR=${SCALE_CTR:-kondyurin-fintexts-compare}
PY=/opt/venv/bin/python
docker inspect "$CTR" >/dev/null
docker inspect "$CTR" --format 'Container memory limit bytes={{.HostConfig.Memory}} (0 means host limit)'
docker exec "$CTR" test -x "$PY"
PREFIX=$(tar -tzf "$PACKAGE" | sed -n '1{s@/.*@@;p;}')
[[ "$PREFIX" =~ ^FinTexTS_scale100_[a-f0-9]{12}$ ]] || { echo 'Invalid archive root'; exit 1; }
HOST_ROOT="$HOME/fintexts_deliveries/$PREFIX"
if [[ -e "$HOST_ROOT" ]]; then
  [[ -f "$HOST_ROOT/delivery.sha256" && "$(cat "$HOST_ROOT/delivery.sha256")" == "$EXPECTED" ]] || { echo 'Existing delivery preserved'; exit 1; }
else
  mkdir -p "$HOME/fintexts_deliveries"
  tar -xzf "$PACKAGE" -C "$HOME/fintexts_deliveries" --no-same-owner
  printf '%s\n' "$EXPECTED" > "$HOST_ROOT/delivery.sha256"
fi
CODE="/workspace/variants/$PREFIX"
docker exec "$CTR" mkdir -p /workspace/variants
if docker exec "$CTR" test -e "$CODE"; then
  docker exec "$CTR" test -f "$CODE/PACKAGE_BUILD.json"
else
  docker exec "$CTR" mkdir "$CODE"
  docker cp "$HOST_ROOT/code/." "$CTR:$CODE"
fi
SHA=$(docker exec -w "$CODE" "$CTR" "$PY" -c 'from scale100.common import implementation; print(implementation())')
[[ "${SHA:0:12}" == "${PREFIX##*_}" ]] || { echo 'Container contains another build'; exit 1; }
DATA=/auto/datasets/kondyurin/FinTexTS/minilm_reproduction_v1/fintexts
OUT=/auto/datasets/kondyurin/FinTexTS/runs/fintexts_week_20261129_scale100_v1
if [[ "$SCOPE" == full ]]; then
  OUT=/auto/datasets/kondyurin/FinTexTS/runs/fintexts_scale100_full_v1
fi
docker inspect "$CTR" --format '{{json .Mounts}}' | docker exec -i "$CTR" "$PY" -c '
import json,sys,os
mounts=json.load(sys.stdin); output=os.path.realpath(sys.argv[1])
print("MOUNTS",json.dumps(mounts,indent=2))
assert any(m.get("RW") and (output==m["Destination"] or output.startswith(m["Destination"].rstrip("/")+"/")) for m in mounts), "No writable persistent mount covers results"
' "$OUT"
docker exec "$CTR" test -d "$DATA"
docker exec "$CTR" mkdir -p "$OUT/logs"
docker exec "$CTR" "$PY" -c '
import os,sys,tempfile,torch
import numpy,pandas,sklearn,pyarrow,matplotlib,yaml
assert torch.cuda.is_available(), "CUDA unavailable"
x=torch.empty(1024,device="cuda"); x.fill_(1); torch.cuda.synchronize()
print("CUDA_ALLOC_OK",torch.cuda.get_device_name(0),"torch",torch.__version__,"python",sys.executable)
with tempfile.NamedTemporaryFile(dir=sys.argv[1]): pass
print("RESULTS_WRITE_OK",sys.argv[1])
' "$OUT"
docker exec "$CTR" df -h "$DATA" "$OUT" "$CODE"
docker exec "$CTR" head -n 3 /proc/meminfo
ENVFILE="$HOME/${PREFIX}.env"
printf 'export SCALE_CTR=%q SCALE_CODE=%q CODE_COMMIT=%q DELIVERY_SHA256=%q SCALE_OUT=%q SCALE_HOST_CODE=%q SCALE_SCOPE=%q\n' \
  "$CTR" "$CODE" "$SHA" "$EXPECTED" "$OUT" "$HOST_ROOT/code" "$SCOPE" > "$ENVFILE"
printf 'DEPLOY_OK\nENVFILE=%s\nCODE_COMMIT=%s\nHOST_CODE=%s\n' "$ENVFILE" "$SHA" "$HOST_ROOT/code"
docker exec -e CODE_COMMIT="$SHA" -e DELIVERY_SHA256="$EXPECTED" -w "$CODE" "$CTR" "$PY" run_scale100.py plan --scope "$SCOPE"
