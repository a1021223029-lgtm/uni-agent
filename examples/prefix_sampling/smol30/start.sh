#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/config.sh"
export MODE=${1:?pilot, baseline or prefix}
case "$MODE" in
  pilot) PREFIX=True; VALIDATE=True; only=1; data=train ;;
  baseline) PREFIX=False; VALIDATE=False; only=0; data=full ;;
  prefix) PREFIX=True; VALIDATE=False; only=0; data=full ;;
  *) echo "Expected pilot, baseline or prefix" >&2; exit 2 ;;
esac
test -s "$D/staged"
test "$(cut -d' ' -f3 "$D/staged")" = "$(hostname -s)"
cd "$B"
test "$(cut -d' ' -f1 "$D/staged")" = "$(git -C "$repo" rev-parse HEAD)"
exec 9>"/tmp/ps30-$USER-$JOB.lock"
flock -n 9 || { echo "Already running on job $JOB" >&2; exit 1; }
export R="$B/$MODE-$(date +%s)"
mkdir "$R"
cp "$B/$data.parquet" "$R/train.parquet"
echo "$R" >"$B/$MODE.latest"
echo "Logs: $R"
exec >"$R/launch.log" 2>&1
date
cat "$D/staged"
export SMOL_RUN_AS_HOST=1
here=$W/repo/examples/prefix_sampling/smol27
if [[ $MODE == pilot ]]; then
python3 - "$W/repo/verl/verl/trainer/ppo/v1/trainer_base.py" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1]);s=p.read_text()
if 'PS30_PILOT_FINISHED' not in s:
 i=s.index('            self.on_sample_end()',s.index('    def _step_once('))
 i=s.index('\n',i)
 s=s[:i]+'''
            if __import__("os").getenv("PS30_ROLLOUT_ONLY") == "1":
                print("PS30_PILOT_FINISHED", len(batch.keys), off_policy_metrics, flush=True)
                raise DataLoaderExhausted
'''+s[i:]
 p.write_text(s)
PY
fi
"$W/svc/bin/python" -u "$here/service.py" >"$R/service.log" 2>&1 & svc=$!
trap 'kill "$svc" 2>/dev/null || true; wait "$svc" 2>/dev/null || true' EXIT
for i in {1..60};do [[ -S $W/episode.sock ]] && break;sleep 1;done
test -S "$W/episode.sock"
kill -0 "$svc"
netdev=$(ip -o -4 route show default | awk '{print $5; exit}')
mkdir "$R/tmp-local" "$W/tmp/$MODE-${R##*-}"
mkdir -p "$CKPT_BASE"

cd "$D"
apptainer exec --cleanenv --bind "$W:$W" --bind "$HOME/.ray/auth_token:$HOME/.ray/auth_token:ro" --bind "$W/tmp/$MODE-${R##*-}:/tmp" --bind "$CKPT_BASE:$CKPT_BASE" --bind "$B:$B" --pwd "$W/repo" \
 --env "B=$B" --env "R=$R" --env "W=$W" --env "MODE=$MODE" --env "PREFIX=$PREFIX" --env "VALIDATE=$VALIDATE" --env "PS30_ROLLOUT_ONLY=$only" --env "SPUR_JOB_ID=$JOB" --env "CKPT_BASE=$CKPT_BASE" --env AMD_CPU_AFFINITY=0 --env VLLM_ROCM_USE_AITER=0 --env VLLM_ROCM_USE_AITER_RMSNORM=0 --env "GLOO_SOCKET_IFNAME=$netdev" --env "NCCL_SOCKET_IFNAME=$netdev" image.sif bash "$W/repo/examples/prefix_sampling/smol30/go.sh"
date; touch "$R/done"
