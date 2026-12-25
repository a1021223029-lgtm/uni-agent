#!/usr/bin/env bash
set -eu
: "${SPUR_JOB_ID:?Start with run.sh on the compute node}"
cd "$W/repo"
source /opt/venv/bin/activate
export PYTHONPATH="$PWD:$PWD/verl"
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH=$HOME/.ray/auth_token
export RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=0 RAY_DASHBOARD_ADDRESS=http://127.0.0.1:8275
export RAY_TMPDIR=/tmp/ray-sm5 WANDB_MODE=disabled PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HERE="$W/repo/examples/prefix_sampling/smoldataenvs"
export TRAIN_PYTHON=/opt/venv/bin/python RUNTIME_ENV="$HERE/runtime_env.yaml" PS_CACHE_ROOT="$W/cache"

# Initialize ROCm caches and Ray before submitting the experiment.
source "$HERE/cache.sh"
sed -i '/^env_vars:$/a\  VLLM_ROCM_USE_AITER_RMSNORM: "0"' "$RUNTIME_ENV"
sed -i 's/^  VLLM_ROCM_USE_AITER:.*/  VLLM_ROCM_USE_AITER: "0"/' "$RUNTIME_ENV"
python -c "import torch; print(torch.__version__,torch.cuda.device_count());assert torch.cuda.device_count()==8"
python "$HERE/smoke.py" >"$R/smoke.log" 2>&1
ray start --head --num-gpus=8 --port=6395 --dashboard-host=127.0.0.1 --dashboard-port=8275 --object-store-memory=34359738368 --disable-usage-stats >"$R/head.log" 2>&1

bash examples/prefix_sampling/smol30/train.sh "$@" >"$R/submit.log" 2>&1

# The native launcher submits asynchronously. Follow this job to completion.
job=$(grep 'submitted successfully' "$R/submit.log"|grep -oE 'raysubmit_[a-zA-Z0-9]+' |head -1)
test -n "$job"
echo "$job" >"$R/jobid"
ray job logs --address=http://127.0.0.1:8275 --follow "$job" >"$R/job.log" 2>&1
ray job status --address=http://127.0.0.1:8275 "$job" >"$R/status.log" 2>&1
cat "$R/status.log"
grep -qi "Job '$job' succeeded" "$R/status.log" "$R/job.log"
if [[ $MODE == pilot ]]; then
    grep -q PS30_PILOT_FINISHED "$R/job.log"
else
    grep -q "step:$(cat "$R/expected_steps") - " "$R/job.log"
fi
