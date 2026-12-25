#!/usr/bin/env bash
set -eo pipefail
HERE="$W/repo/examples/prefix_sampling/smol27"
cd "$W/repo"
source /opt/venv/bin/activate
export PYTHONPATH="$PWD:$PWD/verl"
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH=/home/chushi/.ray/auth_token
export RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=0 RAY_DASHBOARD_ADDRESS=http://127.0.0.1:8275
export RAY_TMPDIR=/tmp/ray-sm5 WANDB_MODE=${WANDB_MODE:-offline} WANDB_DIR=${WANDB_DIR:-$R/wandb} PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -n 524288 || ulimit -n "$(ulimit -Hn)"
mkdir -p "$WANDB_DIR"

case "$1" in
    wait_cluster)
        python - <<'PY'
import os
import time
import ray
ray.init(address="auto")
expected = [8] if os.environ.get("SOLO_RUN") == "1" else [8, 8]
for _ in range(360):
    gpus = [n["Resources"].get("GPU", 0) for n in ray.nodes() if n["Alive"]]
    if sorted(gpus) == expected:
        break
    time.sleep(5)
else:
    raise SystemExit(f"Expected nodes with GPUs {expected}, got {gpus}")
PY
        exit 0 ;;
    worker) exec ray start --address="${HEAD_IP:?}:6395" --num-gpus=8 --disable-usage-stats --block ;;
    head) exec ray start --head --num-gpus=8 --port=6395 --dashboard-host=127.0.0.1 --dashboard-port=8275 --disable-usage-stats --block ;;
    smoke) exec python "$HERE/../smoldataenvs/smoke.py" ;;
    baseline) MODE=baseline; PREFIX=false ;;
    prefix) MODE=prefix; PREFIX=true ;;
    *) exit 2 ;;
esac
shift
export TRAIN_PYTHON=/opt/venv/bin/python
export RUNTIME_ENV="$HERE/../smoldataenvs/runtime_env.yaml"
export MODEL_PATH=/shared_nfs/chushi/ps-run/models/Qwen3.8-27B
export RUNTIME_DIR=$R/runs
# The generic launcher expects a task config. The inline smolclient runner ignores it.
export TASK_CONFIG=examples/mini_swe_agent/task_config_mini_swe_agent.yaml
export HARNESS=mini_swe_agent TRAINER_MODE=colocate_async NNODES=1 NGPUS_PER_NODE=8
export TP=4 PP=1 CP=1 GEN_TP=2 LR_WARMUP_STEPS=0 CONCURRENCY=128 GATEWAY_COUNT=8
export EXP_NAME=${MODE}_$(date +%H%M%S)
export TRAIN_FILE=$R/train.parquet TEST_FILE=/shared_nfs/chushi/ps-run/data/smol27-v1/ready/eval.parquet
export TRAIN_PROMPT_BSZ=16 N_RESP_PER_PROMPT=8 PPO_MINI_BATCH_SIZE=16 NUM_WARMUP_BATCHES=0 TOTAL_TRAINING_STEPS=2
export MAX_PROMPT_LENGTH=8192 MAX_RESPONSE_LENGTH=24576 MAX_NUM_BATCHED_TOKENS=8192
export USE_DYNAMIC_BSZ=False SAVE_FREQ=-1 TEST_FREQ=-1 TOP_P=0.95
extra=(trainer.resume_mode=disable)
if [[ -n ${PAIR_ID:-} ]]; then
    export NNODES=2
    if [[ -n ${SOLO_RUN:-} ]]; then export NNODES=1; fi
    export GEN_TP=${INFER_TP:?} TOTAL_TRAINING_STEPS=50
    export TRAIN_PROMPT_BSZ=32
    export SAVE_FREQ=5 TEST_FREQ=5
    export CKPTS_DIR="/shared_nfs/chushi/ps-run/ab100/$PAIR_ID/$MODE/ckpts"
    export EXP_NAME="${MODE}_${PAIR_ID}_$(date +%s)"
    # Skip initial validation on fresh start (baseline step0 already covered by eval0 / attempt-02).
    val_before=False
    if [[ -e $CKPTS_DIR/latest_checkpointed_iteration.txt ]]; then
        last=$(cat "$CKPTS_DIR/latest_checkpointed_iteration.txt")
        [[ $last =~ ^[0-9]+$ && $last -lt 50 && -s $CKPTS_DIR/global_step_$last/data.pt ]] || exit 1
        val_before=False
    elif [[ -d $CKPTS_DIR ]] && [[ -n $(ls -A "$CKPTS_DIR") ]]; then
        echo "Checkpoint directory has no latest pointer. Inspect it before restarting." >&2
        exit 1
    fi
    extra=(trainer.resume_mode=auto trainer.val_before_train="$val_before" trainer.max_actor_ckpt_to_keep=2)
fi
source "$HERE/../smoldataenvs/cache.sh"
test -S "$W/episode.sock"
python -c "import socket; s=socket.socket(socket.AF_UNIX);s.settimeout(5);s.connect('$W/episode.sock');s.close()"
bash examples/quickstart/training/train_qwen3p8_27b.sh \
 ++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=${PREFIX} ++actor_rollout_ref.rollout.custom.agent_framework.fixed_rollout_budget=true ++data.shuffle=False \
 ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.smolclient.run \
 ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=inline_async \
 ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.trajectory_selection=all \
 ++actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=true \
 ++data.apply_chat_template_kwargs.enable_thinking=False \
 "${extra[@]}" "trainer.logger=['console','wandb']" "$@" >"$R/$EXP_NAME.submit" 2>&1
job=$(grep "submitted successfully" "$R/$EXP_NAME.submit" | grep -oE 'raysubmit_[a-zA-Z0-9]+' | head -1)
echo "$job" >"$R/$MODE.jobid"
test -n "$job"
ray job logs --address=http://127.0.0.1:8275 --follow "$job" >"$R/$job.log" 2>&1
ray job status --address=http://127.0.0.1:8275 "$job"
