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
export HERE="$W/repo/examples/prefix_sampling/smol27"
export TRAIN_PYTHON=/opt/venv/bin/python RUNTIME_ENV="$HERE/runtime_env.yaml" PS_CACHE_ROOT="$W/cache"
export MODEL_PATH=$W/model SERVED_MODEL_NAME=Qwen3-Coder-30B-A3B-Instruct
export RUNTIME_DIR=$R/runs CKPTS_DIR=$CKPT_BASE/${R##*/}/ckpts TASK_CONFIG=examples/mini_swe_agent/task_config_mini_swe_agent.yaml
export NNODES=1 NGPUS_PER_NODE=8 TP=2 PP=1 CP=1 EP=4 ETP=1 GEN_TP=2 CONCURRENCY=128 GATEWAY_COUNT=8
export EXP_NAME=ps30_$MODE TRAIN_FILE=$R/train.parquet TEST_FILE=$B/hard54.parquet
export TRAIN_PROMPT_BSZ=64 N_RESP_PER_PROMPT=8 PPO_MINI_BATCH_SIZE=64 NUM_WARMUP_BATCHES=0
export MAX_PROMPT_LENGTH=8192 MAX_RESPONSE_LENGTH=24576 USE_DYNAMIC_BSZ=False TEST_FREQ=5 TOP_P=0.95
source "$HERE/cache.sh"
sed -i '/^env_vars:$/a\  VLLM_ROCM_USE_AITER_RMSNORM: "0"' "$RUNTIME_ENV"
sed -i 's/^  VLLM_ROCM_USE_AITER:.*/  VLLM_ROCM_USE_AITER: "0"/' "$RUNTIME_ENV"
python -c "import torch; print(torch.__version__,torch.cuda.device_count());assert torch.cuda.device_count()==8"
python "$HERE/smoke.py" >"$R/smoke.log" 2>&1
ray start --head --num-gpus=8 --port=6395 --dashboard-host=127.0.0.1 --dashboard-port=8275 --object-store-memory=34359738368 --disable-usage-stats >"$R/head.log" 2>&1
bash examples/quickstart/training/train_qwen3_moe.sh \
 ++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=$PREFIX ++actor_rollout_ref.rollout.custom.agent_framework.fixed_rollout_budget=True ++data.shuffle=False \
 ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.smolclient.run \
 ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=inline_async \
 ++actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=True \
 ++algorithm.norm_adv_by_std_in_grpo=False \
 ++data.apply_chat_template_kwargs.enable_thinking=False \
 ++actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
 ++actor_rollout_ref.rollout.val_kwargs.n=3 ++trainer.val_before_train=$VALIDATE ++trainer.total_training_steps=100 ++trainer.save_freq=5 \
 ++actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 ++actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 ++actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 ++actor_rollout_ref.model.use_fused_kernels=False \
 ++trainer.max_actor_ckpt_to_keep=2 ++trainer.resume_mode=disable "trainer.logger=['console']" >"$R/submit.log" 2>&1
job=$(grep 'submitted successfully' "$R/submit.log"|grep -oE 'raysubmit_[a-zA-Z0-9]+' |head -1)
test -n "$job"
echo "$job" >"$R/jobid"
ray job logs --address=http://127.0.0.1:8275 --follow "$job" >"$R/job.log" 2>&1
ray job status --address=http://127.0.0.1:8275 "$job" >"$R/status.log" 2>&1
cat "$R/status.log"
grep -qi "Job '$job' succeeded" "$R/status.log" "$R/job.log"
if [[ "$MODE" == pilot ]]; then grep -q PS30_PILOT_FINISHED "$R/job.log"; else grep -q 'step:100 - ' "$R/job.log"; fi
