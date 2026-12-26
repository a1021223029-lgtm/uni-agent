#!/usr/bin/env bash
# Experiment settings only. run.sh supplies the staged paths and mode.
set -euo pipefail

# Model, datasets and output. B = job directory, R = run directory, W = node-local workspace.
export MODEL_PATH="$W/model"
export SERVED_MODEL_NAME=Qwen3-Coder-30B-A3B-Instruct
export TRAIN_FILE="$R/train.parquet"
export TEST_FILE="$B/hard54.parquet"
export EXP_NAME="ps30_$MODE"
export RUNTIME_DIR="$R/runs"
export CKPTS_DIR="$CKPT_BASE/${R##*/}/ckpts"

# Native train_qwen3_moe.sh knobs: training, evaluation and parallelism.
export TRAIN_PROMPT_BSZ=64 N_RESP_PER_PROMPT=8 PPO_MINI_BATCH_SIZE=64
export MAX_PROMPT_LENGTH=8192 MAX_RESPONSE_LENGTH=24576 TOP_P=0.95
export TEST_FREQ=5 NUM_WARMUP_BATCHES=0 USE_DYNAMIC_BSZ=False
export NNODES=1 NGPUS_PER_NODE=8 TP=2 PP=1 CP=1 EP=4 ETP=1
export GEN_TP=2 GATEWAY_COUNT=8 CONCURRENCY=128

# The native launcher passes TASK_CONFIG through. The inline runner uses bridge.py.
export TASK_CONFIG=examples/mini_swe_agent/task_config_mini_swe_agent.yaml
framework=actor_rollout_ref.rollout.custom.agent_framework
sampling=(
    "++$framework.prefix_sampling=$PREFIX"
    "++$framework.fixed_rollout_budget=True"
    "++$framework.agent_runners.task.runner_fqn=uni_agent.smolclient.run"
    "++$framework.agent_runners.task.dispatch_mode=inline_async"
    ++data.shuffle=False
    ++data.apply_chat_template_kwargs.enable_thinking=False
)
if [[ $MODE == greso ]]; then
    sampling+=("++$framework.greso=True")
fi
steps=100
# Keep the completion check in sync with explicit step overrides.
extra=()
for arg in "$@"; do
    case "$arg" in
        trainer.total_training_steps=*|++trainer.total_training_steps=*) steps=${arg#*=} ;;
        *) extra+=("$arg") ;;
    esac
done
[[ $steps =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive step count" >&2; exit 2; }
printf '%s\n' "$steps" > "$R/expected_steps"

# The native launcher exports HF weights only. Keep the HF export and add
# Megatron optimizer + LR scheduler and random state for both training arms.
full='[model,optimizer,extra,hf_model]'
checkpoint=("++actor_rollout_ref.actor.checkpoint.save_contents=$full")
if [[ -n ${RESUME_FROM:-} ]]; then
    saved_step=${RESUME_FROM##*global_step_}
    [[ $saved_step =~ ^[1-9][0-9]*$ && $saved_step -lt $steps ]] || {
        echo "Total steps ($steps) must exceed the saved step ($saved_step)" >&2
        exit 2
    }
    load=$full
    if [[ $RESUME_KIND == legacy ]]; then
        load='[model,hf_model]'
    else
        # Megatron otherwise skips the scheduler even with optimizer state present.
        checkpoint+=(++actor_rollout_ref.actor.optim.use_checkpoint_opt_param_scheduler=True)
    fi
    checkpoint+=(
        "++actor_rollout_ref.actor.checkpoint.load_contents=$load"
        ++trainer.resume_mode=resume_path
        "++trainer.resume_from_path=$RESUME_FROM"
        ++trainer.del_local_ckpt_after_load=False
    )
else
    checkpoint+=(++trainer.resume_mode=disable)
fi

training=(
    ++algorithm.norm_adv_by_std_in_grpo=False
    "++trainer.total_training_steps=$steps"
    ++trainer.save_freq=5
    ++trainer.max_actor_ckpt_to_keep=2
    "++trainer.val_before_train=$VALIDATE"
    ++actor_rollout_ref.rollout.val_kwargs.n=3
    "trainer.logger=['console']"
)
rocm=(
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=True
    ++actor_rollout_ref.rollout.max_num_batched_tokens=8192
    ++actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    ++actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    ++actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    ++actor_rollout_ref.model.use_fused_kernels=False
)

bash examples/quickstart/training/train_qwen3_moe.sh \
    "${sampling[@]}" "${checkpoint[@]}" "${training[@]}" "${rocm[@]}" "${extra[@]}"
