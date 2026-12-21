# Prefix sampling for Uni-Agent

Choose an existing Uni-Agent **V1 PPO** training script and append one Hydra override. Keep the recipe's model, data, task YAML, sandbox and cluster settings. From the repository root, for example,

```bash
bash examples/quickstart/training/train_qwen3p5_dense.sh \
  ++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=true
```

The same flag works with `train_qwen3_moe.sh` and the Uni-Agent harness recipes. Use the recipe's normal mode selection. Examples below are separate jobs.

```bash
ps_flag=++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=true

# Use the model recipe's colocated async default.
bash examples/quickstart/training/train_qwen3_moe.sh "$ps_flag"

# Select sync via Hydra.
bash examples/quickstart/training/train_qwen3p5_dense.sh trainer.v1.trainer_mode=sync "$ps_flag"

# Use a recipe that already provisions separate trainer and rollout pools.
TRAINER_MODE=separate_async bash examples/mini_swe_agent/run_train.sh "$ps_flag"
```

The Qwen GPU quickstarts default to the locked uv environment. On a preconfigured ROCm cluster, set `TRAIN_PYTHON` to the same absolute Python path on every node to bypass uv for the Ray driver and workers. Install the pinned verl, Uni-Agent, backend and task dependencies there first. When using uv, `UV_TASK_EXTRA` selects the task extra. Existing example data, device and parallelism defaults still belong to each recipe. Check them before submitting.

## Three-turn replay smoke test

Run from this checkout on an existing Ray cluster. Keep the normal model, node settings and ROCm interpreter. No external dataset, task YAML, sandbox or provider key is needed. Use a runtime environment accessible to Ray.

```bash
HARNESS=toy TOY_K=2 TRAINER_MODE=sync \
  bash examples/quickstart/training/train_qwen3p8_27b.sh \
  ++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=true
```

The usual prefix flag is required for replay. For the no-replay control replace it with `++actor_rollout_ref.rollout.custom.agent_framework.fixed_rollout_budget=true`. Both async trainer modes use the same toy settings.

- The launcher uses the bundled [16-row JSONL](toy.jsonl) for both splits, ignoring `TRAIN_FILE`, `TEST_FILE`, `TASK_CONFIG` and `SANDBOX`. It runs one training step, with no warmup, validation, checkpoint loading or saving. Leave the batch and step settings unchanged for this check.
- Each episode makes three Gateway requests. The toy assigns reward 1 to the first `TOY_K` original slots and 0 to the others. Extra episodes simulate the minority reward to exercise replacement. This is synthetic and cannot measure policy improvement.
- At `TOY_K=2`, 16 groups each start with eight sessions and sample two continuations from one successful prefix. Each continuation reuses turn one and generates two new turns. The final groups each have four successes. Check the worker counters across the submission:

```text
fresh_groups=16 rerollout_groups=16 requested_sessions=160 filtered_groups=0 training_rows=128 rerollout_sessions=32 replaced_sessions=32
```

This example makes 480 chat requests and 448 fresh model calls. The no-replay control makes 384 requests and 384 model calls. Both produce 128 training rows. This smoke test does not exercise real sandbox state restoration.

## Qwen3.8-27B on 32 GPUs

The [standalone 27B launch script](../quickstart/training/train_qwen3p8_27b.sh) submits directly to Ray. The [model config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) specifies the Qwen3.5 architecture. Its [chat template](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/chat_template.jinja) uses XML tool calls compatible with the existing `qwen3_coder` parser.

Edit the defaults at the top of the script or export the corresponding variables. Use paths accessible to all Ray nodes. On MI355X, point `TRAIN_PYTHON` at the preinstalled ROCm environment on every node. Without it the script uses the locked CUDA environment.

| Setting | Effect |
| --- | --- |
| `DATA_DIR`, `RUNTIME_DIR`, `MODEL_PATH` | Shared data root, output root and checkpoint. The default model is `$DATA_DIR/models/Qwen3.8-27B`. |
| `TRAIN_FILE`, `TEST_FILE` | Training and validation parquet paths. Each row needs a task name matching an entry in the selected YAML. |
| `HARNESS` | Selects a complete task YAML. Bundled defaults are `react` with veFaaS, `claude_code` with Modal, and `mini_swe_agent` with OpenYuanrong. |
| `TASK_CONFIG` | Optional custom YAML. Takes precedence over the harness presets. Use this for other tasks or providers with specific mounts, tunnels or image mappings. |
| `SANDBOX` | `auto` keeps the YAML and sample settings. Explicit values like `e2b` or `docker` replace the provider for training and validation, keeping the image and other settings. Claude Code with `openyuanrong` selects its dedicated YAML. The bundled Mini-SWE-Agent recipe requires OpenYuanrong. |
| `RUNTIME_ENV` | Private Ray runtime YAML for provider credentials and environment settings. Install the relevant SDK on each ROCm node. For custom YAML with locked uv, set `UV_SANDBOX_EXTRA` if needed. |

Example for ReAct and E2B with prepared datasets and a private Ray runtime file:

```bash
export TRAIN_PYTHON=/path/to/rocm/env/bin/python
export DATA_DIR=/mnt/shared
export TRAIN_FILE=/mnt/shared/data/train.parquet
export TEST_FILE=/mnt/shared/data/val.parquet
export HARNESS=react SANDBOX=e2b
export RUNTIME_ENV=/path/to/private/runtime_env_e2b.yaml
export TRAINER_MODE=colocate_async
export TOTAL_TRAINING_STEPS=3
recipe=examples/quickstart/training/train_qwen3p8_27b.sh

EXP_NAME=q38_prefix_smoke bash "$recipe" \
  ++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=true
```

After that job finishes, run the no-replay baseline with a different output directory.

```bash
EXP_NAME=q38_baseline_smoke bash "$recipe" \
  ++actor_rollout_ref.rollout.custom.agent_framework.fixed_rollout_budget=true
```

- Select `TRAINER_MODE` **before submission** so the script allocates the right pools. Both `sync` and `colocate_async` share 4 Ã— 8 GPUs. In `separate_async`, `NNODES=2` and `ROLLOUT_NNODES=2` reserve 16 GPUs for each pool.
- Initial settings use Megatron TP 2, PP 1, CP 1, rollout TP 8, padded microbatches of one, 8,192 prompt tokens and 24,576 response tokens. MTP and sequence parallelism default to off. These are configuration-tested starting values. Check actual memory use, tool parsing and generation on your ROCm stack.
- The 27B recipe defaults to `NUM_WARMUP_BATCHES=0` to avoid a prefetch surplus. This reduces overlap. Raising it leaves the existing async end-of-run behavior unchanged. Compare submitted and completed sessions separately.

## Experiment controls

- Omit the flag or set it to `false` for the regular recipe. For a no-replay baseline, **replace** the flag with `++actor_rollout_ref.rollout.custom.agent_framework.fixed_rollout_budget=true`. This keeps the same fresh prompt count and filtering. Partial replay spends additional rollout sessions.
- `uni_agent.train` configures the framework and sampler before entering verl PPO. Sync uses `BudgetSyncBuffer`. Both async modes use `BudgetAsyncBuffer` with the wait strategy. Keep `train_batch_size = parameter_sync_step Ã— ppo_mini_batch_size` in separate async. Multi-policy training has a different entry point.
- Each prompt starts with `rollout.n` fresh sessions. Once graded, the group uses one minority trajectory as a shared prefix. The first majority slots in rollout order are selected before any continuations are sampled. Every graded continuation replaces its assigned slot regardless of reward. On a failed or ungradable replay, keep that slot's original trajectory. No retries or recursive replay.
- A group publishes its final rows under the original UID only after all attempts finish. No other prompts are displaced. Validation is unchanged. `rollout_dispatch_size` only limits the number of prompt groups per wave. Async comparisons should account for warmup and unfinished work.
- In `prefix_sampling submission_step=` logs, `rerollout_groups` counts a subset of `fresh_groups`. Actual sessions equal `fresh_groups × rollout.n + rerollout_sessions`. Compare compute separately.

| Original successes (n=8) | Prefix | Slots replaced | Total sessions | Possible final successes |
| --- | --- | --- | --- | --- |
| 0 or 8 | None | 0 | 8 | Filtered |
| 1 | Success | 3 failures | 11 | 1–4 |
| 2 | Success | 2 failures | 10 | 2–4 |
| 3–5 | None | 0 | 8 | Unchanged |
| 6 | Failure | 2 successes | 10 | 4–6 |
| 7 | Failure | 3 successes | 11 | 4–7 |


## Task requirements

Use one gateway session per rollout with repeatable initial state and binary rewards. V1 GRPO counts the last segment reward once per session. Each replacement swaps the entire session, preserving all live segments under its slot. Training rows count segments and may exceed the number of sessions. Both sync and async use these rules.

Capture stops at the first rollback or chain split. The last captured request is only a handoff boundary. Replay re-executes tools in a fresh episode. A changed tool observation after at least one reused action switches immediately to live generation with the actual prompt, without a retry. Only live generations contribute to loss. The initial request, tool schemas, IDs and non-tool messages must match during replay. Comparison ignores the parent directory timestamp in adjacent GNU-style dot and dot-dot long listing entries. Parallel calls and subagents cannot supply a prefix. Matching messages cannot verify hidden sandbox state.

Use a constant `rollout.n >= 3`. With eight samples the sampler picks a success from groups with 1â€“2 successes or a failure from groups with 6â€“7 successes. For other group sizes it uses the minority outcome when its count is between 1 and `max(1, floor(n / 4))`. Recipes defaulting to two samples, such as DeepEyes, need a larger group (e.g. `ROLLOUT_N=4`) and compatible rewards. For other sizes the number of attempts is `ceil(abs(k - n/2))` in eligible buckets. Controllers track graded continuation outcomes and reset on worker restart.

## CPU checks

```bash
git submodule update --init verl
python -m pytest -q tests/uni_agent/test_prefix_config_on_cpu.py tests/uni_agent/test_prefix_sampling.py tests/uni_agent/test_uv_training_examples.py
```

The config tests compose the pinned verl YAML. Rollout tests use simulated generation and storage. Run a short distributed job with the chosen harness before scaling up.

## Paired pass rates in W&B

Search for `prefix/` in the trainer run. With the W&B logger enabled, sync and both async modes
report four metrics. A group with at least one valid replacement contributes one pair, using
the original and final full-group success rates. If no replacements are valid the group is omitted.
The final group includes unchanged slots, including any retained after replay errors.

- `prefix/parent_pass_rate` and `prefix/rerollout_pass_rate` average the group pass fractions.
- `prefix/distance_to_50_before` and `prefix/distance_to_50_after` average `abs(group_pass_rate - 0.5)`.
  A smaller value after replay means groups moved closer to the target on average.

The 27B toy script defaults to console logging. To include W&B, append
`"trainer.logger=['console','wandb']"` and enable W&B in the Ray runtime environment.
