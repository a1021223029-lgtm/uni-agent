# Qwen3-Coder-30B-A3B-Instruct 在 SmolDataEnvs Hard 上的 Baseline、GRESO 和 Prefix Sampling

这个目录复现单机 8 × MI355X 的 Mini-SWE 对照。每个实验独占一台作业节点。各组可在不同机器同时运行。共用候选数据顺序、GRPO 配置和超时规则。正式实验默认从原始模型训练 100 步，每 5 步验证和保存。

## 从哪里读代码

| 想做什么 | 入口 |
|---|---|
| 选 baseline、greso、prefix 或 pilot | [run.sh](run.sh) 开头的模式表 |
| 查看模型、数据、并行、GRPO、Prefix、验证参数 | [train.sh](train.sh) |
| 换权重目录、SIF、数据根目录或超时 | [config.sh](config.sh) |
| 检查数据、日志或残留容器 | [data/](data/) 和 [tools/](tools/) |

训练主线是 `run.sh` → [容器内初始化 Ray](runtime/container.sh) → [train.sh](train.sh) → [原生 train_qwen3_moe.sh](../../quickstart/training/train_qwen3_moe.sh) → [uni_agent/train.py](../../../uni_agent/train.py) → verl。原生脚本保留训练默认值。`train.sh` 用 export 设置它已支持的参数，额外的 Hydra 参数按 sampling、training、rocm 分组，最后追加命令行参数。例如只跑两步可用 `bash run.sh prefix ++trainer.total_training_steps=2`。

- **Baseline、GRESO 与 Prefix** 都启用 `fixed_rollout_budget=True`，因此三组都会经过 [PrefixFramework](../../../uni_agent/prefix_framework.py) 和 [预算控制](../../../uni_agent/prefix_buffer.py)。只有 Prefix 开启重采样。pilot 额外开启初始验证，并在首次采样后退出。
- **Mini-SWE 与 Docker** 的调用链是 [smolclient.py](../smoldataenvs/smolclient.py) → [service.py](../smoldataenvs/service.py) → Docker 内的 [bridge.py](../smoldataenvs/bridge.py) → [Mini-SWE run_agent.py](../../mini_swe_agent/run_agent.py)。当前自定义 runner 忽略 `TASK_CONFIG`，修改这个 YAML 不能切换 harness。换 harness 需要对应的 runner 和环境适配。`SMOL_AGENT_TIMEOUT` 是宿主机 service 的参数。
- **集群部署** 单独放在 [runtime/](runtime/)。[node.sh](runtime/node.sh) 负责作业锁、日志、sandbox 和 Apptainer，[stage.sh](runtime/stage.sh) 首次准备节点。共享的 [SmolDataEnvs 组件](../smoldataenvs/) 同时供 27B、30B 使用。

### 快速检查启动参数

在 Linux 仓库根目录运行 `bash examples/prefix_sampling/smol30/tests/launcher.sh`。测试用临时命令捕获原生脚本的 Ray 提交参数，不启动 Ray，不需要 GPU。它检查四种模式、Baseline、GRESO 和 Prefix 的配置差异，以及命令行覆盖训练步数。

## 1. 已有 Crusoe 共享数据，直接开始

在登录节点只进入已分配的作业。把 123456 换成自己的空闲作业号。不要在已经有训练运行的节点重复启动。

```bash
spur exec 123456 bash -l
```

如果集群交互入口不同，用平时进入作业节点的方式即可。**以下操作均在作业节点内执行**。先核对主机名、作业号与 GPU 占用，确认有 8 张空闲卡。为每个作业单独建一个 tmux 服务，掉线后可重新连接。tmux 无法延长作业时限。

```bash
hostname -s
echo "${SPUR_JOB_ID:-$SLURM_JOB_ID}"
rocm-smi --showuse --showmemuse
tmux -L smol30 new -s train
```

在 tmux 内执行。第一次 clone 即可，第二台若共享 HOME，直接进入同一份干净 checkout。

```bash
cd "$HOME"
git clone --recurse-submodules -b codex/smol30-greso \
  https://github.com/a1021223029-lgtm/uni-agent.git uni-agent-smol30-greso
cd "$HOME/uni-agent-smol30-greso/examples/prefix_sampling/smol30"
git -C "$HOME/uni-agent-smol30-greso" submodule status --recursive
source ./config.sh
printf '%s\n' "$JOB" "$B" "$D" "$SMOL_ROOT" "$MODEL_SRC" "$SIF"
command -v docker apptainer uv flock
ls "$SIF" "$MODEL_SRC/config.json" "$SMOL_ROOT/ready/train_hard.parquet"
test -s "$HOME/.ray/auth_token" || echo "Missing Ray token"
```

已有 checkout 却没有子模块时，在仓库根目录执行 `git submodule update --init --recursive`。预期 verl 为 `769b3e60`。脚本从 Git HEAD 导出代码，修改后需先提交。模型、SIF、训练数据、凭据均不随 Git 分发。Ray 使用当前用户的私有 token 文件，缺少时按集群的 Ray 配置准备，不要提交凭据。

**在当前节点选一个命令执行**。建议首次在空闲节点先跑 pilot。要直接训练就选择 baseline、greso 或 prefix。准备过程会自动生成 parquet、复制模型和镜像、准备 Docker 与 Mini-SWE 环境并执行冒烟检查。首次需要访问 Python 包源和 Docker 仓库。

```bash
bash run.sh pilot      # 初始验证 + 64 组 Prefix 采样，不更新权重
```

```bash
bash run.sh baseline   # 正式对照组
```

```bash
bash run.sh greso      # GRESO 预筛选实验组
```

```bash
bash run.sh prefix     # Prefix 实验组
```

按 Ctrl+B 再按 D 离开。重新进入同一作业节点后用 `tmux -L smol30 attach -t train`。不需要在登录节点保留长期 srun 客户端。pilot 结束后先确认 Ray 已退出、GPU 空闲，再启动正式任务。不要把 pilot 当作正式训练恢复点。

## GRESO 实验

在作业节点的 tmux 内按第 1 节准备环境，进入本目录。原生 Qwen3 启动脚本、Mini-SWE、Docker 和 verl 子模块均沿用 Baseline。首次运行请在 source config.sh 前设置独立 RUN_TAG，避免命中旧节点副本。

```bash
export RUN_TAG="greso-${SPUR_JOB_ID:-$SLURM_JOB_ID}-v1"
source ./config.sh
bash run.sh greso
```

- 仅支持 **colocate_async**、零 warmup、按文件顺序取候选、每组 8 条、二元奖励。与 Prefix 互斥。正式运行 100 步、每 5 步验证并保存，验证集不筛选。与 Baseline 对比时用同一版数据、模型和超时配置。
- 每步先在 CPU 上筛题，继续读下一条候选，凑齐 **64 道不同的题** 才提交，共 512 条训练 rollout。候选筛选不调用模型、不启动 sandbox。全对、全错在 rollout 后仍会剔除，不再补采。固定的是首采条数，有效训练组数、token 和耗时可以不同。100 步共请求 51,200 条训练 rollout，验证另计。
- 以 task.metadata.instance_id 作为跨轮稳定 ID。候选序列为原来的 6400 行，读完循环使用，避免提前耗尽。最多扫描一遍文件，仍不足时从已跳过的不同题里按顺序补足，记录 fallback；若文件本身不足 64 道不同的题就报错。首轮无历史时正常采样，716 道题约在第 12 步开始出现历史筛选效果。只跑两步仅能验启动。
- 固定使用 [GRESO 官方选择器](https://github.com/Infini-AI-Lab/GRESO/blob/5edb9e60a5b3402fb335e2f2d75cb4b5144a2175/verl/trainer/ttis/presampling_selector.py) 的 DataProfiler.add_reward、easy_probabilistic_skip、hard_probabilistic_skip。连续全对或全错 z 次，保留概率为 max(p^z, 0.01)。[官方参数](https://github.com/Infini-AI-Lab/GRESO/blob/5edb9e60a5b3402fb335e2f2d75cb4b5144a2175/train-scripts/math_qwen_7b_dm_greso.sh) 的两个 p 从 0.5 开始，每步按全对/全错占比相对目标 1/12、1/6 调整 ±0.01，范围 0.05–0.95。无效组不更新历史也不进入占比分母。目标仅控制探索率，并不保证达到目标。
- 只在 GRESO 模式下，[准备脚本](runtime/prepare_greso.py) 下载这一份固定版本源码并校验 SHA-256，放入节点临时工作副本。无需安装官方仓库中的旧版 verl。作业节点不通 GitHub 时，可提前在能联网的机器下载并复制到共享盘，在运行前设置以下变量。请保留原始字节和换行。

```bash
export GRESO_SELECTOR_PATH="$HOME/presampling_selector.py"
curl -fL https://raw.githubusercontent.com/Infini-AI-Lab/GRESO/5edb9e60a5b3402fb335e2f2d75cb4b5144a2175/verl/trainer/ttis/presampling_selector.py -o "$GRESO_SELECTOR_PATH"
```

[选择器与数据加载](../../../uni_agent/greso.py) 使用 verl 的 data.custom_dataloader 接口。[回放缓冲区](../../../uni_agent/prefix_buffer.py) 在清理 TransferQueue 前读取所选 UID 的实际结果。该适配依赖当前固定版本 V1 的 trainer 绑定回调，升级 verl 时需重测。

**检查日志**。job.log 中 greso/selected 应为 64，requested_sessions 为 512，rerollout_sessions 为 0。greso/candidates 为读取的候选行数，含批内重复；greso/fallback 表示扫描上限后的补位数。查看 greso/mixed、all_correct、all_wrong、invalid、coverage、p_easy 和 p_hard。以相同累计 rollout、token 和 GPU 小时分别比较 Hard mean@3，不把有效组比例直接当成准确率提升。

**续训**。只接受同模式完整存档。历史、候选游标、两个探索率和选择器 RNG 与题目顺序签名一起写入 data.pt。恢复时保持相同训练数据顺序、批大小与组大小。更换作业节点时按第 4 节恢复。

```bash
bash run.sh greso --resume /path/to/greso-123456/ckpts
```

在仓库根目录用 python -m unittest discover -s tests/uni_agent -p test_greso.py 检查筛选、回填和恢复。设置 GRESO_SELECTOR_PATH 后会额外测试固定版本官方代码。

## 2. 哪些参数要改

在作业节点的 tmux 内、source 和启动前 export。默认值见 [config.sh](config.sh)。以下为当前共享环境示例，换集群时按实际情况设置。

```bash
export SMOL_ROOT=/shared_nfs/chushi/ps-run/data/smol27-v1
export MODEL_SRC=/shared_nfs/yuhan/models/Qwen3-Coder-30B-A3B-Instruct
export SIF=/shared_nfs/chushi/ps-run/smol27-cache-v1/gfx950-rocm714-torch212-1112/verl.sif
export LOCAL_ROOT=/mnt/m2m_nobackup
export SMOL_AGENT_TIMEOUT=900
source ./config.sh
```

- `SIF` 是当前 1112 ROCm 训练镜像，需有 /opt/venv/bin/python、PyTorch、Ray、Megatron 和 vLLM。模型目录按当前 16 个 safetensors 分片检查。[service.py](../smoldataenvs/service.py) 固定了 Docker sandbox 镜像的 digest，准备节点时读取同一份 digest。
- 默认 `RUN_TAG=smol30-<作业号>`，日志放在 `$HOME/ps-run/$RUN_TAG`，本地模型、代码和编译缓存放在 `$LOCAL_ROOT/$USER-$RUN_TAG`。换版本、模型、数据或首次准备失败时，先换一个新的 RUN_TAG 再 source。不要覆盖正在使用的目录。脚本使用 Unix socket，保持本地路径简短。
- [train.sh](train.sh) 调用 [train_qwen3_moe.sh](../../quickstart/training/train_qwen3_moe.sh)。运行模式是 colocate_async，训练 TP2 / PP1 / CP1 / EP4 / ETP1，推理 TP2，并发 128。上下文 8192 + 24576。该 [Qwen Coder](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct) 只支持 non-thinking，保留 enable_thinking=False 以匹配实跑参数。
- 64 prompts × 8 条首采，PPO mini batch 64，micro batch 1，GRPO 不除组内标准差。两边均过滤全对和全错组，不补采。有效样本不足时由 verl 补 loss mask 为零的占位行。整批无有效组会报错。
- [Prefix 采样](../../../uni_agent/prefix_sampling.py) 从少数类轨迹选前缀。8 条里成功数 k 为 1 或 7 时替换多数类 3 条，2 或 6 时替换 2 条。直接替换，不为追求 4/8 重试。前缀额外采样要计入成本，固定首采数量不保证总计算量相同。
- agent 达到 900 秒且已有成功调用、未发现推理故障、容器仍正常运行时保留轨迹并给 0 分。它会参与组内均值。基础设施异常走失败路径。两组都用 Mini-SWE 和同一个 [Docker runner](../smoldataenvs/service.py)。pilot 的提前退出只修改节点本地 verl 副本，受 PS30_ROLLOUT_ONLY 控制。

## 3. 看进度、结果与故障

从本目录执行，按需替换作业号或目录。下面每 900 秒读取两组日志一次，Ctrl+C 只退出查看。

```bash
watch -n 900 bash tools/status.sh "$HOME/ps-run/smol30-123456" "$HOME/ps-run/smol30-123457"
```

单次训练定位如下。若重新登录，先在作业节点的本目录恢复相同环境变量并 source config.sh。

```bash
mode=prefix   # baseline / greso / prefix / pilot
R=$(cat "$B/$mode.latest")
cat "$R/jobid"
tail -f "$R/job.log"
# 退出 tail 后
grep -E 'prefix_sampling submission_step=|step:[0-9]+ - ' "$R/job.log" | tail -5
cat "$R/status.log"
```

| 文件 | 用途 |
|---|---|
| launch.log、smoke.log、head.log、submit.log | 启动、sandbox 冒烟、Ray 和 Hydra 提交排错 |
| job.log | 检查 prefix_sampling 开关、ppo_mini_batch_size、norm_adv_by_std_in_grpo、step、reward、验证、耗时 |
| service.log | SM5_RESULT、SM5_TIMEOUT、SM5_ERROR，包含冒烟、训练、重采样和验证，不能直接当验证分母 |
| `$CKPT_BASE/<运行目录名>/ckpts` | 每 5 步保存，最多保留最近 2 个 actor checkpoint。默认从头训练，续训必须显式指定来源，见下节 |

正式任务检查 Ray succeeded、step 100、最终验证和 checkpoint。验证为 Hard 54 题 × 3，报告实际通过条数、有效分母和缺失。对照要同时记录首采、rerollout_sessions、replaced_sessions、有效训练行数、rollout 时间与端到端时间。WandB 默认关闭。

仅对单批 pilot，可用下面命令输出 k 分布和逐题 CSV。多步训练题目会重复，不能用此脚本按题名合并。若回放无效，实际替换数以 job.log 为准。

```bash
(cd "$B" && python3 "$here30/tools/summary.py" && python3 "$here30/tools/groups.py")
```

意外中断后先确认训练已停，再运行 `python3 tools/cleanup.py` 查看挂载当前 W/tools 的 sandbox 数量。确需停止这些残留容器时才加 `--stop`。不要对共享节点做全局 Docker 清理。

## 4. 断点续训

**不带恢复参数会从头训练。** 新版 Baseline、GRESO 和 Prefix 默认每 5 步保存模型（保留 HF 导出）、优化器、学习率调度器、训练端 RNG、数据加载进度和异步 TransferQueue。保留最近两个 actor 存档，旧运行目录不会自动清理。优化器分片会增加磁盘用量和保存时间，先确认共享盘剩余空间。

### 恢复最近一次完成的存档

先确认旧训练已经停止。在新的作业节点上按第 1 节进入 tmux 和本目录，使用相同模型、数据顺序和并行配置。换节点时旧路径应在共享盘上可读。代码版本变更时设置新 `RUN_TAG` 并重新 source config.sh。下面的目录为示例，替换成原运行路径，不要用新作业的目录。

```bash
OLD=/shared_nfs/$USER/ps-run/smol30-123456/baseline-1798169256/ckpts
cat "$OLD/latest_checkpointed_iteration.txt"
bash run.sh baseline --resume "$OLD"
```

也可以指定某一步。三个训练模式各自使用自己的存档，不能混用。

```bash
OLD=/shared_nfs/$USER/ps-run/smol30-123457/prefix-1798169999/ckpts
bash run.sh prefix --resume "$OLD/global_step_20" ++trainer.total_training_steps=100
```

- `--resume` 紧跟模式，接受 `ckpts/` 或 `global_step_N/`，不要指向 `actor/` 或 HF 目录。目录模式读取 verl 的 `latest_checkpointed_iteration.txt`，不会猜测未写完的最新目录。目标 100 表示从 20 接着跑到 100。pilot 不支持恢复。
- 预检查会核对 actor 清单、步数、关键文件、模型分片及队列目录，失败时停止。它不能替代实际加载或检测所有数据损坏。只加载自己信任的训练存档。必要时显式指定上一个完整步数。
- 脚本只读挂载旧存档，交给 verl 的 `resume_path` 加载，新日志和后续存档写入独立目录。新日志目录里的 `resumed_from` 记录来源。不要手工覆盖 `trainer.resume_mode` 或 `trainer.resume_from_path`。
- 在新 `job.log` 中检查 `Resuming from`、`Loaded optimizer checkpoint`、`Loaded LR scheduler checkpoint`、`Loaded RNG states`、`Loading TransferQueue state` 和后续 step。Megatron 完整续训显式开启 `use_checkpoint_opt_param_scheduler`。异步任务可能重新发出未完成的请求，恢复不保证采样结果逐条一致。

### 旧版仅保存模型的实验

旧版 `model,hf_model` 存档无法补回优化器、调度器或 RNG。若已有 `data.pt` 和 `transfer_queue`，可以明确接受这些状态重新初始化，再用下列方式保留权重、步数与数据进度。后续保存使用完整格式。分析结果时记录这次重置。

```bash
# OLD 指向旧版对应组的 ckpts/ 目录
bash run.sh baseline --resume-legacy "$OLD"
# Prefix 同理，使用自己的旧目录
# bash run.sh prefix --resume-legacy "$OLD"
```

只检查存档结构、不启动训练可用 `python3 runtime/checkpoint.py "$OLD" baseline`，旧格式加 `--legacy`。运行 `python3 tests/test_checkpoint.py` 可测试存档校验。

## 5. 没有现成数据时从头构建

在作业节点上使用新目录，需要访问 Hugging Face 及公开 bucket。已有完整共享数据时跳过。两个作业可以复用同一份完成的数据，避免同时写入。已准备的本地输入按 `inputs/<BUCKET_PREFIX>/input/` 存放。

```bash
cd "$HOME/uni-agent-smol30-greso/examples/prefix_sampling/smol30"
export SMOL_ROOT="/shared_nfs/$USER/ps-run/data/smol30-new"
source ./config.sh
mkdir -p "$B"
uv run --no-project --python 3.12 --with pyarrow python data/build.py --clone
(
  cd "$B" || exit 1
  set -e
  uv run --no-project --python 3.12 --with pyarrow python "$here30/data/prep.py"
  uv run --no-project --python 3.12 --with pyarrow python "$here30/data/inspect_sets.py"
  uv run --no-project --python 3.12 --with huggingface_hub python "$here30/data/fetch_inputs.py"
)
```

[build.py](data/build.py) 固定 FineEnvs 的 [Harbor train](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-harbor-train)、[eval](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-harbor-eval)、[test](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-harbor-test) 版本。已存在 raw 三个 checkout 时去掉 --clone。按任务 ID、notebook、规范化问题及指令去重，5000 道训练题剩 4925 道，取 716 道 Hard。数据源本身仍可能重叠。审计见 ready/audit.json。

[prep.py](data/prep.py) 用 seed 42 在已有 Hard 顺序上打乱并循环到 6400 个题位，672 题出现 9 次，44 题出现 8 次。验证只取官方 eval 的 54 道 Hard。train.parquet 用于 pilot，full.parquet 用于正式训练。输入来自 171 个 bucket 前缀。换根目录要重建 parquet，因为任务路径是绝对路径。
