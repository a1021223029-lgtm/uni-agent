# 历史实验 455729（单机两步）

当前任务见 [100 步交接](HANDOFF.md)。本文的启动命令仅用于复现旧实验。

## 当前状态

2026-12-22，作业 `455729` 的 baseline 和 prefix 各完成 **2 次 GRPO 更新**。两个 Ray Job 都成功，节点已释放，定时检查已停止。调度器里的 UserCancel 对应训练后的 hold。不要重提旧作业。原始 Ray 日志在登录节点 `chushi@crsuse2-slog-005.crusoe.amd.com` 的 `/home/chushi/ps-run/ab455729/`。

- 实跑 Uni-Agent 提交为 `6f3dee76ce055f7419498973a4f1734c7a06c70e`，verl 子模块为 `769b3e600203af5257caad7b7cdb4588b75e4e2e`。新的分支 `codex/prefix-sampling-smol27-ab` 在该提交上整理了当时放在集群的脚本，算法代码未改。
- 原实验通过多次 shell 命令启动。此目录将成功路径合并到 [launch.sh](launch.sh)，用新作业号隔离目录，补充了失败耗时、会话标识和路径校验。合并后尚未再做八卡验证。没有将模型、数据、凭据、原始日志提交到 Git。
- 如果只分析上次实验，无需 GPU。先看 [汇总 JSON](results/455729.json) 和共享目录的 `step2-rollouts.csv`（269 条，含失败和重采样）。`baseline.jobid`、`prefix.jobid` 保存 Ray ID，完整日志为 `<Ray ID>.log`。旧 `service.log` 开头有 3 次模拟测试，统计正式训练时从 UTC 03:27:31 开始。

## 结果与口径

| 组别 | Step | 首采 + 重采 | 训练行 | Reward | Rollout 分钟 | E2E 分钟 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1 | 128 + 0 | 64 | 0.5313 | 28.18 | 35.41 |
| Baseline | 2 | 128 + 0 | 64 | 0.5781 | 30.55 | 38.00 |
| Prefix | 1 | 128 + 15 | 72 | 0.5417 | 40.26 | 46.15 |
| Prefix | 2 | 128 + 13 | 72 | 0.5000 | 21.75 | 25.29 |

- 同一步两组的 16 个任务 ID 完全一致，两步互不重叠。关闭 shuffle 和 thinking。相同 prompt 仍会采出不同轨迹。两个独立作业从同一初始模型开始，第二步已经历不同的参数更新。
- 两边都启用 `fixed_rollout_budget=true`，只固定首采组数，过滤后不补采。首采全对、全错或无效的组丢弃。每组 8 条，成功数 1、2、6、7 分别尝试替换 3、2、2、3 条多数样本。失败的替换保留原样，不重试。所有 28 条重采样都完成了替换。总请求为 256 对 284，实际计算预算不同。
- Reward 为 `critic/rewards/mean`，来自过滤及替换后的训练批次。未做验证集评估。Rollout 和 E2E 分别取 `timing_s/gen` 和 `timing_s/step`，均不含初始化。两步合计 58.73 对 62.00 分钟、73.41 对 71.44 分钟。样本量不足以证明加速或收敛收益。
- Step 2 首采两边均为 1200 轮。Baseline 任务 `0024_252_24252070_qa_2` 的 slot 0 在 47 轮触发 32768 上下文上限，返回 ContextWindowExceededError 后退出。起止日志估算约 1831 秒。Prefix 最慢为 `0026_168_26168363_qa_1` 的 slot 2，24 轮共 1302.6 秒。13 条重采样均在首采长尾完成前结束。长尾解释了 rollout 的大部分差值，E2E 还受训练阶段影响。
- 初始启动和同节点第二次启动，从提交到 `all initialize finished` 分别为 1681.634 和 489.892 秒。从首个 `vLLMHttpServer, replica_rank` 到首个 `update_weights done` 分别为 280.306 和 280.881 秒。两次都使用共享模型和编译缓存，无法单独估算各自收益。

## 使用现成日志复核

在仓库根目录、能访问共享目录的登录节点运行。下面只读原始日志并比较指标。

```bash
python3 - <<'PY'
from pathlib import Path
import json, sys
p = Path("examples/prefix_sampling/smol27")
sys.path.insert(0, str(p))
from summarize import summarize
root = Path("/home/chushi/ps-run/ab455729")
assert {k: summarize(root, k) for k in ("baseline", "prefix")} == json.loads((p/"results/455729.json").read_text())
print("matched")
PY
```

## 在同一集群复跑

仅在用户指定了新的独占 8 卡 MI355X 作业后启动。需要该账号已有的 Ray token、Docker、Apptainer、uv、Git、Python 3.11+，以及镜像和 Python 包下载权限。用 `squeue -u chushi` 核实作业归属和空闲状态。不要把 token 写入日志或仓库。

```bash
git clone --branch codex/prefix-sampling-smol27-ab --recurse-submodules \
  https://github.com/a1021223029-lgtm/uni-agent.git uni-agent-smol27-ab
cd uni-agent-smol27-ab
# 在登录节点的共享 home 下执行，JOB 由当前作业号提供
: "${JOB:?请先设置新的作业号}"
nohup spur exec "$JOB" bash "$PWD/examples/prefix_sampling/smol27/launch.sh" "$JOB" \
  > "$HOME/ps-run/ab${JOB}-launch.log" 2>&1 </dev/null &
```

[launch.sh](launch.sh) 仅使用已提交的 HEAD，拒绝覆盖已有运行目录，不自动取消作业。默认读取以下现成资产。

- 训练清单为 `/home/chushi/ps-run/ab455729/train.parquet`，含 112 行，脚本校验 SHA-256。原清单来自 `ready/train_hard.parquet` 前 112 行并核对数据已就绪。这次只用前 32 行。保持同一清单，不要直接换整份训练集。
- 数据根目录为 `/shared_nfs/chushi/ps-run/data/smol27-v1`，需要 `raw/train/tasks`、`inputs/<BUCKET_PREFIX>/input`、`ready/eval.parquet`。清单内含集群绝对路径。扩充任务前需准备新题对应的输入、检查数据泄漏并调整清单校验。当前评分器只支持 train 目录。
- 模型为 `/shared_nfs/chushi/ps-run/models/Qwen3.8-27B`。训练镜像为 `verlai/verl:rocm7.14_torch2.12_release_1112`。沙箱镜像由 [service.py](../smoldataenvs/service.py) 中的摘要固定。
- 节点临时目录为 `/mnt/m2m_nobackup/chushi-ab<JOB>`。脚本在副本里自动应用 [verl-compat.patch](verl-compat.patch)，修复 3D position IDs 的 ragged 维度，并把 Mini-SWE 的 cwd 设为 `/workdir`。这两个 verl 文件与实跑副本已校验一致。Python 使用独立目录，避免修改共享解释器。
- [run.sh](run.sh) 调用原 `train_qwen3p8_27b.sh`。单机 colocate_async，训练 TP4、PP1、CP1，推理 TP2，并发 128，8 个 gateway。每步 16 × 8，上下文 8192 + 24576。未启用动态补采、保存 checkpoint、W&B 或定期验证。
- [smolclient.py](../smoldataenvs/smolclient.py) 由启动器复制进临时 uni_agent 包，以 inline_async 经 Unix socket 调用宿主机 [service.py](../smoldataenvs/service.py)。每条轨迹独立启动无网络 Docker，通过 [bridge.py](../smoldataenvs/bridge.py) 接入网关。Mini-SWE 2.2.8 和 LiteLLM 1.81.7，无人为轮数上限，4000 秒执行超时。仅 Submitted 可评分，读取 `/workdir/answer.txt` 后用独立容器评分。不要把 runner 换回默认 OpenYuanrong 配置。
- [smoke.py](../smoldataenvs/smoke.py) 在提交前模拟两次工具调用，检查输入读取、提交和评分。随后串行跑 baseline、prefix，各 2 步。旧实跑的脚本散落在多个目录，新入口会自动生成 Ray 缓存环境并传入两组作业。

## 看进度与接手重点

```bash
R="$HOME/ps-run/ab$JOB"
tail -n 5 "$R"/{times,head.log,smoke.log,service.log}
for m in baseline prefix; do
  test -s "$R/$m.jobid" || continue
  grep -E 'all initialize finished|prefix_sampling submission_step|step:[12] - |succeeded|failed' \
    "$R/$(cat "$R/$m.jobid").log" | tail -8
done
```

启动后按用户偏好每 45 分钟检查。若无 jobid，先看外层启动日志、build.log、head.log、smoke.log 和 *.submit，确认 Ray 作业状态后再决定是否重启。两组都成功后 [summarize.py](summarize.py) 生成 results.json，times 最后一行为 DONE。释放节点前确认用户对当前作业的要求和其他任务状态。

下一步优先验证重采样是否占用关键路径。分别记录每个任务的首采结束时间、最后一次重采样结束时间、真实生成 token 与回放轮数。服务端的 CALL 统计包含回放，不能直接当成解码轮数。若要证明 data efficiency，增加重复实验并按相同验证集和累计 GPU 小时比较。扩大训练规模或重新申请机器前先与用户确认。
