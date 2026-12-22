# 接手任务：双机 16 卡依次跑两组各 100 步 RL

**当前进度为 0/100 和 0/100。** 用户要先跑完 baseline，再从同一个原始模型启动 Prefix。每次只跑一组，独占两个节点各 8 张 MI355X。不要把两组同时放到两台机器，也不要把 100 步均分。此前作业 455729 已释放，[单机两步实测](PILOT.md) 仅供排障。双机入口尚未在 GPU 上跑过。

**目标**是比较相同初始采样量下的验证集 Pass@1、总计算量和耗时。主结果画两张曲线，横轴分别为 RL 更新步数与累计 GPU 小时，纵轴均为同一验证集的 Pass@1。报告达到同一验证分数的成本，结果不支持时不要推算加速比。

## 训练和推理并行

- Qwen3.8-27B，Mini-SWE 2.2.8，SmolDataEnvs，Docker，思考关闭。使用 `colocate_async`，训练和推理共用 16 卡。训练 TP4、PP1、CP1、DP4，延用已跑通的单机 TP4，避免为 27B 增加跨机张量并行通信。
- **推理默认 TP2**，16 卡共 8 个副本。TP4 为 4 个副本，TP8 为 2 个副本。128 条会话均摊约 16、32、64 条每副本，实际活跃数随工具调用变化。TP8 有机会降低单条长序列 decode 延迟，但会减少副本并增加卡间通信。单机只实测过 TP2，没有 TP8 慢的证据。
- 若时间允许，在正式 baseline 前单独用相同 32 题、同模型、同并发做 TP2 与 TP8 的无更新小测，记录总 wall time、生成吞吐、P95、最慢会话、上下文溢出与 GPU 空闲时间。尽量交替重复，避免用一条异常轨迹定结论。没有稳定优势就保留 TP2。两组正式实验必须用同一个 TP。TP8 时核对每个副本的 8 张卡确实在同一台机器。此小测需要单独实现，下面的命令直接训练。
- 不做动态补采。每步 16 题 × 8 条，100 步共 1600 个题位、12800 次初采。两边均设 `fixed_rollout_budget=true`。只有 Prefix 开启重采样，k=1/2/6/7 分别重采 3/2/2/3 条，按 session 直接替换，失败保留原槽。过滤后有效行数可变。总请求、token 和 GPU 小时需要分别统计。

## 1. 先在共享 home 准备数据，不需要 GPU

登录 `chushi@crsuse2-slog-005.crusoe.amd.com`，在两节点可见的共享 home 下操作。保留现有工作区。

```bash
git clone --recurse-submodules -b codex/prefix-sampling-smol27-ab \
  https://github.com/a1021223029-lgtm/uni-agent.git uni-agent-ab100
cd uni-agent-ab100
export PAIR=smol27-v1-100-a
export EXP=examples/prefix_sampling/smol27
export BASE=/shared_nfs/chushi/ps-run/ab100/$PAIR
~/.local/bin/uv run --no-project --python 3.12 --with pyarrow==27.0.0 --with huggingface-hub==2.8.0 \
  "$EXP/prepare100.py" "$PAIR" --fetch
(cd "$BASE/data" && sha256sum -c manifest.sha256)
```

- 已核对 `/shared_nfs/chushi/ps-run/data/smol27-v1/ready`。从已去重的 train_hard.parquet 读 716 题，首轮沿用原打乱顺序，之后用固定种子抽取完整一轮和 168 题，构成 1600 行。两组共用一份文件，关闭 shuffle。716 道独立题，存在重复曝光。训练前看过滤日志，确认没有题因长度被丢掉。数据清理和交集说明见数据目录的 HANDOFF.md 及 ready/audit.json。
- eval.parquet 全部 144 题。训练与验证共需 209 个输入目录，交接时仅 48 个通过本地大小校验，**还缺 161 个**。准备脚本按 task.toml 从公开 bucket 拉缺项，出错后可重跑。若触发 1500 MiB 或 1000 文件的旧预取保护，核实容量和文件布局后再调整，禁止静默跳题。ready 生成后不重写。数据未下载完不要占用 GPU 等待。
- 验证在 step 0、20、40、60、80、100，各题一次且不走 Prefix。当前 runner 允许 train 和 eval。最终 test.parquet 的 250 题只在锁定方案后另行评测，需要单独扩展 test 输入和评分路径，不能当作验证集调参。题解和 tests 仅挂到评分容器。

## 2. 双机启动

拿到新的两节点资源后先确认归属、时限和 GPU 空闲。需要两台不同的主机、各 8 张卡，能互通 Ray、RCCL，登录用户的 Ray token 一致，节点内有 Docker、Apptainer、Git、uv。模型位于 `/shared_nfs/chushi/ps-run/models/Qwen3.8-27B`。训练镜像 `verlai/verl:rocm7.14_torch2.12_release_1112`。每台节点独立启动本地 Docker 服务，Unix socket 不能跨机共享。

**下面是两台计算节点各自执行的命令。** 若拿到两个独立单机 hold，先确认允许跨作业互通，再分别用 `spur exec <各自作业号> bash -lc '...'` 进入对应节点。若是一个双机分配，使用集群支持的逐节点入口，先确认 hostname 不同。不要对同一个 job 盲目连续执行两次 spur exec。两台节点在各自的持久 shell 中设置相同的 PAIR、ATTEMPT、MODE、INFER_TP，JOB 填本机所在分配，ROLE 分别填 head、worker。

```bash
cd ~/uni-agent-ab100
export PAIR=smol27-v1-100-a ATTEMPT=01 MODE=baseline INFER_TP=2
# 在各自节点设好 JOB 和 ROLE 后运行。两边近同时启动，head 等待 worker 加入。
: "${JOB:?填当前作业号}" "${ROLE:?一台设 head，另一台设 worker}"
bash examples/prefix_sampling/smol27/launch.sh "$JOB" "$ROLE" "$PAIR" "$ATTEMPT" "$MODE" "$INFER_TP"
```

[launch.sh](launch.sh) 仅传一个 JOB 参数会进入历史两步模式，**正式实验必须传六个参数**。脚本只打包 Git HEAD，改动需先提交并同步两台代码。每台节点都需要空间解包训练镜像和复制输入。脚本在临时副本中应用 verl 兼容改动，设置 Mini-SWE cwd，做 train 与 eval 的模拟工具调用，再检查 Ray 有两个 8 卡节点。只有 head 提交训练。若 head 的 Ray 自动选错网卡，核对 head/address、Ray node IP 和节点间路由。跨机连接未验证，先看两边 smoke、worker、head 日志。

**第二组**在 baseline 完成且核对 100 步、最终验证和 checkpoint 后，两台都改成 `MODE=prefix ATTEMPT=02`，保持 PAIR、INFER_TP 和 Git HEAD 不变，再执行相同六参数命令。若期间有重启，ATTEMPT 用未用过的编号。两组 checkpoint 目录隔离，Prefix 不加载 baseline 训练后的权重。脚本核对 baseline 完成标记、代码版本与推理 TP。

## 3. 监控、续训和验收

- 上次单机每步约 36 分钟，100 步约 60 小时。双机只增加并行资源，不能按耗时直接减半，且还有验证和保存。若作业限时 24 小时，安排多次续训。在第一次保存后验证一次恢复能力，提前核实共享存储配额。
- 日志目录为 `$BASE/$MODE/attempt-$ATTEMPT/{head,worker}`。看两侧 service.log 的实际会话、错误和轮数，以及 head 中 `$MODE.jobid` 对应的 Ray 日志。正式训练开始后按用户要求每 45 分钟检查。Ray job 成功和 step 100 均满足后才有 `$BASE/$MODE/complete`。若失败先检查是否仍有 Ray job，避免重复提交。脚本不执行 scancel，按用户当次要求处理分配。
- 每 5 步保存，最多保留最近 2 份 actor checkpoint。共享目录 `$BASE/$MODE/ckpts`。换节点用相同 PAIR、MODE、TP、新 ATTEMPT，目标总步数仍是 100。检查 latest_checkpointed_iteration.txt、global_step_N/data.pt、模型及优化器文件完整，确认首个恢复 step 是 N+1。若有损坏先退回完整 checkpoint。不要并发写同一组。普通 checkpoint 未显式保存 Prefix 控制器的 ratio、average、cooldown 或在途会话，恢复并非逐位等价。正式长跑前检查并记录这项偏差；若要求严格连续，先补控制器状态的保存和恢复。
- 导出每步训练 reward、初采数、重采数、替换数、过滤组数、有效行、timing_s/gen、timing_s/step 和验证 Pass@1。按实际成功更新 step 去重，重跑消耗另计。服务端 CALL 含回放，不能当作新生成 token。记录 prefill、decode、长尾、训练与验证分项耗时；GPU 小时按两台节点各自实际占用时长 × 8 累加，另报初始化、故障和重启开销。检查验证集确实覆盖 144 个 ID，超时和不可评分单列。
- [summarize.py](summarize.py) 仅供旧两步日志验证。下一位 agent 需在首个 checkpoint 前完善 100 步跨尝试汇总、验证覆盖和 token 统计，并检查训练后端的保存恢复。交接时没有申请或启动新的 GPU 作业。
