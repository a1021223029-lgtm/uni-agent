#!/usr/bin/env bash
# Run on the allocated MI355X compute node. Never cancel the allocation here.
set -euo pipefail
umask 077
job=${1:?pass the numeric Spur job ID}
[[ $job =~ ^[0-9]+$ ]] || exit 2
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rel=examples/prefix_sampling/smol27
D=/mnt/m2m_nobackup/chushi-ab$job
export R=/home/chushi/ps-run/ab$job W=$D/sm5
data=/shared_nfs/chushi/ps-run/data/smol27-v1
source_train=${TRAIN_SOURCE:-/home/chushi/ps-run/ab455729/train.parquet}
role=pilot
if (( $# > 1 )); then
    # Both nodes use the same attempt ID and node-local W. R holds per-node logs.
    [[ $# == 6 ]] || { echo "Expected JOB ROLE PAIR_ID ATTEMPT MODE INFER_TP" >&2; exit 2; }
    role=$2; pair=$3; attempt=$4; arm=$5; tp=$6
    [[ $role =~ ^(head|worker|solo)$ && $pair =~ ^[A-Za-z0-9_-]+$ && $attempt =~ ^[0-9]+$ ]]
    [[ $arm =~ ^(baseline|prefix)$ && $tp =~ ^(2|4|8)$ ]]
    base=/shared_nfs/chushi/ps-run/ab100/$pair
    shared=$base/$arm/attempt-$attempt
    mkdir -p "$shared"
    if [[ $arm == prefix && $role != solo ]]; then
        test -s "$base/baseline/complete" || { echo "Baseline has not finished 50 steps"; exit 1; }
    fi
    test ! -e "$base/$arm/complete"
    R=$shared/$role
    D=/mnt/m2m_nobackup/ab100-$arm-$attempt
    W=$D/sm5
    source_train="$base/data/train.parquet"
    test -f "$base/data/ready"
fi
test -r "$HOME/.ray/auth_token"
test -r "$data/ready/eval.parquet"
test -r "$source_train"
test "$(git -C "$root/verl" rev-parse HEAD)" = 769b3e600203af5257caad7b7cdb4588b75e4e2e
# Refuse reuse of previous runs and their log files.
mkdir "$R"
mkdir -p "$R/wandb"
mkdir "$D"
mkdir -p "$W"/{repo/verl,sock,tools,tmp} "$D/harness"
cd "$D"
git -C "$root" rev-parse HEAD > "$R/revision"
git -C "$root" -c core.autocrlf=false archive HEAD | tar -xf - -C "$W/repo"
git -C "$root/verl" -c core.autocrlf=false archive HEAD | tar -xf - -C "$W/repo/verl"
here="$W/repo/$rel"
(cd "$W/repo/verl" && git -c core.autocrlf=false apply --unidiff-zero "$here/verl-compat.patch")
cp "$here/../smoldataenvs/smolclient.py" "$W/repo/uni_agent/"
cp "$here/../smoldataenvs/bridge.py" "$W/tools/"
sed '/env_cfg\["timeout"\] = DEFAULT_ACTION_TIMEOUT/a\        env_cfg["cwd"] = "/workdir"' \
    "$W/repo/examples/mini_swe_agent/run_agent.py" > "$W/tools/run_agent.py"
grep -Fq 'env_cfg["cwd"] = "/workdir"' "$W/tools/run_agent.py"
cp "$source_train" "$R/train.parquet"
if [[ $role == pilot ]]; then
    echo "862c8959ecf3fcb59b8967b65008ba316f025eb7476163b62e8ccd2b1da893b4  $R/train.parquet" | sha256sum -c -
else
    (cd "$base/data" && sha256sum -c manifest.sha256)
    cmp "$source_train" "$R/train.parquet"
    printf '%s\n' "$tp" >> "$R/revision"
    hostname > "$R/hostname"
fi
cp -r "$data/inputs" "$W/inputs"

# Copy a standalone interpreter, never install packages into a shared Python.
export UV_PYTHON_INSTALL_DIR="$D/python" UV_PYTHON_BIN_DIR="$D/bin"
uv python install 3.12.16
py=$(uv python find --managed-python 3.12.16)
prefix=$(realpath "$(dirname "$py")/..")
cp -a "$prefix" harness/mini
test ! -L harness/mini
ln -sfn python3.12 harness/mini/bin/python
uv pip install --python "$py" --target "$D/packages" --link-mode copy -r "$here/../smoldataenvs/mini-requirements.txt"
cp -r packages/. harness/mini/lib/python3.12/site-packages/
chmod -R a+rX harness/mini "$W/tools" "$W/inputs"
uv venv --python "$py" "$W/svc"
uv pip install --python "$W/svc/bin/python" aiohttp==3.14.5
docker pull "$(sed -n 's/^IMG = "\(.*\)"$/\1/p' "$here/../smoldataenvs/service.py")" > "$R/pull.log"
export APPTAINER_TMPDIR=$D APPTAINER_CACHEDIR=$D/cache
netdev=$(ip -o -4 route show default | awk '{print $5; exit}')
[[ -n "$netdev" ]] || { echo "Cannot determine default network interface" >&2; exit 1; }
apptainer build --sandbox image docker://verlai/verl:rocm7.14_torch2.12_release_1112 > "$R/build.log" 2>&1

inside=(apptainer exec --cleanenv --bind "$W:$W" --bind "$W/tmp:/tmp"
    --bind /shared_nfs/chushi/ps-run:/shared_nfs/chushi/ps-run --bind "$R:$R"
    --env "SPUR_JOB_ID=$job" --env "W=$W" --env "R=$R"
    --env "PYTHONPATH=$W/repo:$W/repo/verl" --pwd "$W/repo"
    --env "GLOO_SOCKET_IFNAME=$netdev" --env "NCCL_SOCKET_IFNAME=$netdev" --env "TP_SOCKET_IFNAME=$netdev"
    # ionic RoCE GID index 1 (not link-local index 0) for NCCL across nodes
    --env "NCCL_IB_HCA=ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7"
    --env "NCCL_IB_GID_INDEX=1"
    # force same-index RoCE rail pairing across nodes
    --env "NCCL_CROSS_NIC=0")
if [[ $role != pilot ]]; then inside+=(--env "PAIR_ID=$pair" --env "INFER_TP=$tp"); fi
if [[ $role == solo ]]; then
    inside+=(--env "SOLO_RUN=1" --env "ENABLE_MTP=True"
        --env "VLLM_ROCM_USE_AITER=1"
        --env "PS_CACHE_ROOT=$W/compile-cache/gfx950-rocm714-torch212-1112"
        --env "WANDB_MODE=${WANDB_MODE:-offline}" --env "WANDB_DIR=$R/wandb")
fi
inside+=(image)
"$W/svc/bin/python" -u "$here/../smoldataenvs/service.py" > "$R/service.log" 2>&1 &
svc=$!
if [[ $role != pilot ]]; then
    trap 'kill "$svc" 2>/dev/null || true' EXIT
    for i in {1..60}; do [[ -S $W/episode.sock ]] && break; sleep 1; done
    "${inside[@]}" bash "$here/run.sh" smoke > "$R/smoke.log" 2>&1
    if [[ $role == worker ]]; then
        for i in {1..360}; do [[ -s $shared/head/address ]] && break; sleep 5; done
        cmp "$R/revision" "$shared/head/revision"
        ! cmp -s "$R/hostname" "$shared/head/hostname" || exit 1
        export APPTAINERENV_HEAD_IP
        APPTAINERENV_HEAD_IP=$(cat "$shared/head/address")
        "${inside[@]}" bash "$here/run.sh" worker > "$R/worker.log" 2>&1 &
        worker=$!
        trap 'kill "$worker" "$svc" 2>/dev/null || true' EXIT
        while [[ ! -e $shared/stop ]]; do kill -0 "$worker" "$svc"; sleep 15; done
        exit 0
    fi
    if [[ $role == head && $arm == prefix ]]; then cmp "$base/baseline/complete" "$R/revision"; fi
fi
"${inside[@]}" bash "$here/run.sh" head > "$R/head.log" 2>&1 &
head_pid=$!
trap 'kill "$head_pid" "$svc" 2>/dev/null || true' EXIT
for attempt in {1..120}; do
    kill -0 "$head_pid" "$svc"
    if [[ -S $W/episode.sock ]] && grep -q 'Ray runtime started' "$R/head.log"; then break; fi
    sleep 2
done
test -S "$W/episode.sock"
grep -q 'Ray runtime started' "$R/head.log"
if [[ $role == head || $role == solo ]]; then
    trap 'touch "$shared/stop"; kill "$head_pid" "$svc" 2>/dev/null || true' EXIT
    "${inside[@]}" /opt/venv/bin/python -c 'import ray; print(ray.util.get_node_ip_address())' > "$R/address.tmp"
    mv "$R/address.tmp" "$R/address"
    "${inside[@]}" bash "$here/run.sh" wait_cluster
    date -u >> "$R/times"
    "${inside[@]}" bash "$here/run.sh" "$arm" > "$R/$arm.run" 2>&1
    log="$R/$(cat "$R/$arm.jobid").log"
    grep -q succeeded "$R/$arm.run"
    grep -q 'step:50 - ' "$log"
    date -u >> "$R/times"
    cp "$R/revision" "$base/$arm/complete"
    exit 0
fi
"${inside[@]}" bash "$here/run.sh" smoke > "$R/smoke.log" 2>&1
for mode in baseline prefix; do
    date -u >> "$R/times"
    "${inside[@]}" bash "$here/run.sh" "$mode" > "$R/$mode.run" 2>&1
    grep -q succeeded "$R/$mode.run"
    grep -q 'step:2 - ' "$R/$(cat "$R/$mode.jobid").log"
    date -u >> "$R/times"
done
python3 "$here/summarize.py" "$R"
echo DONE >> "$R/times"
