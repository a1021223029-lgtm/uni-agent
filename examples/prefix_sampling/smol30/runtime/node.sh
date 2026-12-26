#!/usr/bin/env bash
# Host only. Functions share paths from config.sh and mode flags from run.sh.
prepare_node() {
    if [[ ! -s "$HOME/.ray/auth_token" ]]; then
        echo "Missing Ray token in ~/.ray/auth_token" >&2
        exit 1
    fi
    mkdir -p "$B"
    cd "$B"
    exec 8>"$B/prepare.lock"
    flock -n 8 || { echo 'Another run owns this directory' >&2; exit 1; }
    if [[ ! -s "$D/staged" ]]; then
        uv run --no-project --python 3.12 --with pyarrow python "$here30/data/prep.py"
        bash "$here30/runtime/stage.sh"
    fi
    local revision verl_revision node
    read -r revision verl_revision node < "$D/staged"
    if [[ $node != "$(hostname -s)" || $revision != "$(git -C "$repo" rev-parse HEAD)" ]]; then
        echo "Node or revision changed. Set a fresh RUN_TAG before staging." >&2
        exit 1
    fi
    if [[ $MODE == greso ]]; then
        python3 "$here30/runtime/prepare_greso.py" "$W/repo"
    fi
}

create_run() {
    export R="$B/$MODE-$(date +%s)"
    mkdir "$R"
    cp "$B/$data.parquet" "$R/train.parquet"
    if [[ -n $resume_source ]]; then
        printf '%s\n' "$resume_source" >"$R/resumed_from"
        echo "Resume ($resume_kind): $resume_source"
    fi
    echo "$R" >"$B/$MODE.latest"
    echo "Logs: $R"
    exec >"$R/launch.log" 2>&1
    date
    cat "$D/staged"
}

stop_sandbox() {
    kill "$sandbox_pid" 2>/dev/null || true
    wait "$sandbox_pid" 2>/dev/null || true
}

start_sandbox() {
    local runner="$W/repo/examples/prefix_sampling/smoldataenvs/service.py"
    SMOL_RUN_AS_HOST=1 "$W/svc/bin/python" -u "$runner" >"$R/service.log" 2>&1 &
    sandbox_pid=$!
    trap stop_sandbox EXIT
    for _ in {1..60}; do
        kill -0 "$sandbox_pid"
        [[ -S $W/episode.sock ]] && return 0
        sleep 1
    done
    echo "Sandbox did not start. See $R/service.log" >&2
    return 1
}

run_container() {
    local netdev tmp
    netdev=$(ip -o -4 route show default | awk '{print $5; exit}')
    tmp="$W/tmp/${R##*/}"
    mkdir "$tmp"
    mkdir -p "$CKPT_BASE"
    if [[ $MODE == pilot ]]; then
        python3 "$here30/runtime/pilot.py" "$W/repo/verl/verl/trainer/ppo/v1/trainer_base.py"
    fi
    local -a resume_args=()
    if [[ -n $resume_source ]]; then
        # Bind a stable path even when the new allocation has a different CKPT_BASE.
        local target="/ps30_resume/${resume_source##*/}"
        resume_args=(--bind "$resume_source:$target:ro" --env "RESUME_FROM=$target" --env "RESUME_KIND=$resume_kind")
    fi
    apptainer exec "${resume_args[@]}" --cleanenv --pwd "$W/repo" \
        --bind "$W:$W" --bind "$B:$B" --bind "$CKPT_BASE:$CKPT_BASE" \
        --bind "$HOME/.ray/auth_token:$HOME/.ray/auth_token:ro" --bind "$tmp:/tmp" \
        --env "B=$B" --env "R=$R" --env "W=$W" --env "CKPT_BASE=$CKPT_BASE" \
        --env "MODE=$MODE" --env "PREFIX=$PREFIX" --env "VALIDATE=$VALIDATE" \
        --env "PS30_ROLLOUT_ONLY=$rollout_only" --env "SPUR_JOB_ID=$JOB" \
        --env AMD_CPU_AFFINITY=0 --env VLLM_ROCM_USE_AITER=0 --env VLLM_ROCM_USE_AITER_RMSNORM=0 \
        --env "GLOO_SOCKET_IFNAME=$netdev" --env "NCCL_SOCKET_IFNAME=$netdev" \
        "$D/image.sif" bash "$W/repo/examples/prefix_sampling/smol30/runtime/container.sh" "$@"
}
