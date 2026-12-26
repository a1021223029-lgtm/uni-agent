#!/usr/bin/env bash
# Host entry point. Only the pilot skips weight updates.
set -euo pipefail
select_mode() {
    MODE=${1:-}
    case "$MODE" in
        baseline|greso) PREFIX=False; VALIDATE=False; rollout_only=0; data=full ;;
        prefix)   PREFIX=True;  VALIDATE=False; rollout_only=0; data=full ;;
        pilot)    PREFIX=True;  VALIDATE=True;  rollout_only=1; data=train ;;
        *) echo "Usage: bash run.sh {baseline|greso|prefix|pilot} [--resume PATH | --resume-legacy PATH] [Hydra overrides...]" >&2; exit 2 ;;
    esac
}

# The CPU test sources only the mode selector.
[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0
select_mode "$@"
shift
source "$(dirname "$0")/config.sh"
source "$here30/runtime/node.sh"

# Validate before staging or creating a new run. Keep the old checkpoint read-only.
resume_source=
resume_kind=none
if [[ ${1:-} == --resume || ${1:-} == --resume-legacy ]]; then
    [[ $MODE != pilot && -n ${2:-} ]] || { echo "Resume requires baseline/greso/prefix and a checkpoint path" >&2; exit 2; }
    if [[ $MODE == greso && $1 == --resume-legacy ]]; then
        echo "GRESO needs its own data.pt with selector state" >&2
        exit 2
    fi
    resume_kind=full
    options=()
    if [[ $1 == --resume-legacy ]]; then
        resume_kind=legacy
        options+=(--legacy)
        echo "Legacy resume: optimizer, LR scheduler and RNG will be reset." >&2
    fi
    resume_source=$(python3 "$here30/runtime/checkpoint.py" "$2" "$MODE" "${options[@]}")
    shift 2
fi
for arg in "$@"; do
    case "$arg" in
        --*|*trainer.resume_*|*actor.checkpoint.save_contents=*|*actor.checkpoint.load_contents=*|*optim.use_checkpoint_opt_param_scheduler=*)
            echo "Use --resume PATH or --resume-legacy PATH immediately after the mode." >&2
            exit 2 ;;
    esac
done

# One job owns all eight GPUs, the sandbox socket and the local Ray ports.
exec 9>"/tmp/ps30-$USER-$JOB.lock"
flock -n 9 || { echo "Already running on job $JOB" >&2; exit 1; }
prepare_node
create_run
start_sandbox
run_container "$@"
touch "$R/done"
