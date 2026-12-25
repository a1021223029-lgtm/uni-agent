#!/usr/bin/env bash
# Host entry point. Only the pilot skips weight updates.
set -euo pipefail
select_mode() {
    MODE=${1:-}
    case "$MODE" in
        baseline) PREFIX=False; VALIDATE=False; rollout_only=0; data=full ;;
        prefix)   PREFIX=True;  VALIDATE=False; rollout_only=0; data=full ;;
        pilot)    PREFIX=True;  VALIDATE=True;  rollout_only=1; data=train ;;
        *) echo "Usage: bash run.sh {baseline|prefix|pilot} [Hydra overrides...]" >&2; exit 2 ;;
    esac
}

# The CPU test sources only the mode selector.
[[ ${BASH_SOURCE[0]} == "$0" ]] || return 0
select_mode "$@"
shift
source "$(dirname "$0")/config.sh"
source "$here30/runtime/node.sh"

# One job owns all eight GPUs, the sandbox socket and the local Ray ports.
exec 9>"/tmp/ps30-$USER-$JOB.lock"
flock -n 9 || { echo "Already running on job $JOB" >&2; exit 1; }
prepare_node
create_run
start_sandbox
run_container "$@"
touch "$R/done"
