#!/usr/bin/env bash
# Sourced from a compute-node shell. Override these paths before launching.
umask 077
here30=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here30" rev-parse --show-toplevel)
export JOB=${SPUR_JOB_ID:-${SLURM_JOB_ID:-}}
if [[ ! $JOB =~ ^[0-9]+$ || $(hostname -s) == *slog* || $(hostname -s) == *login* ]]; then
    echo 'Run inside an allocated compute node (SPUR_JOB_ID or SLURM_JOB_ID required).' >&2
    return 1
fi
RUN_TAG=${RUN_TAG:-smol30-$JOB}
[[ $RUN_TAG =~ ^[A-Za-z0-9_-]+$ ]] || return 1
export B="$HOME/ps-run/$RUN_TAG"
export D="${LOCAL_ROOT:-/mnt/m2m_nobackup}/$USER-$RUN_TAG"
export W="$D/sm5"
shared=${PS_SHARED:-/shared_nfs/$USER/ps-run}
export CKPT_BASE="$shared/$RUN_TAG"
export SMOL_ROOT=${SMOL_ROOT:-$shared/data/smol27-v1}
export MODEL_SRC=${MODEL_SRC:-/shared_nfs/yuhan/models/Qwen3-Coder-30B-A3B-Instruct}
export SIF=${SIF:-$shared/smol27-cache-v1/gfx950-rocm714-torch212-1112/verl.sif}
export SMOL_AGENT_TIMEOUT=${SMOL_AGENT_TIMEOUT:-900}
