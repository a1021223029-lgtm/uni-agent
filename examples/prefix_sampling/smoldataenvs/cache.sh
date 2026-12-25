export PS_CACHE_ROOT=${PS_CACHE_ROOT:-/shared_nfs/chushi/ps-run/compile-cache/gfx950-rocm714-torch212-1112}
export VLLM_CACHE_ROOT="$PS_CACHE_ROOT/vllm"
export VLLM_DISABLE_COMPILE_CACHE=0
export TORCHINDUCTOR_CACHE_DIR="$PS_CACHE_ROOT/inductor"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TRITON_CACHE_DIR="$PS_CACHE_ROOT/triton"
export TORCH_EXTENSIONS_DIR="$PS_CACHE_ROOT/torch_extensions"
export AITER_JIT_DIR="$PS_CACHE_ROOT/aiter"
export MIOPEN_USER_DB_PATH="$PS_CACHE_ROOT/miopen/db"
export MIOPEN_CUSTOM_CACHE_DIR="$PS_CACHE_ROOT/miopen/cache"
(umask 077; mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" \
  "$TORCH_EXTENSIONS_DIR" "$AITER_JIT_DIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR")
# Ray job submit reads the YAML before returning. Keep the original private runtime env intact.
cache_env=$(mktemp /tmp/ps-ray-cache.XXXXXXXX.yaml)
trap 'rm -f -- "$cache_env"' EXIT
"$TRAIN_PYTHON" - "$RUNTIME_ENV" "$cache_env" <<'PY_CACHE'
import os, sys, yaml
with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f) or {}
keys = ("W", "VLLM_CACHE_ROOT", "VLLM_DISABLE_COMPILE_CACHE", "TORCHINDUCTOR_CACHE_DIR",
        "TORCHINDUCTOR_FX_GRAPH_CACHE", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR",
        "AITER_JIT_DIR", "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR")
cfg.setdefault("env_vars", {}).update({k: os.environ[k] for k in keys})
with open(sys.argv[2], "w") as f:
    yaml.safe_dump(cfg, f)
PY_CACHE
export RUNTIME_ENV="$cache_env"
echo "Shared compile cache: $PS_CACHE_ROOT"
