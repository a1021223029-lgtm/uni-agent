#!/usr/bin/env bash
# Run from any directory. Capture the real native launcher argv without starting Ray.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export B=$tmp W=$tmp R=$tmp CKPT_BASE=$tmp TRAIN_PYTHON=/opt/venv/bin/python
export RUNTIME_ENV=$tmp/env.yaml
cat > "$tmp/ray" <<'RAY'
#!/usr/bin/env bash
printf '%s\n' "$@"
RAY
chmod +x "$tmp/ray"
export PATH="$tmp:$PATH"

source examples/prefix_sampling/smol30/run.sh
for MODE in baseline prefix pilot; do
    select_mode "$MODE"
    export MODE PREFIX VALIDATE
    bash examples/prefix_sampling/smol30/train.sh > "$tmp/$MODE" 2>"$tmp/trace" || {
        tail "$tmp/trace" >&2
        exit 1
    }
    grep -Fxq "++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=$PREFIX" "$tmp/$MODE"
    grep -Fxq '++algorithm.norm_adv_by_std_in_grpo=False' "$tmp/$MODE"
    grep -Fxq 'actor_rollout_ref.actor.ppo_mini_batch_size=64' "$tmp/$MODE"
    grep -Fxq '++actor_rollout_ref.rollout.custom.agent_framework.fixed_rollout_budget=True' "$tmp/$MODE"
    grep -Fxq '++trainer.total_training_steps=100' "$tmp/$MODE"
    case $MODE in
        baseline) [[ $PREFIX:$VALIDATE:$rollout_only:$data == False:False:0:full ]] ;;
        prefix) [[ $PREFIX:$VALIDATE:$rollout_only:$data == True:False:0:full ]] ;;
        pilot) [[ $PREFIX:$VALIDATE:$rollout_only:$data == True:True:1:train ]] ;;
    esac
done
diff -u <(sed 's/ps30_baseline/ps30_prefix/g;s/prefix_sampling=False/prefix_sampling=True/g' "$tmp/baseline") "$tmp/prefix"
bash examples/prefix_sampling/smol30/train.sh ++trainer.total_training_steps=2 >"$tmp/custom" 2>"$tmp/trace"
grep -Fxq ++trainer.total_training_steps=2 "$tmp/custom"
[[ $(cat "$tmp/expected_steps") == 2 ]]
echo "Native launcher arguments verified"
