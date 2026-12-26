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

unset RESUME_FROM RESUME_KIND
source examples/prefix_sampling/smol30/run.sh
for MODE in baseline prefix greso pilot; do
    select_mode "$MODE"
    export MODE PREFIX VALIDATE
    bash examples/prefix_sampling/smol30/train.sh > "$tmp/$MODE" 2>"$tmp/trace" || {
        tail "$tmp/trace" >&2
        exit 1
    }
    grep -Fxq '++trainer.resume_mode=disable' "$tmp/$MODE"
    grep -Fxq '++actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]' "$tmp/$MODE"
    grep -Fxq "++actor_rollout_ref.rollout.custom.agent_framework.prefix_sampling=$PREFIX" "$tmp/$MODE"
    grep -Fxq '++algorithm.norm_adv_by_std_in_grpo=False' "$tmp/$MODE"
    grep -Fxq 'actor_rollout_ref.actor.ppo_mini_batch_size=64' "$tmp/$MODE"
    grep -Fxq '++actor_rollout_ref.rollout.custom.agent_framework.fixed_rollout_budget=True' "$tmp/$MODE"
    grep -Fxq '++trainer.total_training_steps=100' "$tmp/$MODE"
    case $MODE in
        baseline) [[ $PREFIX:$VALIDATE:$rollout_only:$data == False:False:0:full ]] ;;
        greso)
            [[ $PREFIX:$VALIDATE:$rollout_only:$data == False:False:0:full ]]
            grep -Fxq '++actor_rollout_ref.rollout.custom.agent_framework.greso=True' "$tmp/greso" ;;
        prefix) [[ $PREFIX:$VALIDATE:$rollout_only:$data == True:False:0:full ]] ;;
        pilot) [[ $PREFIX:$VALIDATE:$rollout_only:$data == True:True:1:train ]] ;;
    esac
done
diff -u <(sed 's/ps30_baseline/ps30_prefix/g;s/prefix_sampling=False/prefix_sampling=True/g' "$tmp/baseline") "$tmp/prefix"
bash examples/prefix_sampling/smol30/train.sh ++trainer.total_training_steps=2 >"$tmp/custom" 2>"$tmp/trace"
grep -Fxq ++trainer.total_training_steps=2 "$tmp/custom"
[[ $(cat "$tmp/expected_steps") == 2 ]]
for MODE in baseline prefix greso; do
    select_mode "$MODE"
    export MODE PREFIX VALIDATE RESUME_FROM=/ps30_resume/global_step_5
    for RESUME_KIND in full legacy; do
        if [[ $MODE == greso && $RESUME_KIND == legacy ]]; then continue; fi
        export RESUME_KIND
        out="$tmp/$MODE-$RESUME_KIND"
        bash examples/prefix_sampling/smol30/train.sh >"$out" 2>"$tmp/trace"
        grep -Fxq '++trainer.resume_mode=resume_path' "$out"
        grep -Fxq "++trainer.resume_from_path=$RESUME_FROM" "$out"
        grep -Fxq '++actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]' "$out"
        expected='[model,optimizer,extra,hf_model]'
        if [[ $RESUME_KIND == legacy ]]; then
            expected='[model,hf_model]'
        else
            grep -Fxq '++actor_rollout_ref.actor.optim.use_checkpoint_opt_param_scheduler=True' "$out"
        fi
        grep -Fxq "++actor_rollout_ref.actor.checkpoint.load_contents=$expected" "$out"
    done
done
if bash examples/prefix_sampling/smol30/train.sh ++trainer.total_training_steps=5 >"$tmp/bad" 2>&1; then
    echo "Accepted a checkpoint at the target step" >&2
    exit 1
fi
echo "Native launcher arguments verified"
