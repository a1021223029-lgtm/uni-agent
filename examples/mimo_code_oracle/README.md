# MiMo Code oracle verification

This example adapts Xiaomi's MiMo Code tasks to Uni-Agent and checks the original mimoagent verifier without an LLM. Each task runs in two fresh Uni-Agent Docker sandboxes: the unchanged baseline and a reference repair. Both use the same MiMo `test_patch` and `test_command`. This is a verifier smoke test, not a verl training run.

## Data and reference patches

The [MiMo Code dataset](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss) contains test patches, not gold repair patches. Obtain a trustworthy repair separately, record its source, and verify that it applies to the task's base. A passing test alone does not establish that a repair is the dataset's official gold patch.

The converter preserves `instance_json` and wraps it as `extra_info.tools_kwargs.task`; it maps image aliases using the dataset's `image-mapping.jsonl`. Reference patches are kept out of the converted Parquet and supplied only to the oracle runner through a separate JSON manifest. Never include repair patches in model-visible prompts, training datasets, or agent-accessible files.

## Reproduce the single-task experiment

From the repository root, use Python 3.12 and an isolated environment with pip. Docker must be available. The recorded run used Uni-Agent commit `b2bbf83b0ee54fe31d68f4363ddb8aba72fe9913` and [mimoagent](https://github.com/XiaomiMiMo/mimoagent) commit `c3df8469f250b15e7906487a6d52be4c1827a509`; other versions have not been checked.

```bash
export WORK_DIR="$HOME/mimo-oracle-example"
mkdir -p "$WORK_DIR"
python -m pip install -e . 'ray[default]' datasets huggingface_hub
git clone https://github.com/XiaomiMiMo/mimoagent.git "$WORK_DIR/mimoagent"
git -C "$WORK_DIR/mimoagent" checkout c3df8469f250b15e7906487a6d52be4c1827a509
python -m pip install -e "$WORK_DIR/mimoagent"
```

If your environment was created without `pip`, use `uv pip install --python /path/to/python` for the two install commands instead. Verify Docker with `docker version`.

Download the data and image mapping at the recorded revision:

```bash
hf download XiaomiMiMo/MiMo-V2.6-RL-oss code.parquet image-mapping.jsonl \
  --repo-type dataset --revision e8e81e4945270b6212204bad99de1e598f7fb077 \
  --local-dir "$WORK_DIR/data"
```

Obtain the full upstream [Vault Action PR #299](https://github.com/hashicorp/vault-action/pull/299), and extract its `action.yml` and `src/action.js` changes as the reference repair. The MiMo hidden tests remain separate:

```bash
curl -fsSL https://github.com/hashicorp/vault-action/pull/299.diff -o "$WORK_DIR/upstream.diff"
python - "$WORK_DIR" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
parts = (root / "upstream.diff").read_text().split("diff --git ")
selected = [p for p in parts[1:] if p.startswith(("a/action.yml b/action.yml\n", "a/src/action.js b/src/action.js\n"))]
if len(selected) != 2:
    raise SystemExit("Expected both upstream production code changes")
(root / "oracle.diff").write_text("".join("diff --git " + p for p in selected))
(root / "patches.json").write_text(json.dumps({"format-code-task-001457": "oracle.diff"}, indent=2))
PY
```

Convert the task and run both modes:

```bash
python examples/mimo_code_oracle/prepare_data.py \
  --data-path "$WORK_DIR/data/code.parquet" --image-map "$WORK_DIR/data/image-mapping.jsonl" \
  --instance-id format-code-task-001457 --output "$WORK_DIR/tasks.parquet"

python examples/mimo_code_oracle/run_oracle.py --mode baseline \
  --data-path "$WORK_DIR/tasks.parquet" --result-path "$WORK_DIR/baseline.json" \
  --log-dir "$WORK_DIR/logs" --num-workers 1 --concurrency 1

python examples/mimo_code_oracle/run_oracle.py --mode oracle --patch-manifest "$WORK_DIR/patches.json" \
  --data-path "$WORK_DIR/tasks.parquet" --result-path "$WORK_DIR/oracle.json" \
  --log-dir "$WORK_DIR/logs" --num-workers 1 --concurrency 1
```

The manifest maps instance IDs to patch files relative to the manifest. Every selected oracle task must have a nonempty patch; baseline mode does not require a manifest. The runner reuses `examples/inference/parallel_run_oracle.py` for Ray scheduling, logging and results. Check `status` as well as `reward`: a baseline reward of 0 is expected, while an `error` means the test did not complete. Each result's `log_id` identifies its verifier log under `--log-dir`. Retain the dataset revision, image digest, patch source and dependency versions for reproducibility.

## Recorded result

On 2026-12-04, task `format-code-task-001457`, image digest `sha256:7a523a89ba9f651aa83dbee63d3bdc943e597ceea6697bd55e2df982e29932db`, and base `67281159dfa7c251b824d2aad468b4d7c41c1ccc` produced:

| Mode | Reward | Verifier exit code | Tests |
| --- | ---: | ---: | --- |
| Baseline | 0 | 1 | 24 passed, 2 failed |
| Reference repair | 1 | 0 | 26 passed |

The recorded experiment used Uni-Agent task registration and Docker sandbox with mimoagent's Code verifier. It validates one task; it does not establish full-dataset coverage or end-to-end reward delivery to verl.
