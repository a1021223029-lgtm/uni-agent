"""Run the standard oracle runner with MiMo patches and task registration."""

import argparse
import json
import sys
from pathlib import Path

# Allow running this example directly, without installing the examples directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.inference import parallel_run_oracle as runner  # noqa: E402


class MiMoOracleEvalActor(runner.OracleEvalActor):
    async def run_single(self, task_config):
        import mimo_task  # noqa: F401 - register the task in every Ray worker

        result = await super().run_single(task_config)
        result["mode"] = "oracle" if task_config["run_oracle_solution"] else "baseline"
        if result["status"] == "completed":
            result["reward"] = float(result["solved"])
        return result


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mode", choices=("baseline", "oracle"), default="oracle")
    parser.add_argument("--patch-manifest", help="JSON mapping instance IDs to patch paths")
    args, remaining = parser.parse_known_args()
    if args.mode == "oracle" and not args.patch_manifest:
        parser.error("--patch-manifest is required in oracle mode")
    manifest_path = Path(args.patch_manifest).resolve() if args.patch_manifest else None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path else {}
    prepare_task = runner._prepare_task

    def prepare_mimo_task(sample, resolver):
        config = prepare_task(sample, resolver)
        config["run_oracle_solution"] = args.mode == "oracle"
        if args.mode == "oracle":
            instance_id = config["metadata"]["instance_id"]
            patch_name = manifest.get(instance_id)
            if not isinstance(patch_name, str) or not patch_name:
                raise RuntimeError(f"{instance_id}: no patch path in manifest")
            patch = (manifest_path.parent / patch_name).read_text(encoding="utf-8")
            if not patch.strip():
                raise RuntimeError(f"{instance_id}: empty patch")
            config["oracle_patch"] = patch
        return config

    # Reuse the upstream CLI and Ray loop with MiMo-specific preparation and registration.
    runner._prepare_task = prepare_mimo_task
    runner.OracleEvalActor = MiMoOracleEvalActor
    sys.argv = [sys.argv[0], *remaining]
    runner.main()


if __name__ == "__main__":
    main()
