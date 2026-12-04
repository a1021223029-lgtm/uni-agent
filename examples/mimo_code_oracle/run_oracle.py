"""Run MiMo baseline and oracle verification without an LLM."""

import argparse
import copy
import json
from pathlib import Path
from uuid import uuid4

import ray
from datasets import load_dataset


class OracleEvalActor:
    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)

    async def run_single(self, task_config, mode, patch):
        import mimo_task  # noqa: F401 - register the task in each Ray worker

        from uni_agent.tasks import get_task

        instance_id = task_config["metadata"]["instance_id"]
        config = copy.deepcopy(task_config)
        config["run_oracle_solution"] = mode == "oracle"
        config["oracle_patch"] = patch
        try:
            result = await get_task(config).run()
            info = dict(result.extra_info)
            output = info.pop("test_output", "")
            info.pop("model_patch", None)
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_path = self.log_dir / f"{instance_id}-{mode}-{uuid4().hex}.log"
            log_path.write_text(output, encoding="utf-8")
            return {
                "instance_id": instance_id,
                "mode": mode,
                "status": "completed",
                "reward": result.reward,
                "verifier_returncode": info.get("verifier_returncode"),
                "base_ref": info.get("base_ref"),
                "test_duration": info.get("test_duration"),
                "log_path": str(log_path),
            }
        except Exception as exc:
            return {
                "instance_id": instance_id,
                "mode": mode,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True)
    parser.add_argument(
        "--patch-manifest", required=True, help="JSON mapping instance IDs to patch paths, relative to the manifest"
    )
    parser.add_argument("--result-path", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-missing-patches", action="store_true", help="Record tasks without a patch as skipped")
    args = parser.parse_args()
    if args.num_workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--num-workers and --limit must be positive")
    manifest_path = Path(args.patch_manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset = load_dataset("parquet", data_files=args.data_path, split="train")
    if args.limit is not None:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    jobs, skipped, seen = [], [], set()
    for row in dataset:
        task = row["extra_info"]["tools_kwargs"]["task"]
        instance_id = task["metadata"]["instance_id"]
        if instance_id in seen:
            raise ValueError(f"duplicate instance_id: {instance_id}")
        seen.add(instance_id)
        patch_name = manifest.get(instance_id)
        if not isinstance(patch_name, str) or not patch_name:
            if args.skip_missing_patches:
                skipped.append({"instance_id": instance_id, "status": "skipped", "reason": "no patch in manifest"})
                continue
            raise ValueError(f"{instance_id}: no patch path in manifest")
        patch = (manifest_path.parent / patch_name).read_text(encoding="utf-8")
        if not patch.strip():
            raise ValueError(f"{instance_id}: empty patch")
        jobs.extend((task, mode, patch if mode == "oracle" else "") for mode in ("baseline", "oracle"))
    if not jobs and not skipped:
        raise ValueError("No tasks selected")
    results = []
    if jobs:
        ray.init()
        try:
            workers = [
                ray.remote(max_concurrency=1)(OracleEvalActor).remote(args.log_dir)
                for _ in range(min(args.num_workers, len(jobs)))
            ]
            futures = [workers[i % len(workers)].run_single.remote(*job) for i, job in enumerate(jobs)]
            results = ray.get(futures)
        finally:
            ray.shutdown()
    results.extend(skipped)
    result_path = Path(args.result_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for result in results:
        print(json.dumps(result, ensure_ascii=False))
    if any(result["status"] == "error" for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
