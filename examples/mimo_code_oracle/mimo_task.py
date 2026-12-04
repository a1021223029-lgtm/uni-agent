"""Run the MiMo Code verifier in a Uni-Agent Docker sandbox."""

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from mimoagent.environments.datasets.opensource_code import OpenSourceCodeEnvironment
from pydantic import Field

from uni_agent.tasks import Task, TaskConfig, TaskResult
from uni_agent.tasks.registry import register_task


class MiMoTaskConfig(TaskConfig):
    name: str = "mimo_oracle"
    run_oracle_solution: bool = False
    oracle_patch: str = Field(default="", exclude=True)


class SandboxAdapter:
    """Bridge mimoagent's synchronous environment API to the async sandbox."""

    def __init__(self, sandbox, loop):
        self.sandbox, self.loop = sandbox, loop
        self.config = SimpleNamespace(answer_leak_blocklist=None)

    def start(self):
        pass  # The Uni-Agent sandbox is already running.

    def execute(self, command, cwd="", timeout=None):
        future = asyncio.run_coroutine_threadsafe(
            self.sandbox.exec_shell(command, workdir=cwd or None, timeout=timeout), self.loop
        )
        result = future.result()
        if result.exit_code == -1:
            raise TimeoutError(result.stderr or "sandbox command timed out")
        return {"returncode": result.exit_code, "output": result.stdout + result.stderr}

    def copy_to(self, src_path, dest_path, **kwargs):
        future = asyncio.run_coroutine_threadsafe(
            self.sandbox.write_file(dest_path, Path(src_path).read_bytes()), self.loop
        )
        future.result()


@register_task("mimo_oracle")
class MiMoOracleTask(Task):
    config_model = MiMoTaskConfig

    async def run(self):
        instance = json.loads(self.config.metadata["instance_json"])
        async with self.build_sandbox() as sandbox:
            adapter = SandboxAdapter(sandbox, asyncio.get_running_loop())
            return await asyncio.to_thread(self._score, adapter, instance)

    def _score(self, adapter, instance):
        env = OpenSourceCodeEnvironment(adapter, instance)
        env.anti_hack_cleanup = True
        env.setup_environment()
        base_ref = env._base_ref
        if self.config.run_oracle_solution:
            if not self.config.oracle_patch.strip():
                raise ValueError("Oracle mode requires a nonempty repair patch")
            env.copy_text_to(self.config.oracle_patch, "/tmp/mimo_oracle.patch")
            applied = env.execute(
                "git apply --check /tmp/mimo_oracle.patch && git apply /tmp/mimo_oracle.patch",
                cwd=instance["cwd"],
            )
            if applied["returncode"]:
                raise RuntimeError(f"Oracle patch apply failed: {applied['output']}")
        reward, output, info = env.calculate_reward()
        if info.get("error_category") or info.get("transport_error") or "verifier_returncode" not in info:
            raise RuntimeError(f"MiMo verifier error: {info}\n{output[-2000:]}")
        logging.getLogger(__name__).info(
            "base_ref=%s verifier_returncode=%s\nMiMo verifier output:\n%s",
            base_ref,
            info["verifier_returncode"],
            output,
        )
        return TaskResult(
            reward=reward,
            finished=True,
            extra_info={**info, "base_ref": base_ref, "eval_execution_time": info.get("test_duration")},
        )
