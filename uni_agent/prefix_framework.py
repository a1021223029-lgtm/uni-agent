"""Opt-in Uni-Agent framework for within-group session replacement."""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from dataclasses import dataclass

from uni_agent.framework import framework as fw
from uni_agent.prefix_sampling import Plan, PrefixSampler

logger = logging.getLogger(__name__)


@dataclass
class _Capture:
    plan: Plan | None
    trace: list | None = None


# A Ray framework actor can have many batches and harnesses in flight.
_capture: ContextVar[_Capture | None] = ContextVar("prefix_capture", default=None)


class _Gateway:
    """Keep replay metadata out of runner arguments, reward payloads, logs and TQ."""

    def __init__(self, manager):
        self.manager = manager

    async def create_session(self, session_id, **kwargs):
        capture = _capture.get()
        if capture is not None:
            kwargs["metadata"] = dict(kwargs.get("metadata") or {}, prefix_sampling={"plan": capture.plan})
        return await self.manager.create_session(session_id, **kwargs)

    async def finalize_session(self, session_id):
        trajectories = await self.manager.finalize_session(session_id)
        capture = _capture.get()
        if capture is not None:
            for trajectory in trajectories:
                trace = trajectory.extra_fields.pop("_ps_trace", None)
                if trace is not None:
                    capture.trace = trace
        return trajectories

    async def abort_session(self, session_id):
        return await self.manager.abort_session(session_id)


class PrefixFramework(fw.GatewayAgentFramework):
    """Selected by uni_agent.train. Validation uses upstream code."""

    @classmethod
    def _parse_framework_config(cls, config):
        kwargs = super()._parse_framework_config(config)

        af = config.actor_rollout_ref.rollout.custom.agent_framework
        kwargs.update(
            prefix_sampling=af.get("prefix_sampling", False),
            greso=af.get("greso", False),
            rollout_dispatch_size=af.get("rollout_dispatch_size", 0),
            trainer_mode=config.trainer.v1.trainer_mode,
        )
        return kwargs

    def __init__(
        self,
        gateway_manager,
        *,
        prefix_sampling=True,
        greso=False,
        rollout_dispatch_size=0,
        trainer_mode="sync",
        **kwargs,
    ):
        super().__init__(_Gateway(gateway_manager), **kwargs)
        self._n = int(self._rollout_config["n"])
        if type(prefix_sampling) is not bool:
            raise ValueError("Expected boolean prefix_sampling")
        if type(rollout_dispatch_size) is not int or rollout_dispatch_size < 0:
            raise ValueError("rollout_dispatch_size must be a nonnegative integer")
        self._prefix_sampler = PrefixSampler(self._n) if prefix_sampling else None
        self._greso = greso
        self._dispatch_size = rollout_dispatch_size
        self._trainer_mode = trainer_mode

    async def generate_sequences(self, prompts):
        if fw.tu.get(prompts, "validate", False):
            return await super().generate_sequences(prompts)
        step = fw.tu.get(prompts, "global_steps")
        stats = await self._run_batch_rollouts(prompts, global_steps=step, partition_id="train", num_sessions=self._n)
        # An async update can combine terminal groups from multiple submissions.
        # Only its trainer-side sampler knows which rows were actually selected.
        if self._trainer_mode == "sync" and not stats["num_success_outputs"]:
            raise RuntimeError(f"No valid groups at step {step}. Rollout budget exhausted, no refill.")

    async def _run_batch_rollouts(self, prompts, *, global_steps, partition_id, num_sessions=1):
        if partition_id != "train":
            return await super()._run_batch_rollouts(
                prompts, global_steps=global_steps, partition_id=partition_id, num_sessions=num_sessions
            )
        samples = [self._extract_sample_fields(prompts=prompts, sample_index=i) for i in range(len(prompts))]
        if (
            not samples
            or global_steps is None
            or len({str(row["uid"]) for row in samples}) != len(samples)
            or any(row.pop("__rollout_n__", num_sessions) != self._n for row in samples)
        ):
            for row in samples:
                await fw.tq.async_kv_put(key=str(row["uid"]), partition_id="train", tag={"status": "failure"})
            raise ValueError("Expected a training step and rollout.n sessions per distinct UID")

        width = self._dispatch_size or len(samples)
        results = []
        for start in range(0, len(samples), width):
            results.extend(
                await asyncio.gather(
                    *(
                        self._run_group(row, start + i, global_steps)
                        for i, row in enumerate(samples[start : start + width])
                    )
                )
            )

        valid = sum(rows > 0 for rows, _, _, _ in results)
        training_rows = sum(rows for rows, _, _, _ in results)
        errors = sum(failed for _, failed, _, _ in results)
        replays = sum(n > 0 for _, _, n, _ in results)
        attempts = sum(n for _, _, n, _ in results)
        replaced = sum(n for _, _, _, n in results)
        requested = len(samples) * self._n + attempts
        logger.info(
            "prefix_sampling submission_step=%s fresh_groups=%d rerollout_groups=%d requested_sessions=%d "
            "filtered_groups=%d training_rows=%d rerollout_sessions=%d replaced_sessions=%d",
            global_steps,
            len(samples),
            replays,
            requested,
            len(samples) - valid,
            training_rows,
            attempts,
            replaced,
        )
        return {
            "num_fresh_groups": len(samples),
            "num_rerollout_groups": replays,
            "num_rerollout_sessions": attempts,
            "num_replaced_sessions": replaced,
            "requested_sessions": requested,
            "num_filtered_groups": len(samples) - valid,
            "num_success_sessions": requested - errors,
            "num_failed_sessions": errors,
            "num_success_outputs": training_rows,
        }

    async def _episode(self, fields, plan, index, session, step, params):
        capture = _Capture(plan) if self._prefix_sampler else None
        token = _capture.set(capture)
        try:
            trajectories, output = await self._run_agent_episode_with_concurrency_limit(
                sample_fields=fields,
                sample_index=index,
                session_index=session,
                global_steps=step,
                sampling_params=params,
            )
            return trajectories, output, capture.trace if capture else None
        finally:
            _capture.reset(token)

    async def _run_group(self, fields, index, step):
        uid = str(fields["uid"])
        try:
            await fw.tq.async_kv_put(key=uid, partition_id="train", tag={"status": "running"})
            params = self._build_session_sampling_params(partition_id="train", sample_fields=fields)

            async def sample(plan, indices):
                results = await asyncio.gather(
                    *(self._episode(fields, plan, index, j, step, params) for j in indices), return_exceptions=True
                )
                for result in results:
                    if isinstance(result, BaseException) and not isinstance(result, Exception):
                        raise result
                return results

            outcomes = await sample(None, range(self._n))
            k = PrefixSampler.pass_count(outcomes, self._n)
            sampler = self._prefix_sampler
            plan = sampler.select(outcomes, k) if sampler else None
            accepted = k not in (None, 0, self._n)
            errors = [result for result in outcomes if isinstance(result, Exception)]
            tag = {"status": "finished"}
            if self._greso:
                from uni_agent.greso import task_id

                tag["greso_result"] = [task_id(fields), -1 if k is None else k]
            attempts = replaced = successes = 0
            if plan is not None:
                slots = sampler.replacement_slots(outcomes, plan)
                attempts = len(slots)
                # Use distinct episode indices for logs. Only the original n slots
                # are published, after every sibling finishes (including async).
                children = await sample(plan, range(self._n, self._n + attempts))
                for slot, child in zip(slots, children, strict=True):
                    score = PrefixSampler.pass_count([child], 1)
                    if score is None:
                        if isinstance(child, Exception):
                            errors.append(child)
                        logger.warning(
                            "prefix_sampling invalid replacement uid=%s slot=%d; keeping original", uid, slot
                        )
                        continue
                    outcomes[slot] = child
                    successes += score
                    replaced += 1
                final_k = PrefixSampler.pass_count(outcomes, self._n)
                logger.info(
                    "prefix_sampling uid=%s before=%d after=%d attempts=%d replaced=%d",
                    uid,
                    k,
                    final_k,
                    attempts,
                    replaced,
                )
                if replaced:
                    tag["prefix_pair"] = [k / self._n, final_k / self._n]

            if accepted:
                for j, (trajectories, output, _) in enumerate(outcomes):
                    await self._write_session_trajectories_to_tq(
                        uid=uid,
                        session_index=j,
                        trajectories=trajectories,
                        sample_fields=output,
                        global_steps=step,
                        partition_id="train",
                    )
            else:
                logger.info(
                    "prefix_sampling discard uid=%s replay=%s k=%s errors=%s",
                    uid,
                    plan is not None,
                    k,
                    [fw._short_failure_reason(e) for e in errors[:1]],
                )
            await fw.tq.async_kv_put(key=uid, partition_id="train", tag=tag)
        except BaseException:
            # The upstream adapter submits without waiting. Surface partial writes
            # and framework errors to the driver through the budget sampler.
            await fw.tq.async_kv_put(key=uid, partition_id="train", tag={"status": "failure"})
            raise

        if replaced:
            sampler.observe_replacements(plan, successes, replaced)
        rows = sum(len(o[0]) for o in outcomes) if accepted else 0
        return rows, len(errors), attempts, replaced
