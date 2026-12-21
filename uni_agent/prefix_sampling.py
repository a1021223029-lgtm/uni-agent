"""Within-group prefix sampling and replacement by session."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)
RequestKey = tuple[str, str]


@dataclass(frozen=True)
class Plan:
    bucket: int
    # Request fingerprint and normalized GenerationOutcome. Never store historical rewards or logprobs.
    turns: tuple[tuple[RequestKey, Any], ...]
    boundary: RequestKey


@dataclass
class Controller:
    ratio: float = 0.5
    average: float = 0.5
    cooldown: int = 0

    def observe(self, rate: float, hard: bool):
        self.average = 0.95 * self.average + 0.05 * rate
        if self.cooldown:
            self.cooldown -= 1
        elif abs(self.average - 0.5) > 0.03:
            increase = (self.average < 0.5) == hard
            self.ratio = round(max(0.05, min(0.95, self.ratio + (0.05 if increase else -0.05))), 2)
            self.cooldown = 5


class PrefixSampler:
    """Choose one minority prefix and replace majority slots in the same group."""

    def __init__(self, n: int = 8):
        if n < 3:
            raise ValueError("Prefix sampling requires rollout.n >= 3 for skewed binary rewards")
        self.n = n
        # Preserve the original 1, 2, 6, 7 buckets at n=8.
        width = max(1, n // 4)
        self.controllers = {k: Controller() for k in range(1, n) if min(k, n - k) <= width}

    def replacement_slots(self, outcomes, plan: Plan) -> list[int]:
        # Select targets before generating any replacements. At n=8, move at
        # most 3/2/2/3 slots toward a tie for k=1/2/6/7 respectively.
        k = plan.bucket
        count = (abs(self.n - 2 * k) + 1) // 2
        majority = int(2 * k > self.n)
        return [i for i, (rows, _, _) in enumerate(outcomes) if rows[-1].reward_score == majority][:count]

    @staticmethod
    def pass_count(outcomes, n=8) -> int | None:
        if len(outcomes) != n or any(isinstance(o, BaseException) or not o[0] for o in outcomes):
            return
        # Match V1 GRPO: the final segment determines the session's reward.
        group = [o[0][-1] for o in outcomes]
        if any(t.reward_score not in (0, 1) for t in group):
            return
        if any(
            t.finished is False
            or t.extra_fields.get("runner_reward_info", {}).get("reward_context", {}).get("gradable") is False
            or not any(t.response_mask)
            for rows, _, _ in outcomes
            for t in rows
        ):
            return
        return int(sum(t.reward_score for t in group))

    def observe_replacements(self, plan: Plan, successes: int, count: int):
        # Tune the prefix length using only newly sampled continuations.
        controller = self.controllers[plan.bucket]
        controller.observe(successes / count, 2 * plan.bucket < self.n)
        logger.info(
            "prefix_sampling replay bucket=%d planned_turns=%d successes=%d replacements=%d "
            "ratio=%.2f planned_cached_tokens_per_session=%d",
            plan.bucket,
            len(plan.turns),
            successes,
            count,
            controller.ratio,
            sum(action.completion_tokens for _, action in plan.turns),
        )

    def select(self, outcomes, k: int | None) -> Plan | None:
        if k not in self.controllers:
            return None
        for rows, _, trace in outcomes:
            if rows[-1].reward_score != int(2 * k < self.n) or not trace or len(trace) < 2:
                continue
            count = max(1, min(int(len(trace) * self.controllers[k].ratio), len(trace) - 1))
            return Plan(k, tuple(trace[:count]), trace[count][0])
        return None
