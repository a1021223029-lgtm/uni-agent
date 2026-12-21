"""Replay a session's initial chain. The gateway owns all live segments."""

from __future__ import annotations

import logging
import re

from fastapi import HTTPException

from uni_agent.gateway.session.session import GatewaySession, GenerationOutcome, SessionPhase
from uni_agent.gateway.session.types import InternalGenerationRequest, Trajectory
from uni_agent.prefix_sampling import Plan, RequestKey

logger = logging.getLogger(__name__)

# A fresh container can change the parent directory mtime in an ls -la
# listing. Match only adjacent "." and ".." directory entries in tool output.
_LS_DIR = r"d[rwxstST-]{9} +\d+ +\S+ +\S+ +\d+ +"
_LS_TIME = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) +\d{1,2} \d{2}:\d{2}"
_PARENT_MTIME = re.compile(rf"^({_LS_DIR}{_LS_TIME} \.\n{_LS_DIR}){_LS_TIME} \.\.$", re.MULTILINE)


def _comparison_message(message):
    content = message.get("content")
    if message.get("role") == "tool" and isinstance(content, str) and " .." in content:
        return {**message, "content": _PARENT_MTIME.sub(r"\1<mtime> ..", content)}
    return message


class PrefixSession(GatewaySession):
    def __init__(self, *args, metadata, **kwargs):
        metadata = dict(metadata)
        self.plan: Plan | None = metadata.pop("prefix_sampling")["plan"]
        super().__init__(*args, metadata=metadata, **kwargs)
        self._trace: list[tuple[RequestKey, GenerationOutcome]] = []
        self.replayed_turns = 0
        self._live = False
        self._calls = 0
        self._in_flight = 0
        self._valid = True

    def _key(self, request: InternalGenerationRequest) -> RequestKey:
        # The sandbox's new session ID differs. Bind the action to all visible
        # messages (including tool IDs/observations) and the same tool schema.
        messages = [_comparison_message(m) for m in request["messages"]]
        payload = {"messages": messages, "tools": request["tools"], "sampling_params": {}}
        full = self._compute_request_fingerprint(payload)
        # The weaker fingerprint can authorize live generation, never a cached action.
        payload["messages"] = [{**m, "content": None} if m["role"] == "tool" else m for m in messages]
        return full, self._compute_request_fingerprint(payload)

    async def run_generation(self, request, backend):
        if self.phase != SessionPhase.ACTIVE:
            raise HTTPException(status_code=409, detail="Prefix session is closed")
        index = self._calls
        self._calls += 1
        self._in_flight += 1
        try:
            if self._in_flight > 1 or (request.get("agent_context") or {}).get("agent_id") is not None:
                self._valid = False
            plan = self.plan
            if plan is not None:
                if not self._valid:
                    raise HTTPException(status_code=409, detail="Invalid or nonlinear prefix")
                if not self._live:
                    expected = plan.turns[index][0] if index < len(plan.turns) else plan.boundary
                    actual = self._key(request)
                    if actual != expected:
                        if not index or actual[1] != expected[1]:
                            raise HTTPException(status_code=409, detail="Prefix messages or tools changed")
                    elif index < len(plan.turns):
                        self.replayed_turns += 1
                        self._touch()
                        return plan.turns[index][1]
                    self._live = True
                    logger.info("prefix_sampling handoff planned=%d reused=%d", len(plan.turns), self.replayed_turns)
                # No live chain exists at handoff. The original session encodes
                # the full conversation as prompt, excluding past actions from loss.
                return await super().run_generation(request, backend)

            key = self._key(request) if self._valid and len(self._trace) == index else None
            outcome = await super().run_generation(request, backend)
            if outcome.finish_reason == "length":
                self._valid = False
            # Freeze at the first rewrite or chain split. The final stored
            # request is only a boundary, so a rolled-back action is never replayed.
            initial = len(self.active_chains) == 1 and not self.materialized_chains and not self._rollback_count
            if self._valid and key is not None and initial:
                self._trace.append((key, outcome))
            return outcome
        except BaseException:
            # A harness retry must never bypass a failed boundary check.
            self._valid = False
            raise
        finally:
            self._in_flight -= 1

    async def finalize(self) -> list[Trajectory]:
        trajectories = await super().finalize()
        valid = self._valid and not self._in_flight and bool(trajectories)
        if self.plan is not None:
            # Cached actions never enter the live chain. Gateway rollback can
            # only remove live output and already realigns its mask/logprobs.
            if not valid or not self._live or not all(any(t.response_mask) for t in trajectories):
                return []
        elif valid and len(self._trace) >= 2:
            # Popped by the framework before scoring, logging or TQ publication.
            trajectories[0].extra_fields["_ps_trace"] = self._trace
        return trajectories
