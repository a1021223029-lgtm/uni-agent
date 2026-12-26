"""Trainer-side V1 sampler extensions. No extra rollout is issued for an empty slot."""

import weakref

from verl.trainer.ppo.v1 import replay_buffer
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer, ReplayBufferAsync


class _BudgetGuard:
    def __init__(self, **kwargs):
        if kwargs.get("max_off_policy_strategy") != "wait":
            raise ValueError("Use max_off_policy_strategy=wait. Dropping stale groups would change the budget.")
        kwargs["refill_fn"] = None
        super().__init__(**kwargs)
        self._pairs = []
        self._local_updates = 0

    def sample(self, global_steps, partition_id, batch_size):
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        if partition_id != "train":
            return batch, metrics

        # Emit once per trainer step. V1 otherwise weights local means by training
        # rows, which need not be proportional to the number of graded replays.
        self._local_updates += 1
        if self._local_updates == self.trainer_config.get("parameter_sync_step", 1):
            self._local_updates = 0
            if self._pairs:
                parents, children = zip(*self._pairs, strict=True)
                count = len(self._pairs)
                metrics.update(
                    {
                        "prefix/parent_pass_rate": sum(parents) / count,
                        "prefix/rerollout_pass_rate": sum(children) / count,
                        "prefix/distance_to_50_before": sum(abs(p - 0.5) for p in parents) / count,
                        "prefix/distance_to_50_after": sum(abs(p - 0.5) for p in children) / count,
                    }
                )
                self._pairs.clear()
        return batch, metrics

    def _terminal_eviction_reasons(self, global_steps, partition_id):
        if partition_id == "train" and self.failure_keys[partition_id]:
            # Ordinary invalid groups have a finished UID and zero rows. Failure
            # means the framework itself failed, possibly during a partial write.
            raise RuntimeError("Prefix framework error. Check the rollout worker logs. Refusing to refill.")
        return super()._terminal_eviction_reasons(global_steps, partition_id)

    def _read_feedback(self, tags, selected_prompt_uids):
        pass

    def _materialize_batch(self, partition_id, selected_prompt_uids, partition_snapshot):
        # The base buffer clears prompt tags during materialization. Read only
        # selected UIDs so async submissions are counted exactly once.
        pairs = []
        if partition_id == "train":
            tags = replay_buffer.tq.kv_list(partition_id)[partition_id]
            self._read_feedback(tags, selected_prompt_uids)
            pairs = [tags[uid]["prefix_pair"] for uid in selected_prompt_uids if "prefix_pair" in tags[uid]]
        batch = super()._materialize_batch(partition_id, selected_prompt_uids, partition_snapshot)
        if partition_id == "train" and not batch.keys:
            raise RuntimeError("No valid groups in the selected update. Rollout budget exhausted, no refill.")
        self._pairs.extend(pairs)
        return batch


class BudgetSyncBuffer(_BudgetGuard, ReplayBuffer):
    """Synchronous V1 sampling with fail-fast handling for incomplete writes."""


class BudgetAsyncBuffer(_BudgetGuard, ReplayBufferAsync):
    """Retain V1 warmup, ready-first sampling and dropless version control."""


class GresoAsyncBuffer(BudgetAsyncBuffer):
    """Consume prompt tags before the V1 buffer clears discarded groups."""

    def __init__(self, **kwargs):
        # Pinned V1 passes trainer._add_prompts_to_generate as the refill
        # callback before building the loader. We need its owner, never refill.
        self._trainer = weakref.ref(kwargs["refill_fn"].__self__)
        super().__init__(**kwargs)

    def _read_feedback(self, tags, selected_prompt_uids):
        results = [tags[uid]["greso_result"] for uid in selected_prompt_uids]
        self._metrics = self._trainer().train_dataloader.selector.observe(results)

    def sample(self, global_steps, partition_id, batch_size):
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        if partition_id == "train":
            metrics.update(self._metrics)
        return batch, metrics
