"""Colocated GRESO: filter candidates before dispatch, not after spending rollout slots."""

import hashlib
from copy import deepcopy

import torch


def task_id(fields):
    key = fields["tools_kwargs"]["task"]["metadata"]["instance_id"]
    if not isinstance(key, str) or not key:
        raise ValueError("GRESO requires a stable task.metadata.instance_id")
    return key


class Selector:
    """One trainer-local selector. Only completed groups feed the official profiler."""

    def __init__(self, ids, size, n, seed=42):
        from uni_agent._greso_official import DataProfiler

        if len(set(ids)) < size:
            raise ValueError("GRESO needs at least train_batch_size distinct tasks")
        self.ids, self.size, self.n = ids, size, n
        self.signature = (hashlib.sha256("\\0".join(ids).encode()).hexdigest(), size, n)
        self.profiler = DataProfiler()
        self.cursor = self.updates = 0
        self.p_easy = self.p_hard = 0.5
        self.rng = torch.Generator().manual_seed(seed)
        self.pending = []
        self.stats = {}

    def select(self):
        if self.pending:
            raise RuntimeError("GRESO requires feedback before the next batch (disable warmup)")
        chosen, rejected = {}, {}
        # The upstream profiler calls torch.rand without a generator. Isolate it
        # from the trainer RNG and include its own CPU RNG in data.pt.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.rng.get_state())
            for count in range(1, len(self.ids) + 1):
                index = self.cursor
                self.cursor = (index + 1) % len(self.ids)
                key = self.ids[index]
                if key in chosen:
                    continue
                if self.profiler.easy_probabilistic_skip(self.updates, key, p=self.p_easy) or (
                    self.profiler.hard_probabilistic_skip(self.updates, key, p=self.p_hard)
                ):
                    rejected[key] = index
                    continue
                chosen[key] = index
                if len(chosen) == self.size:
                    break
            self.rng.set_state(torch.get_rng_state())
        # Bound the scan even if every known task is filtered.
        fallback = self.size - len(chosen)
        if fallback:
            for key, index in rejected.items():
                chosen.setdefault(key, index)
                if len(chosen) == self.size:
                    break
        self.pending = list(chosen)
        self.stats = {
            "greso/candidates": count,
            "greso/selected": len(chosen),
            "greso/fallback": fallback,
            "greso/p_easy": self.p_easy,
            "greso/p_hard": self.p_hard,
        }
        return list(chosen.values())

    def observe(self, outcomes):
        # The async sampler may return groups in any completion order.
        scores = dict(outcomes)
        if len(outcomes) != self.size or set(scores) != set(self.pending):
            raise RuntimeError("GRESO feedback does not match the submitted prompt set")
        self.updates += 1
        easy = hard = valid = 0
        for key in self.pending:
            k = scores[key]
            if k == -1:  # invalid session, not evidence of task difficulty
                continue
            if not 0 <= k <= self.n:
                raise ValueError(f"Invalid pass count {k}")
            self.profiler.add_reward(self.updates, key, k / self.n)
            easy += k == self.n
            hard += k == 0
            valid += 1
        self.pending.clear()

        # Official math_qwen_7b_dm_greso targets, with no invalid groups in the denominator.
        def update(p, fraction, target):
            return min(0.95, max(0.05, p + (-0.01 if fraction >= target else 0.01)))

        if valid:
            self.p_easy = update(self.p_easy, easy / valid, 0.25 / 3)
            self.p_hard = update(self.p_hard, hard / valid, 0.5 / 3)
        return {
            **self.stats,
            "greso/all_correct": easy,
            "greso/all_wrong": hard,
            "greso/mixed": valid - easy - hard,
            "greso/invalid": self.size - valid,
            "greso/coverage": len(self.profiler),
        }

    def state_dict(self):
        if self.pending:
            raise RuntimeError("Cannot checkpoint GRESO before batch feedback")
        return dict(
            signature=self.signature,
            cursor=self.cursor,
            updates=self.updates,
            p_easy=self.p_easy,
            p_hard=self.p_hard,
            rng=self.rng.get_state(),
            history=deepcopy(self.profiler.data),
        )

    def load_state_dict(self, state):
        if state.get("signature") != self.signature:
            raise ValueError("Expected a GRESO checkpoint with the same task order, batch and group sizes")
        self.cursor, self.updates = state["cursor"], state["updates"]
        self.p_easy, self.p_hard = state["p_easy"], state["p_hard"]
        self.rng.set_state(state["rng"])
        self.profiler.data = deepcopy(state["history"])


class GresoLoader:
    """verl V1 custom loader. No prefetch between updates, finite unfiltered validation."""

    def __init__(self, *, _data_config, _split, _batch_size, _tokenizer, _processor, _collate_fn, n):
        from verl.trainer.ppo.utils import create_rl_dataset

        cfg = _data_config
        self.collate, self.fetch = _collate_fn, _batch_size
        self.dataset = create_rl_dataset(
            cfg[f"{_split}_files"],
            cfg,
            _tokenizer,
            _processor,
            is_train=_split == "train",
            max_samples=cfg.get(f"{_split}_max_samples", -1),
        )
        self.selector = None
        if _split == "train":
            ids = [task_id(extra) for extra in self.dataset.dataframe["extra_info"]]
            self.selector = Selector(ids, cfg.train_batch_size, n)

    def __iter__(self):
        if self.selector is None:
            for i in range(0, len(self.dataset), self.fetch):
                yield self.collate([self.dataset[j] for j in range(i, min(i + self.fetch, len(self.dataset)))])
            return
        while True:
            batch = self.selector.select()
            for i in range(0, len(batch), self.fetch):
                yield self.collate([self.dataset[j] for j in batch[i : i + self.fetch]])

    def state_dict(self):
        return {"greso": self.selector.state_dict()}

    def load_state_dict(self, state):
        self.selector.load_state_dict(state.get("greso", {}))
