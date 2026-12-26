"""CPU tests. Set GRESO_SELECTOR_PATH to the pinned official file for the integration test."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from uni_agent.greso import GresoLoader, Selector


class FakeProfiler:
    def __init__(self):
        self.data = {}

    def add_reward(self, step, key, score):
        self.data.setdefault(key, []).append((step, score))

    def easy_probabilistic_skip(self, step, key, p):
        return key in self.data and self.data[key][-1][1] == 1

    def hard_probabilistic_skip(self, step, key, p):
        return key in self.data and self.data[key][-1][1] == 0

    def __len__(self):
        return len(self.data)


class TestGreso(unittest.TestCase):
    def setUp(self):
        mock = patch.dict(sys.modules, {"uni_agent._greso_official": SimpleNamespace(DataProfiler=FakeProfiler)})
        mock.start()
        self.addCleanup(mock.stop)

    def test_refill_and_invalid(self):
        selector = Selector(list("abcdabcdef"), 4, 8)
        self.assertEqual(selector.select(), [0, 1, 2, 3])
        with self.assertRaises(RuntimeError):
            selector.select()
        stats = selector.observe([("d", -1), ("c", 3), ("a", 8), ("b", 0)])
        self.assertEqual(stats["greso/invalid"], 1)
        self.assertNotIn("d", selector.profiler.data)
        self.assertEqual(selector.select(), [6, 7, 8, 9])
        self.assertEqual(selector.stats["greso/candidates"], 6)
        self.assertEqual((selector.p_easy, selector.p_hard), (0.49, 0.49))

    def test_bounded_fallback_and_mismatched_checkpoint(self):
        selector = Selector(list("abab"), 2, 8)
        selector.select()
        selector.observe([("a", 8), ("b", 0)])
        with self.assertRaises(ValueError):
            Selector(list("baba"), 2, 8).load_state_dict(selector.state_dict())
        self.assertEqual(len(set(selector.select())), 2)
        self.assertEqual(selector.stats["greso/fallback"], 2)
        with self.assertRaises(RuntimeError):
            selector.observe([("a", 2), ("a", 3)])

    def test_val_is_finite_and_passes_tail(self):
        loader = GresoLoader.__new__(GresoLoader)
        loader.dataset, loader.fetch, loader.selector, loader.collate = list(range(5)), 3, None, list
        self.assertEqual(list(loader), [[0, 1, 2], [3, 4]])
        self.assertEqual(list(loader), [[0, 1, 2], [3, 4]])

    @unittest.skipUnless(os.getenv("GRESO_SELECTOR_PATH"), "requires pinned upstream selector")
    def test_actual_profiler_resume(self):
        from examples.prefix_sampling.smol30.runtime.prepare_greso import stage

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "uni_agent"
            folder.mkdir()
            stage(Path(tmp))
            name = "uni_agent._greso_official"
            spec = importlib.util.spec_from_file_location(name, folder / "_greso_official.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules[name] = mod
            ids = [str(i % 716) for i in range(6400)]
            s = Selector(ids, 64, 8)
            rng = torch.get_rng_state()
            for step in range(100):
                batch = s.select()
                self.assertEqual(len({ids[i] for i in batch}), 64)
                if step >= 25:
                    self.assertEqual(batch, restored.select())
                outcomes = [(ids[i], (0, 8, 3)[int(ids[i]) % 3]) for i in batch]
                metrics = s.observe(outcomes)
                if step >= 25:
                    self.assertEqual(metrics, restored.observe(outcomes[::-1]))
                if step == 24:
                    restored = Selector(ids, 64, 8)
                    torch.save(s.state_dict(), folder / "state.pt")
                    restored.load_state_dict(torch.load(folder / "state.pt", weights_only=False))
            self.assertGreater(s.stats["greso/candidates"], 64)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))


if __name__ == "__main__":
    unittest.main()
