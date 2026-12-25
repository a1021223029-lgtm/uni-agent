"""CPU-only tests for the pinned Megatron v2 layout. No torch.load on user data."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from checkpoint import resolve


class ResumeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "baseline-123" / "ckpts"
        self.step = self.root / "global_step_5"
        self.actor = self.step / "actor"
        self.parts = {}
        for key, path in (
            ("model", "model/huggingface"),
            ("optimizer", "optimizer/dist_ckpt"),
            ("lr_scheduler", "optimizer/dist_ckpt"),
            ("rng_state", "extra/dist_ckpt"),
        ):
            self.parts[key] = {"path": path}
            folder = self.actor / path
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "state").write_bytes(b"state")
        self.parts["model"]["format"] = "huggingface"
        self.hf = self.actor / "model/huggingface"
        (self.hf / "model.safetensors").write_bytes(b"model")
        (self.step / "data.pt").write_bytes(b"data")
        (self.step / "transfer_queue").mkdir()
        (self.step / "transfer_queue/metadata").write_text("queue")
        (self.root / "latest_checkpointed_iteration.txt").write_text("5")
        self.manifest = self.actor / "ckpt_contents.json"
        self.save_manifest()

    def save_manifest(self, step=5):
        self.manifest.write_text(json.dumps({"global_step": step, "contents": self.parts}))

    def test_latest_ignores_partial_newer_step(self):
        (self.root / "global_step_10").mkdir()
        self.assertEqual(resolve(self.root, "baseline"), self.step)
        self.assertEqual(resolve(self.step, "baseline"), self.step)
        with self.assertRaises(ValueError):
            resolve(self.step, "prefix")
        with self.assertRaises(ValueError):
            resolve(self.step, "baseline", legacy=True)

    def test_legacy_is_explicit(self):
        self.parts = {"model": self.parts["model"]}
        self.save_manifest()
        with self.assertRaises(ValueError):
            resolve(self.step, "baseline")
        self.assertEqual(resolve(self.step, "baseline", legacy=True), self.step)

    def test_missing_states(self):
        for key in ["optimizer", "lr_scheduler", "rng_state"]:
            part = self.parts.pop(key)
            self.save_manifest()
            with self.assertRaises(ValueError):
                resolve(self.root, "baseline")
            self.parts[key] = part
        self.save_manifest()
        for path in ("data.pt", "transfer_queue/metadata", "actor/optimizer/dist_ckpt/state"):
            f = self.step / path
            f.unlink()
            with self.assertRaises(ValueError):
                resolve(self.step, "baseline")
            f.write_bytes(b"restored")

    def test_mismatched_step_or_missing_shard(self):
        self.save_manifest(4)
        with self.assertRaises(ValueError):
            resolve(self.root, "baseline")
        self.save_manifest()
        (self.hf / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"param": "missing.safetensors"}})
        )
        with self.assertRaises(ValueError):
            resolve(self.root, "baseline")


if __name__ == "__main__":
    unittest.main()
