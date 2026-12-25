"""Install a guarded rollout-only exit in the staged copy of the pinned verl trainer."""
import sys
from pathlib import Path

trainer = Path(sys.argv[1])
source = trainer.read_text()
if "PS30_PILOT_FINISHED" not in source:
    # Stop before the first optimizer step. Subsequent training runs pass 0.
    hook = "            self.on_sample_end()"
    pos = source.index(hook, source.index("    def _step_once(")) + len(hook)
    block = """
            if __import__("os").getenv("PS30_ROLLOUT_ONLY") == "1":
                print("PS30_PILOT_FINISHED", len(batch.keys), off_policy_metrics, flush=True)
                raise DataLoaderExhausted
"""
    updated = source[:pos] + block + source[pos:]
    compile(updated, str(trainer), "exec")
    trainer.write_text(updated)
