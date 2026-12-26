"""Check a local verl V1 Megatron checkpoint without deserializing any tensors."""

import argparse
import json
import re
from pathlib import Path


def resolve(path: Path, mode: str, legacy: bool = False) -> Path:
    path = path.expanduser().resolve(strict=True)
    if not path.name.startswith("global_step_"):
        # Never guess from directory mtimes: the newest step may still be writing.
        marker = path / "latest_checkpointed_iteration.txt"
        step = marker.read_text().strip()
        if not re.fullmatch(r"[1-9][0-9]*", step):
            raise ValueError(f"Invalid step in {marker}")
        path = (path / f"global_step_{step}").resolve(strict=True)
    match = re.fullmatch(r"global_step_([1-9][0-9]*)", path.name)
    if not match:
        raise ValueError("Expected ckpts/ or a global_step_N directory")
    run = path.parent.parent.name
    if run.startswith(("baseline-", "greso-", "prefix-", "pilot-")) and not run.startswith(mode + "-"):
        raise ValueError(f"Cannot resume {run} as {mode}")
    if any(c in str(path.relative_to(path.anchor)) for c in (":", ",", "\n")):
        raise ValueError("Unsupported Apptainer bind path")

    actor = path / "actor"
    manifest = json.loads((actor / "ckpt_contents.json").read_text())
    if manifest.get("global_step") != int(match[1]):
        raise ValueError("Actor checkpoint step differs from directory name")
    contents = manifest["contents"]
    required = {"model", "optimizer", "lr_scheduler", "rng_state"}
    if legacy:
        if required.intersection(contents) - {"model"}:
            raise ValueError("Use --resume for full checkpoints")
        required = {"model"}
    if missing := required.difference(contents):
        raise ValueError(f"Missing {sorted(missing)}. Only use --resume-legacy for old model-only saves.")
    for key in sorted(required):
        folder = (actor / contents[key]["path"]).resolve(strict=True)
        if actor not in folder.parents or not folder.is_dir() or not any(folder.iterdir()):
            raise ValueError(f"Invalid or empty {key} directory: {folder}")
        if key == "model" and contents[key].get("format") == "huggingface":
            index = folder / "model.safetensors.index.json"
            files = (
                set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
            )
            if not files or not all((folder / f).is_file() and (folder / f).stat().st_size for f in files):
                raise ValueError("Missing or empty Hugging Face model shards")
    if not (path / "data.pt").is_file() or not (path / "data.pt").stat().st_size:
        raise ValueError("Missing dataloader state (data.pt)")
    queue = path / "transfer_queue"
    if not (queue.is_file() and queue.stat().st_size or queue.is_dir() and any(queue.iterdir())):
        raise ValueError("Missing TransferQueue checkpoint")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("mode", choices=("baseline", "greso", "prefix"))
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    try:
        print(resolve(args.path, args.mode, args.legacy))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
