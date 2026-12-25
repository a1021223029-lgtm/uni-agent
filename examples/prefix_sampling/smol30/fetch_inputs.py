"""Materialize input directories using the upstream Harbor bucket layout."""

import os
from pathlib import Path

from huggingface_hub import download_bucket_files, list_bucket_tree

bucket = "AdithyaSK/jupyter-agent-kaggle-all"
root = Path(os.environ["SMOL_ROOT"]).resolve() / "inputs"
for key in Path("needed.txt").read_text().splitlines():
    dest = (root / key / "input").resolve()
    if not dest.is_relative_to(root) or not key:
        raise ValueError(key)
    if (dest.parent / ".complete").is_file():
        continue
    dest.mkdir(parents=True, exist_ok=True)
    paths = [
        item.path
        for item in list_bucket_tree(bucket, prefix=key.rstrip("/") + "/", recursive=True)
        if getattr(item, "type", None) == "file"
    ]
    files = [(path, str(dest / Path(path).name)) for path in paths]
    if not files or len({out for _, out in files}) != len(files):
        raise ValueError(f"Empty or duplicate filenames: {key}")
    download_bucket_files(bucket, files=files)
    if not all(Path(out).is_file() for _, out in files):
        raise RuntimeError(f"Incomplete download: {key}")
    (dest.parent / ".complete").touch()
    print(key, len(files), flush=True)
