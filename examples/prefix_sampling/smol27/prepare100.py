"""Freeze 100 batches of 16 Hard prompts. Run once on the shared filesystem."""

import argparse
import hashlib
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import tomllib

ROOT = Path("/shared_nfs/chushi/ps-run/data/smol27-v1")
BUCKET = "AdithyaSK/jupyter-agent-kaggle-all"
EVAL = ROOT / "ready/eval.parquet"
TRAIN = ROOT / "ready/train_hard.parquet"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(table, split):
    keys = set()
    for info in table.column("extra_info").to_pylist():
        task = Path(info["tools_kwargs"]["task"]["metadata"]["task_path"]).resolve()
        if task.parent != ROOT / "raw" / split / "tasks" or not (task / "tests/grader.py").is_file():
            raise ValueError(task)
        key = tomllib.loads((task / "task.toml").read_text())["environment"]["env"]["BUCKET_PREFIX"]
        if Path(key).name != key or key in ("", ".", ".."):
            raise ValueError(key)
        keys.add(key)
    return keys


def available(key):
    directory = ROOT / "inputs" / key
    marker = directory / "ok"
    files = list((directory / "input").glob("*"))
    return bool(marker.is_file() and files and sum(f.stat().st_size for f in files) == int(marker.read_text()))


def fetch(key):
    from huggingface_hub import download_bucket_files, list_bucket_tree

    dest = ROOT / "inputs" / key
    if (dest / "ok").exists():
        raise RuntimeError(f"Inconsistent cached data, inspect {dest}")
    files = [item for item in list_bucket_tree(BUCKET, prefix=key + "/", recursive=True) if item.type == "file"]
    size = sum(item.size for item in files)
    if not files or len(files) > 1000 or size > 1500 * 1024**2:
        raise ValueError(f"Inspect bucket {key}: {len(files)} files, {size} bytes")
    paths = [(item.path, str(dest / "input" / Path(item.path).name)) for item in files]
    if len({target for _, target in paths}) != len(paths):
        raise ValueError(f"Duplicate filenames in {key}")
    (dest / "input").mkdir(parents=True, exist_ok=True)
    download_bucket_files(BUCKET, files=paths)
    if not all(Path(path).stat().st_size == item.size for (_, path), item in zip(paths, files, strict=True)):
        raise ValueError(key)
    (dest / "ok").write_text(str(size))


def indices():
    rng = random.Random(452875)
    # The first 716 rows were already shuffled during decontamination.
    order = list(range(716))
    while len(order) < 1600:
        order.extend(rng.sample(range(716), 716))
    return order[:1600]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair")
    parser.add_argument("--fetch", action="store_true", help="Download missing inputs before writing the manifest")
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.pair):
        parser.error("Invalid pair ID")
    out = ROOT.parent / "ab100" / args.pair / "data"
    if digest(TRAIN) != "4bcab78d5f2011960e79cb687648ce6b0410c64942213ce13c88abe4856d0084":
        raise ValueError("train_hard changed")
    if digest(EVAL) != "e66e59327f19d7430e3447ab4638499f9cfa0145643c4ddb0a662ce6261c363a":
        raise ValueError("eval changed")
    train, val = pq.read_table(TRAIN), pq.read_table(EVAL)
    if (len(train), len(val)) != (716, 144):
        raise ValueError("Unexpected split size")
    keys = inputs(train, "train") | inputs(val, "eval")
    missing = sorted(key for key in keys if not available(key))
    print(f"Input buckets: {len(keys)}, missing: {len(missing)}", flush=True)
    if missing and args.fetch:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(fetch, missing))
    if not all(available(key) for key in keys):
        raise SystemExit("Missing input data. Run once with --fetch. No tasks were dropped.")
    if (out / "ready").exists():
        raise SystemExit("Already frozen. Reuse this manifest or choose a new pair ID.")
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(train.take(indices()), out / "train.parquet")
    (out / "manifest.sha256").write_text(f"{digest(out / 'train.parquet')}  train.parquet\n{digest(EVAL)}  {EVAL}\n")
    (out / "ready").touch()
    print(out)


if __name__ == "__main__":
    main()
