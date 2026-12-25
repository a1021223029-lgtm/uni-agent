"""Rebuild from pinned local Harbor checkouts with Python 3.12 and pyarrow."""

import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import tarfile
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import tomllib

base = Path(os.environ["SMOL_ROOT"]).resolve()
out = base / "ready"
out.mkdir(exist_ok=True, parents=True)
pins = {
    "train": "588744be728257abfb8d4984ec8fab2acbd1f7e1",
    "eval": "989c2c006a5cafe792485a4c14201cb975513ce7",
    "test": "607665fff01d8fd80936470e57b73d8528753532",
}


def norm(s):
    return hashlib.sha256(" ".join(unicodedata.normalize("NFKC", s).casefold().split()).encode()).hexdigest()


def read(split):
    root = base / "raw" / split
    if not (root / ".git").is_dir():
        assert (root / "REVISION").read_text().strip() == pins[split]
    else:
        assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() == pins[split]
    raw = {}
    if not (root / ".git").is_dir():
        for d in (root / "tasks").iterdir():
            if d.is_dir():
                raw[d.name] = {
                    str(p.relative_to(d).as_posix()): p.read_text(encoding="utf-8")
                    if p.name in ("task.toml", "instruction.md")
                    else True
                    for p in d.rglob("*")
                    if p.is_file()
                }
    else:
        with subprocess.Popen(["git", "archive", "HEAD", "tasks"], cwd=root, stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                for f in tar:
                    if not f.isfile():
                        continue
                    _, tid, part = f.name.split("/", 2)
                    v = tar.extractfile(f).read()
                    assert v and not v.startswith(b"version https://git-lfs"), f.name
                    raw.setdefault(tid, {})[part] = v.decode() if part in ("instruction.md", "task.toml") else True
            assert proc.wait() == 0
    reg = json.loads((root / "registry.json").read_text())[0]["tasks"]
    assert set(raw) == {t["name"] for t in reg}
    rows = []
    for tid, files in sorted(raw.items()):
        assert {
            "tests/grader.py",
            "tests/test.sh",
            "environment/Dockerfile",
            "environment/pull_bucket.py",
        } <= files.keys()
        cfg = tomllib.loads(files["task.toml"])
        m = cfg["metadata"]
        nb = m["source_row_id"].split(".ipynb")[0]
        instr = files["instruction.md"].strip()
        assert instr and nb and cfg["task"]["description"]
        rows.append(
            dict(
                split=split,
                id=tid,
                nb=nb,
                question=norm(cfg["task"]["description"]),
                instruction=norm(instr),
                tier=m["difficulty_tier"],
                kaggle=m["kaggle_dataset_name"],
                bucket=cfg["environment"]["env"]["BUCKET_PREFIX"],
                prompt=instr,
                path=str(root / "tasks" / tid),
            )
        )
    print(split, len(rows), Counter(r["tier"] for r in rows), flush=True)
    return rows


if __name__ == "__main__" and "--clone" in sys.argv:
    for split, rev in pins.items():
        folder = base / "raw" / split
        if folder.exists():
            raise FileExistsError(folder)
        folder.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                "https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-harbor-" + split,
                str(folder),
            ],
            check=True,
        )
        subprocess.run(["git", "checkout", "--detach", rev], cwd=folder, check=True)
a, e, t = map(read, pins)
assert (len(a), len(e), len(t)) == (5000, 144, 250)
keys = ["id", "nb", "question", "instruction"]


def vals(rows, k):
    return {r[k] for r in rows}


def overlap(x, y):
    return {k: len(vals(x, k) & vals(y, k)) for k in keys + ["kaggle"]}


def table(name, rows):
    fields = [k for k in rows[0] if k not in ["prompt", "path"]]
    with (out / (name + ".csv")).open("w", newline="") as h:
        w = csv.DictWriter(h, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


held = {s: {k: vals(rows, k) for k in keys} for s, rows in [("eval", e), ("test", t)]}
clean = []
dropped = []
for r in a:
    hits = [s + ":" + k for s, x in held.items() for k in keys if r[k] in x[k]]
    if hits:
        dropped.append(dict(r, reason="|".join(hits)))
    else:
        clean.append(r)
table("excluded", dropped)
table("index", clean + e + t)
hard = [r for r in clean if r["tier"] == "hard"]
hard_strict = [r for r in hard if r["kaggle"] not in vals(e + t, "kaggle")]
assert not any(overlap(clean, e + t)[k] for k in keys)
info = dict(
    revisions=pins,
    removed=len(dropped),
    removed_by_tier=dict(Counter(r["tier"] for r in dropped)),
    train_eval_before=overlap(a, e),
    train_test_before=overlap(a, t),
    eval_test=overlap(e, t),
    train_held_after=overlap(clean, e + t),
    files={},
)


def write(name, rows):
    data = []
    for r in rows:
        ds = "smoldataenvs-" + r["split"]
        task = {
            "name": "harbor",
            "metadata": {"instance_id": ds + "/" + r["id"], "dataset": ds, "task_path": r["path"]},
        }
        data.append(
            {
                "data_source": ds,
                "prompt": [{"role": "user", "content": r["prompt"]}],
                "extra_info": {"tools_kwargs": {"task": task}},
            }
        )
    f = out / (name + ".parquet")
    pq.write_table(pa.Table.from_pylist(data), f, compression="zstd")
    assert pq.read_table(f).to_pylist() == data
    info["files"][name] = dict(n=len(rows), tiers=dict(Counter(r["tier"] for r in rows)))


write("train_clean", clean)
random.Random(452875).shuffle(hard)
write("train_hard", hard)
write("pilot64", hard[:64])
if hard_strict:
    write("train_hard_kaggle_disjoint", hard_strict)
for s, rows in [("eval", e), ("test", t)]:
    write(s, rows)
    ids = set((base / "raw" / s / (s + "_verified.txt")).read_text().split())
    assert ids <= vals(rows, "id")
    write(s + "_verified", [r for r in rows if r["id"] in ids])
(out / "audit.json").write_text(json.dumps(info, indent=2) + "\n")
print(json.dumps(info))
