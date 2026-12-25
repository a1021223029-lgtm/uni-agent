import csv
import os
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

w = Path(os.environ["SMOL_ROOT"])
index = {(x["split"], x["id"]): x for x in csv.DictReader(open(w / "ready/index.csv"))}
buckets = []
for split, file in [("eval", "eval"), ("train", "train_hard")]:
    t = pq.read_table(w / "ready" / (file + ".parquet"))
    rows = []
    for x in t.to_pylist():
        m = x["extra_info"]["tools_kwargs"]["task"]["metadata"]
        name = Path(m["task_path"]).name
        s = index[split, name]
        if s["tier"] != "hard":
            continue
        path = w / "raw" / split / "tasks" / name
        assert (path / "task.toml").is_file(), path
        m["task_path"] = str(path)
        rows.append(x)
    assert len(rows) == (54 if split == "eval" else 716)
    if split == "train":
        rng = random.Random(42)
        rng.shuffle(rows)
        pq.write_table(pa.Table.from_pylist(rows[:64], schema=t.schema), "train.parquet")
        full = rows.copy()
        for _ in range(8):
            tmp = rows.copy()
            rng.shuffle(tmp)
            full.extend(tmp)
        pq.write_table(pa.Table.from_pylist(full[:6400], schema=t.schema), "full.parquet")
    else:
        pq.write_table(pa.Table.from_pylist(rows, schema=t.schema), "hard54.parquet")
    for x in rows:
        buckets.append(
            index[split, Path(x["extra_info"]["tools_kwargs"]["task"]["metadata"]["task_path"]).name]["bucket"]
        )
    print(split, len(rows))
Path("needed.txt").write_text("".join(x + "\n" for x in dict.fromkeys(buckets)))
