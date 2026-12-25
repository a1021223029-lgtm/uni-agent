import collections as c
import csv
import os
from pathlib import Path

import pyarrow.parquet as pq

a = Path(os.environ["SMOL_ROOT"]) / "ready"
idx = {(x["split"], x["id"]): x for x in csv.DictReader((a / "index.csv").open())}
print(c.Counter((s, x["tier"]) for (s, i), x in idx.items()))


def ids(p):
    return [
        Path(x["tools_kwargs"]["task"]["metadata"]["task_path"]).name
        for x in pq.read_table(p, columns=["extra_info"]).column(0).to_pylist()
    ]


tr = ids("full.parquet")
ev = ids("hard54.parquet")
print(
    "train",
    len(tr),
    len(set(tr)),
    c.Counter(c.Counter(tr).values()),
    "eval",
    len(ev),
    len(set(ev)),
    "first64",
    tr[:64] == ids("train.parquet"),
    "match716",
    set(tr) == set(ids(a / "train_hard.parquet")),
)
print(
    "min-max distinct/step",
    min(len(set(tr[i : i + 64])) for i in range(0, len(tr), 64)),
    max(len(set(tr[i : i + 64])) for i in range(0, len(tr), 64)),
)
for s, v in [("train", tr), ("eval", ev)]:
    print(s, c.Counter(idx[s, i]["tier"] for i in v), *[len({idx[s, i][k] for i in v}) for k in ["nb", "kaggle"]])
for s in ["eval", "test"]:
    for k in ["id", "nb", "question", "instruction", "kaggle"]:
        print(s, k, len({idx["train", i][k] for i in tr} & {x[k] for (sp, i), x in idx.items() if sp == s}))
print("clean", len(ids(a / "train_clean.parquet")))
