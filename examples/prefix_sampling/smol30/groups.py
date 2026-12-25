import csv
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

R = Path(Path("pilot.latest").read_text().strip())
tr = {x["id"] for x in csv.DictReader(open(Path(os.environ["SMOL_ROOT"]) / "ready/index.csv")) if x["split"] == "train"}
groups = defaultdict(dict)
for l in (R / "service.log").read_text().splitlines():
    a = l.split()
    if a[:1] == ["SM5_RESULT"] and a[2].isdigit() and a[1] in tr:
        groups[a[1]][int(a[2])] = (int(float(a[4])), int(a[3]), float(a[5]))
with (R / "per_group.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "task",
            "fresh_scored",
            "before_k",
            "n_extra",
            "extra_pass",
            "after_k",
            "fresh_calls",
            "replay_calls",
            "fresh_s",
            "replay_s",
        ]
    )
    for t, g in sorted(groups.items()):
        x = [v for j, v in g.items() if j < 8]
        y = [v for j, v in g.items() if j >= 8]
        k = sum(v[0] for v in x) if len(x) == 8 else None
        p = sum(v[0] for v in y)
        post = k if not y or k is None else k + p - (len(y) if k > 4 else 0)
        w.writerow([t, len(x), k, len(y), p, post] + [" ".join(str(v[i]) for v in a) for i in (1, 2) for a in [x, y]])
data = list(csv.DictReader((R / "per_group.csv").open()))
print("groups", len(data), Counter(x["before_k"] for x in data))
print("changes", Counter((x["before_k"], x["after_k"]) for x in data if int(x["n_extra"])))
for x in [d for d in data if int(d["n_extra"])]:
    print(x["task"], x["before_k"], x["after_k"], x["n_extra"])
s = (R / "job.log").read_text(errors="replace")
print(re.findall("prefix_sampling submission_step=.*", s)[-1:])
print(re.findall("PS30_PILOT_FINISHED.*", s)[-1:][0][:130] if "PS30_PILOT_FINISHED" in s else "in progress")
