import csv
import os
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

R = Path(Path("pilot.latest").read_text().strip())


def names(f):
    return {
        x["id"]
        for x in csv.DictReader(open(Path(os.environ["SMOL_ROOT"]) / "ready/index.csv"))
        if x["tier"] == "hard" and x["split"] == f
    }


V = names("eval")
T = names("train")
rows = defaultdict(list)
errors = Counter()
timed = set()
for line in (R / "service.log").read_text(errors="replace").splitlines():
    a = line.split()
    if not a or a[-1] == "test":
        continue
    if a[0] == "SM5_RESULT" and len(a) == 7:
        _, task, slot, calls, score, secs, sid = a
        rows[task].append((slot, int(calls), float(score), float(secs), sid))
    elif a[0] == "SM5_ERROR":
        errors[a[3]] += 1
    elif a[0] == "SM5_TIMEOUT":
        timed.add(a[-1])
for label, tasks, n in [("val", V, 3), ("train", T, 8)]:
    groups = []
    for t in tasks:
        g = [v for v in rows[t] if v[0].isdigit() and int(v[0]) < n]
        groups.append(g)
    u = [v for g in groups for v in g]
    print(label, len(u), "/", 54 * n if n == 3 else 64 * n, "complete groups", sum(len(g) == n for g in groups))
    if not u:
        continue
    print("observed pass", sum(v[2] for v in u) / len(u), "timeouts", sum(v[-1] in timed for v in u))
    for i, k in [(1, "calls"), (3, "seconds")]:
        x = sorted(v[i] for v in u)
        print(k, "mean", round(st.mean(x), 2), "median", st.median(x), "p90", x[int(0.9 * len(x))])
    print("group k", Counter(int(sum(v[2] for v in g)) for g in groups if len(g) == n))
print("errors", errors)
if (R / "job.log").is_file():
    s = (R / "job.log").read_text(errors="replace")
    pairs = Counter(re.findall(r"prefix_sampling uid=\S+ before=(\d+) after=(\d+)", s))
    print("prefix before/after", pairs)
    print("summary", re.findall("prefix_sampling submission_step=.*", s)[-1:])
