"""Extract the paired experiment metrics from the original Ray job logs."""

import argparse
import datetime as dt
import json
import re
from pathlib import Path


def timestamp(line):
    stamp = re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+", line)
    if not stamp:
        raise ValueError(f"Missing timestamp in {line[:120]}")
    return dt.datetime.strptime(stamp[0], "%Y-%m-%d %H:%M:%S,%f")


def summarize(root, mode):
    job = (root / f"{mode}.jobid").read_text().strip()
    submitted = next(
        line
        for path in root.glob(f"{mode}_*.submit")
        for line in path.read_text().splitlines()
        if job in line and "submitted successfully" in line
    )
    lines = (root / f"{job}.log").read_text(errors="replace").splitlines()

    def first(key):
        return next(line for line in lines if key in line)

    first(f"Job '{job}' succeeded")
    steps = []
    for step in (1, 2):
        metrics = first(f"step:{step} - ")
        group = first(f"prefix_sampling submission_step={step} ")
        row = {}
        for key in ("timing_s/gen", "timing_s/step", "critic/rewards/mean"):
            row[key] = float(re.search(re.escape(key) + r":([^ ]+)", metrics)[1])
        for key in (
            "requested_sessions",
            "training_rows",
            "rerollout_sessions",
            "replaced_sessions",
            "rerollout_groups",
        ):
            row[key] = int(re.search(rf"\b{key}=(\d+)", group)[1])
        if row["requested_sessions"] != 128 + row["rerollout_sessions"]:
            raise ValueError(f"Unexpected initial budget for {mode} step {step}")
        steps.append(row)
    return dict(
        job=job,
        init_s=(timestamp(first("all initialize finished")) - timestamp(submitted)).total_seconds(),
        inference_start_s=(
            timestamp(first("update_weights done")) - timestamp(first("vLLMHttpServer, replica_rank"))
        ).total_seconds(),
        steps=steps,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    root = parser.parse_args().run_dir
    results = {mode: summarize(root, mode) for mode in ("baseline", "prefix")}
    output = json.dumps(results, indent=2)
    (root / "results.json").write_text(output + "\n")
    print(output)
