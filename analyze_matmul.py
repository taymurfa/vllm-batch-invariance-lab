"""Summarize completed matmul probes without conflating them with model latency."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import statistics


def summarize(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if not records or records[-1].get("type") != "complete":
        raise ValueError("Probe is incomplete")
    if records[-1]["tuned_invariance_failures"]:
        raise ValueError("The tuned kernel failed exact invariance")
    groups = defaultdict(list)
    for row in records:
        if row["type"] == "timing":
            groups[(row["shape"], row["m"], row["method"])].append(row)
    metadata = records[0]
    expected = set(metadata.get("methods", ["torch_strict", "persistent_default", "persistent_tuned"]))
    cells = defaultdict(set)
    summaries = []
    for (name, m, method), rows in sorted(groups.items()):
        if len(rows) != metadata["trials"] or len({r["trial"] for r in rows}) != len(rows):
            raise ValueError("Missing or repeated timing trials")
        cells[(name, m)].add(method)
        samples = [r["us"] for r in rows]
        if any(not math.isfinite(value) or value <= 0 for value in samples):
            raise ValueError("Invalid timing sample")
        summaries.append({
            "shape": name, "m": m, "n": rows[0]["n"], "k": rows[0]["k"],
            "method": method, "median_us": statistics.median(samples),
            "min_us": min(samples), "max_us": max(samples),
            "config": json.dumps(rows[0]["config"], sort_keys=True),
        })
    if not summaries or any(methods != expected for methods in cells.values()):
        raise ValueError("Missing methods in a workload")
    checks = Counter()
    failures = Counter()
    for row in records:
        if row["type"] == "invariance":
            checks[row["method"]] += 1
            failures[row["method"]] += bool(row["mismatched_elements"])
        if row["type"] == "accuracy" and not row["finite"]:
            raise ValueError("Nonfinite output")
    if set(checks) != expected or any(checks[method] == 0 for method in expected):
        raise ValueError("Missing invariance comparisons")
    return summaries, {"checks": dict(checks), "mismatching_checks": dict(failures),
                       "metadata": metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows, report = summarize(args.directory / "measurements.jsonl")
    with (args.directory / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (args.directory / "validation.json").write_text(json.dumps(report, indent=2))
    lookup = {(r["shape"], r["m"], r["method"]): r["median_us"] for r in rows}
    print("shape,M,torch_strict_us,tuned_us,tuned/torch,fallback/tuned")
    for shape, m in sorted({(r["shape"], r["m"]) for r in rows}):
        baseline = lookup[shape, m, "torch_strict"]
        tuned = lookup[shape, m, "persistent_tuned"]
        fallback = lookup[shape, m, "persistent_default"]
        print(f"{shape},{m},{baseline:.3f},{tuned:.3f},{tuned/baseline:.3f},{fallback/tuned:.3f}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
