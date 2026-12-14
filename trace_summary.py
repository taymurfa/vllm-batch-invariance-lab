"""Rank GPU kernel work in PyTorch Chrome traces; not a latency benchmark."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(
        set(args.directory.rglob("*.json.gz")) | set(args.directory.rglob("*.json"))
    )
    summaries = []
    rows = []
    for path in files:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            data = json.load(stream)
        if not isinstance(data, dict) or "traceEvents" not in data:
            continue
        kernels = [
            event
            for event in data["traceEvents"]
            if event.get("cat") == "kernel" and event.get("ph") == "X"
        ]
        if not kernels:
            continue
        totals = defaultdict(lambda: [0, 0.0])
        for kernel in kernels:
            totals[kernel["name"]][0] += 1
            totals[kernel["name"]][1] += float(kernel["dur"])
        total_ms = sum(value[1] for value in totals.values()) / 1000
        span_ms = (
            max(k["ts"] + k["dur"] for k in kernels) - min(k["ts"] for k in kernels)
        ) / 1000
        ranked = sorted(totals.items(), key=lambda item: item[1][1], reverse=True)
        for name, (count, duration) in ranked:
            rows.append(
                [
                    str(path.relative_to(args.directory)),
                    name,
                    count,
                    duration / 1000,
                    duration / count,
                ]
            )
        summaries.append(
            {
                "trace": str(path.relative_to(args.directory)),
                "kernel_calls": len(kernels),
                "summed_kernel_ms": total_ms,
                "first_to_last_kernel_span_ms": span_ms,
                "top_kernels": [
                    {"name": name, "calls": count, "total_ms": duration / 1000}
                    for name, (count, duration) in ranked[:12]
                ],
            }
        )
    if not rows:
        raise RuntimeError("No GPU kernel events found; inspect profiler logs")
    with args.csv.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["trace", "kernel", "calls", "total_ms", "mean_us"])
        writer.writerows(rows)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
