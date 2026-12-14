"""Validate the paired BI-on model comparison and exact cross-variant checks."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    timings = defaultdict(lambda: defaultdict(list))
    numerical = []
    environment = None
    workloads = {}
    variability = []
    for index, variant in enumerate(["control", "candidate", "candidate", "control"]):
        path = args.directory / f"round-{index}-mode-1.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        metadata = records[0]
        if records[-1].get("type") != "complete" or records[-1]["correctness_failures"]:
            raise ValueError(f"Incomplete or failing worker: {path}")
        if metadata["mode"] != "1" or metadata["config"]["variant"] != variant:
            raise ValueError("Incorrect worker variant")
        identity = {key: metadata[key] for key in [
            "model", "revision", "vllm_commit", "vllm_version", "torch", "python",
            "cuda", "gpu", "backend", "dependencies", "experiment_sha256"]}
        identity.update({key: metadata["config"][key]
                         for key in ["driver_sha256", "candidate_sha256"]})
        if environment is not None and identity != environment:
            raise ValueError("Environment differs between workers")
        environment = identity
        cells = defaultdict(list)
        checks = []
        for row in records:
            if row["type"] == "timing":
                cell = (row["batch"], row["input_tokens"], row["output_tokens"])
                if cell in workloads and workloads[cell] != row["input_sha256"]:
                    raise ValueError("Workload differs")
                workloads[cell] = row["input_sha256"]
                cells[cell].append(row["seconds"])
            elif row["type"] == "correctness":
                if not row["match"] or row["reference"] != row["observed"]:
                    raise ValueError("Numerical check failed")
                checks.append(row)
        if len(checks) != 18:
            raise ValueError("Missing numerical checks")
        numerical.append(checks)
        if set(cells) != {(16, 2048, 1), (16, 2048, 128)}:
            raise ValueError("Unexpected timing cells")
        for cell, values in cells.items():
            if len(values) != 10:
                raise ValueError("Missing timing trials")
            if any(not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError("Invalid timing sample")
            median = statistics.median(values)
            timings[cell][variant].append(median)
            variability.append([index, variant, *cell, median, min(values), max(values)])
    if any(checks != numerical[0] for checks in numerical[1:]):
        raise ValueError("Cross-variant numerical results differ")
    result = []
    for cell, variants in sorted(timings.items()):
        control = statistics.median(variants["control"])
        candidate = statistics.median(variants["candidate"])
        result.append([*cell, control, candidate, 100 * (candidate / control - 1)])
    with (args.directory / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["batch", "input_tokens", "output_tokens", "control_seconds", "candidate_seconds", "latency_change_pct"])
        writer.writerows(result)
    with (args.directory / "variability.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["round", "variant", "batch", "input_tokens", "output_tokens", "median_seconds", "min_seconds", "max_seconds"])
        writer.writerows(variability)
    report = {"checks_per_worker": 18, "all_four_workers_exactly_equal": True,
              "environment": environment, "rows": result, "process_medians": variability}
    (args.directory / "validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
