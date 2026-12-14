"""Validate the independent full-grid repeat, JIT phases, and descriptive tails."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
import itertools


def gc_intervals(events, source):
    pending = {}
    result = []
    for event in events:
        generation = event["generation"]
        if event["event"] == "start":
            pending[generation] = event
        elif generation in pending:
            start = pending.pop(generation)
            result.append({"source": source, "generation": generation,
                "start_ns": start["wall_ns"], "end_ns": event["wall_ns"],
                "seconds": (event["wall_ns"] - start["wall_ns"]) / 1e9})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    raw_values = defaultdict(lambda: defaultdict(list))
    diagnostic_reports = []
    outliers = []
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
        prewarm = [row for row in records if row["type"] == "prewarm"]
        if len(prewarm) != 1 or any(worker["calls"] != 259 for worker in prewarm[0]["workers"]):
            raise ValueError("Missing or unexpected explicit prewarm")
        identity = {key: metadata[key] for key in [
            "model", "revision", "vllm_commit", "vllm_version", "torch", "python",
            "cuda", "gpu", "backend", "dependencies", "experiment_sha256"]}
        identity.update({key: metadata["config"][key]
                         for key in ["driver_sha256", "candidate_sha256", "diagnostics_sha256"]})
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
        if set(cells) != set(itertools.product([1, 8, 16], [128, 2048], [1, 128])):
            raise ValueError("Unexpected timing cells")
        for cell, values in cells.items():
            if len(values) != 30:
                raise ValueError("Missing timing trials")
            if any(not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError("Invalid timing sample")
            median = statistics.median(values)
            timings[cell][variant].append(median)
            raw_values[cell][variant].extend(values)
            variability.append([index, variant, *cell, median, min(values), max(values)])
        diagnostic = [r for r in records if r["type"] == "diagnostics"]
        if len(diagnostic) != 1:
            raise ValueError("Missing diagnostics")
        diagnostic = diagnostic[0]
        worker_jit = [e for w in diagnostic["workers"] for e in w["jit_events"]]
        timed_jit = [e for e in worker_jit if e["phase"]["name"] == "measurement"]
        if timed_jit:
            raise ValueError(f"JIT events during measurement: {timed_jit}")
        diagnostic_reports.append({"round": index, "variant": variant,
            "jit_events": worker_jit, "qkv_boundary_configs": diagnostic["workers"][0]["qkv_boundary_configs"]})
        intervals = gc_intervals(diagnostic["client_gc_events"], "client")
        for rank, worker in enumerate(diagnostic["workers"]):
            intervals += gc_intervals(worker["gc_events"], f"engine-{rank}")
        for row in records:
            if row["type"] != "timing":
                continue
            cell = (row["batch"], row["input_tokens"], row["output_tokens"])
            if row["seconds"] > max(1.25 * statistics.median(cells[cell]), statistics.median(cells[cell]) + .05):
                outliers.append({"round": index, "variant": variant, **row,
                    "overlapping_gc_intervals": [e for e in intervals if e["start_ns"] <= row["wall_end_ns"] and e["end_ns"] >= row["wall_start_ns"]]})
    if any(checks != numerical[0] for checks in numerical[1:]):
        raise ValueError("Cross-variant numerical results differ")
    control_configs = {row["m"]: row["config"] for row in diagnostic_reports[0]["qkv_boundary_configs"]}
    for diagnostic in diagnostic_reports:
        configs = {row["m"]: row["config"] for row in diagnostic["qkv_boundary_configs"]}
        for m in [2047, 2048, 4096, 4097]:
            expected = control_configs[m]
            if diagnostic["variant"] == "candidate" and 2048 <= m <= 4096:
                expected = {**expected, "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128,
                            "num_warps": 8, "num_stages": 3}
            if configs[m] != expected:
                raise ValueError("Unexpected candidate boundary configuration")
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
    descriptive = []
    for cell, variants in sorted(raw_values.items()):
        for variant, values in variants.items():
            descriptive.append({"cell": cell, "variant": variant, "n": len(values),
                "mean_seconds": statistics.mean(values), "median_seconds": statistics.median(values),
                "p95_seconds": statistics.quantiles(values, n=100, method="inclusive")[94],
                "max_seconds": max(values)})
    report = {"diagnostics": diagnostic_reports, "outliers": outliers,
              "descriptive_pooled_samples": descriptive, "checks_per_worker": 18, "all_four_workers_exactly_equal": True,
              "environment": environment, "rows": result, "process_medians": variability}
    (args.directory / "validation.json").write_text(json.dumps(report, indent=2))
    with (args.directory / "descriptive-latencies.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["batch", "input_tokens", "output_tokens", "variant", "n",
                         "mean_seconds", "pooled_median_seconds", "p95_seconds", "max_seconds"])
        for row in descriptive:
            writer.writerow([*row["cell"], row["variant"], row["n"], row["mean_seconds"],
                             row["median_seconds"], row["p95_seconds"], row["max_seconds"]])
    (args.directory / "regression-flags.json").write_text(json.dumps({
        "rule": "Median increase >3%; descriptive screen, not a significance test",
        "flagged_cells": [row for row in result if row[5] > 3],
        "large_spike_rule": "Trial >max(1.25*process-cell median, median+0.05s)",
        "large_spike_count": len(outliers),
    }, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "environment"}, indent=2))


if __name__ == "__main__":
    main()
