"""Validate completed paired runs and print preliminary timing overheads."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(directory):
    records = defaultdict(dict)
    expected = ["round-0-mode-0", "round-1-mode-1", "round-2-mode-1", "round-3-mode-0"]
    compatibility = None
    workloads = {}
    for stem in expected:
        rows = [
            json.loads(line)
            for line in (directory / f"{stem}.jsonl").read_text().splitlines()
        ]
        if not rows or rows[-1]["type"] != "complete":
            raise ValueError(f"Incomplete worker: {stem}")
        metadata = rows[0]
        identity = {
            key: metadata[key]
            for key in (
                "model",
                "revision",
                "vllm_commit",
                "vllm_version",
                "torch",
                "python",
                "cuda",
                "gpu",
                "backend",
                "dependencies",
                "experiment_sha256",
            )
        }
        if compatibility is not None and identity != compatibility:
            raise ValueError("Environment differs between workers")
        compatibility = identity
        mode = metadata["mode"]
        if mode == "1" and rows[-1]["correctness_failures"]:
            raise ValueError(
                "Batch invariance failed: do not interpret timing as a valid result"
            )
        timings = defaultdict(list)
        for row in rows:
            if row["type"] != "timing":
                continue
            cell = (row["batch"], row["input_tokens"], row["output_tokens"])
            if cell in workloads and workloads[cell] != row["input_sha256"]:
                raise ValueError("Prompt workload differs between workers")
            workloads[cell] = row["input_sha256"]
            timings[cell].append(row["seconds"])
        for cell, values in timings.items():
            if len(values) != metadata["config"]["trials"]:
                raise ValueError("Missing timing trials")
            records[cell].setdefault(mode, []).append(statistics.median(values))
    for cell, modes in sorted(records.items()):
        if set(modes) != {"0", "1"} or any(len(v) != 2 for v in modes.values()):
            raise ValueError(f"Unpaired cell: {cell}")
        off, on = (statistics.median(modes[mode]) for mode in ["0", "1"])
        yield (*cell, off, on, 100 * (on / off - 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(
        "batch,input_tokens,output_tokens,off_seconds,on_seconds,latency_overhead_pct"
    )
    for row in summarize(args.directory):
        print(
            ",".join(
                f"{item:.6f}" if isinstance(item, float) else str(item) for item in row
            )
        )
