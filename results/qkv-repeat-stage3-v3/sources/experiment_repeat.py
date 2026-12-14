"""Independent full-grid ABBA repetition with phase and JIT diagnostics."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import experiment


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=["control", "candidate"])
    parser.add_argument("--round", type=int, default=0)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    if args.variant:
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        os.environ["LAB_QKV_CANDIDATE"] = str(int(args.variant == "candidate"))
        import vllm

        original_llm = vllm.LLM

        def create_llm(**kwargs):
            return original_llm(
                **kwargs, worker_extension_cls="qkv_repeat_worker.QKVRepeatWorker",
                jit_monitor_verbose=True,
            )

        vllm.LLM = create_llm
        worker_args = argparse.Namespace(
            model="Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
            vllm_source="/opt/vllm", output=str(args.output), backend="FLASH_ATTN",
            trials=30, warmups=5, diagnostics=True, smoke=False, mode="1", round=args.round, variant=args.variant,
            driver_sha256=sha(Path(__file__)),
            candidate_sha256=sha(directory / "qkv_candidate_worker.py"),
            diagnostics_sha256=sha(directory / "qkv_repeat_worker.py"),
        )
        experiment.worker(worker_args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "plan.json").write_text(json.dumps({
        "variants": ["control", "candidate", "candidate", "control"],
        "cells": experiment.cells(False), "trials": 30, "warmups": 5,
        "driver_sha256": sha(Path(__file__)),
        "experiment_sha256": sha(directory / "experiment.py"),
        "candidate_sha256": sha(directory / "qkv_candidate_worker.py"),
        "diagnostics_sha256": sha(directory / "qkv_repeat_worker.py"),
    }, indent=2))
    with (args.output / "gpu-telemetry.csv").open("w") as telemetry:
        monitor = subprocess.Popen([
            "nvidia-smi", "--query-gpu=timestamp,pstate,temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory,utilization.gpu,memory.used",
            "--format=csv", "--loop-ms=1000"], stdout=telemetry, stderr=subprocess.STDOUT)
        try:
            for index, variant in enumerate(["control", "candidate", "candidate", "control"]):
                with (args.output / f"worker-{index}.log").open("w") as log:
                    subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), "--output", str(args.output),
                         "--variant", variant, "--round", str(index)],
                        env={**os.environ, "VLLM_BATCH_INVARIANT": "1",
                             "VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
                        stdout=log, stderr=subprocess.STDOUT, check=True,
                    )
                print(f"Finished QKV worker {index + 1}/4 ({variant})", flush=True)
        finally:
            monitor.terminate()
            monitor.wait(timeout=5)
    print("QKV_REPEAT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
