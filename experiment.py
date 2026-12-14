"""Controlled first-pass vLLM batch-invariance experiment."""

import argparse
import csv
import gc
import hashlib
import itertools
import json
import math
import os
import random
import re
import resource
import subprocess
import sys
import time
from pathlib import Path


def command_output(command):
    return subprocess.check_output(command, text=True).strip()


def emit(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def cells(smoke):
    return list(
        itertools.product(
            [1, 8] if smoke else [1, 8, 16],
            [128] if smoke else [128, 2048],
            [1, 16] if smoke else [1, 128],
        )
    )


def signature(output):
    completion = output.outputs[0]
    if completion.logprobs is None:
        raise RuntimeError("Correctness run did not return logprobs")
    if any(
        not math.isfinite(value.logprob)
        for step in completion.logprobs
        for value in step.values()
    ):
        raise RuntimeError("Correctness run returned non-finite logprobs")
    return {
        "tokens": list(completion.token_ids),
        "returned_logprobs": [
            {
                str(token): float(value.logprob).hex()
                for token, value in sorted(step.items())
            }
            for step in completion.logprobs
        ],
    }


def worker(args):
    # The parent sets the mode before this process imports torch or vLLM.
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    gpu_rows = list(
        csv.reader(
            command_output(
                ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"]
            ).splitlines()
        )
    )
    if not torch.version.cuda or not gpu_rows or float(gpu_rows[0][1]) < 8:
        raise RuntimeError("Use a dedicated NVIDIA Ampere-or-newer GPU")
    source = Path(args.vllm_source).resolve()
    if source not in Path(vllm.__file__).resolve().parents:
        raise RuntimeError("Imported vLLM does not come from --vllm-source")
    metadata = {
        "type": "metadata",
        "mode": args.mode,
        "round": args.round,
        "model": args.model,
        "revision": args.revision,
        "vllm_commit": command_output(["git", "-C", str(source), "rev-parse", "HEAD"]),
        "vllm_version": vllm.__version__,
        "torch": torch.__version__,
        "python": sys.version,
        "cuda": torch.version.cuda,
        "gpu": gpu_rows[0][0].strip(),
        "backend": args.backend,
        "nvidia_smi": command_output(["nvidia-smi"]),
        "dependencies": command_output([sys.executable, "-m", "pip", "freeze"])
        if subprocess.run(
            [sys.executable, "-m", "pip", "--version"], capture_output=True, check=False
        ).returncode
        == 0
        else command_output(["uv", "pip", "freeze", "--python", sys.executable]),
        "environment": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("VLLM_", "CUDA_", "NCCL_"))
        },
        "experiment_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config": vars(args),
    }
    output_path = Path(args.output) / f"round-{args.round}-mode-{args.mode}.jsonl"
    emit(output_path, metadata)
    started = time.perf_counter()
    llm = LLM(
        model=args.model,
        revision=args.revision,
        tokenizer_revision=args.revision,
        dtype="bfloat16",
        tensor_parallel_size=1,
        seed=42,
        max_model_len=2304,
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.8,
        enable_prefix_caching=False,
        attention_config={"backend": args.backend},
    )
    emit(
        output_path,
        {"type": "initialization", "seconds": time.perf_counter() - started},
    )
    tokenizer = llm.get_tokenizer()
    diagnostics = getattr(args, "diagnostics", False)
    phase = {}
    gc_events = []

    def record_gc(event, info):
        gc_events.append({"wall_ns": time.time_ns(), "event": event,
                          "generation": info["generation"], "phase": phase.copy()})

    def set_phase(name, cell=None):
        if diagnostics:
            phase.clear()
            phase.update({"name": name, "cell": cell})
            llm.collective_rpc("lab_repeat_phase", args=(phase.copy(),))
            emit(output_path, {"type": "phase", "wall_ns": time.time_ns(), **phase})

    if diagnostics:
        gc.callbacks.append(record_gc)
        set_phase("prewarm")
        emit(output_path, {"type": "prewarm", "workers": llm.collective_rpc("lab_repeat_prewarm")})

    def prompt(index, length):
        text = (
            f"Document {index}. Explain how numerical methods work. "
            f"Example number {index * 17 + 3}. "
        ) * (length + 1)
        tokens = tokenizer.encode(text, add_special_tokens=False)[:length]
        if len(tokens) != length:
            raise RuntimeError("Could not construct exact-length input")
        return {"prompt_token_ids": tokens}

    plan = cells(args.smoke)
    random.Random(42).shuffle(plan)
    for batch, input_tokens, output_tokens in plan:
        prompts = [prompt(i, input_tokens) for i in range(batch)]
        sampling = SamplingParams(
            temperature=0,
            seed=42,
            max_tokens=output_tokens,
            min_tokens=output_tokens,
            ignore_eos=True,
        )
        digest = hashlib.sha256(
            json.dumps(prompts, sort_keys=True).encode()
        ).hexdigest()
        # Warm the exact cell, including its decode path; exclude JIT and startup.
        set_phase("warmup", [batch, input_tokens, output_tokens])
        for _ in range(getattr(args, "warmups", 2)):
            llm.generate(prompts, sampling, use_tqdm=False)
        set_phase("measurement", [batch, input_tokens, output_tokens])
        for trial in range(args.trials):
            usage = resource.getrusage(resource.RUSAGE_SELF) if diagnostics else None
            wall_start = time.time_ns() if diagnostics else None
            started = time.perf_counter()
            outputs = llm.generate(prompts, sampling, use_tqdm=False)
            elapsed = time.perf_counter() - started
            wall_end = time.time_ns() if diagnostics else None
            after = resource.getrusage(resource.RUSAGE_SELF) if diagnostics else None
            count = sum(len(item.outputs[0].token_ids) for item in outputs)
            if count != batch * output_tokens:
                raise RuntimeError("Generated token count differs from fixed workload")
            emit(
                output_path,
                {
                    "type": "timing",
                    "batch": batch,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "trial": trial,
                    "seconds": elapsed,
                    "generated_tokens": count,
                    "output_tokens_per_second": count / elapsed,
                    "input_sha256": digest,
                    **({"wall_start_ns": wall_start, "wall_end_ns": wall_end,
                        "client_cpu_seconds": after.ru_utime + after.ru_stime - usage.ru_utime - usage.ru_stime,
                        "client_minor_faults": after.ru_minflt - usage.ru_minflt,
                        "client_major_faults": after.ru_majflt - usage.ru_majflt,
                        "client_involuntary_switches": after.ru_nivcsw - usage.ru_nivcsw,
                        "client_voluntary_switches": after.ru_nvcsw - usage.ru_nvcsw}
                       if diagnostics else {}),
                },
            )

    # Numerical checks are untimed: returning logprobs changes the workload.
    set_phase("correctness")
    checks = SamplingParams(
        temperature=0,
        seed=42,
        max_tokens=16,
        min_tokens=16,
        ignore_eos=True,
        logprobs=5,
    )
    failures = 0
    for target_length in [32] if args.smoke else [32, 256, 1024]:
        target = prompt(101, target_length)
        reference = signature(llm.generate([target], checks, use_tqdm=False)[0])
        for batch in [1, 8, 16]:
            for order_seed in [11, 29]:
                rng = random.Random(order_seed)
                mixed = [
                    prompt(i, rng.choice([32, 128, 512, 1024]))
                    for i in range(batch - 1)
                ]
                rng.shuffle(mixed)
                position = rng.randrange(batch)
                mixed.insert(position, target)
                observed = signature(
                    llm.generate(mixed, checks, use_tqdm=False)[position]
                )
                match = reference == observed
                failures += not match
                emit(
                    output_path,
                    {
                        "type": "correctness",
                        "target_length": target_length,
                        "batch": batch,
                        "order_seed": order_seed,
                        "position": position,
                        "match": match,
                        "reference": reference,
                        "observed": observed,
                    },
                )
    if diagnostics:
        gc.callbacks.remove(record_gc)
        emit(output_path, {"type": "diagnostics", "workers": llm.collective_rpc("lab_repeat_report"),
                           "client_gc_events": gc_events})
    emit(output_path, {"type": "complete", "correctness_failures": failures})
    if args.mode == "1" and failures:
        raise RuntimeError(f"Batch-invariant mode failed {failures} numerical checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--revision", help="Immutable Hugging Face model commit SHA")
    parser.add_argument("--vllm-source", help="Clean, installed editable vLLM checkout")
    parser.add_argument("--output", default="results/first-run")
    parser.add_argument(
        "--backend", choices=["FLASH_ATTN", "TRITON_ATTN"], default="FLASH_ATTN"
    )
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mode", choices=["0", "1"], help=argparse.SUPPRESS)
    parser.add_argument("--round", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.dry_run:
        print(
            json.dumps(
                {
                    "cells": cells(args.smoke),
                    "warmups_per_cell": 2,
                    "trials": args.trials,
                    "mode_order": [0, 1, 1, 0],
                    "config": vars(args),
                },
                indent=2,
            )
        )
        return
    if not args.revision or not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        parser.error("--revision must be a full, immutable model commit SHA")
    if not args.vllm_source:
        parser.error("--vllm-source is required")
    if sys.version_info[:3] < (3, 13, 13) or (
        sys.version_info[:2] == (3, 14) and sys.version_info[:3] < (3, 14, 4)
    ):
        parser.error("Performance work requires Python 3.13.13+ or 3.14.4+")
    if command_output(["git", "-C", args.vllm_source, "status", "--porcelain"]):
        parser.error("Use a clean vLLM checkout so the source baseline is reproducible")
    if args.mode is not None:
        worker(args)
        return
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=False)
    emit(destination / "plan.jsonl", {"config": vars(args), "cells": cells(args.smoke)})
    # One fresh interpreter per mode; ABBA reduces simple run-order effects.
    for index, mode in enumerate([0, 1, 1, 0]):
        environment = dict(
            os.environ,
            VLLM_BATCH_INVARIANT=str(mode),
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
        )
        with (destination / f"worker-{index}.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--mode",
                    str(mode),
                    "--round",
                    str(index),
                ],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        print(f"Finished worker {index + 1}/4 (batch invariance={mode})", flush=True)


if __name__ == "__main__":
    main()
