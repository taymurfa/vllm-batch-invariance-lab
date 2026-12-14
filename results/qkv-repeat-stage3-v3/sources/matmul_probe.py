"""Isolate existing BF16 matmul kernels; CUDA-event timing and exact row checks."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

DEFAULT = {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
           "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8}
SHAPES = {"qkv_proj": (4096, 2048), "o_proj": (2048, 2048),
          "gate_up_proj": (12288, 2048), "down_proj": (2048, 6144),
          "lm_head": (151936, 2048)}
COMMIT = "8498899ac1ddb5e1a2910d3e0fbf0c01d6006b13"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("/opt/vllm"))
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 8, 16, 128, 2048, 4096])
    parser.add_argument("--shapes", nargs="+", choices=SHAPES, default=list(SHAPES))
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--stream-weights", action="store_true")
    parser.add_argument("--qkv-candidates", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.rows) < 1 or max(args.rows) > 4097 or args.trials < 3:
        parser.error("Rows must be 1–4097, trials at least 3")
    if args.qkv_candidates and args.shapes != ["qkv_proj"]:
        parser.error("QKV candidates require --shapes qkv_proj")
    methods = ["torch_strict", "persistent_default", "persistent_tuned"]
    if args.qkv_candidates:
        methods += ["candidate_128x128", "candidate_128x256"]
    if args.dry_run:
        print(json.dumps({"shapes_n_k": SHAPES, "rows": args.rows,
                          "stream_weights": args.stream_weights,
                          "methods": methods}, indent=2))
        return
    os.environ["VLLM_BATCH_INVARIANT"] = "0"
    import torch
    from vllm.model_executor.determinism import batch_invariant as bi
    from vllm.model_executor.determinism.batch_invariant_configs import _get_matmul_config

    commit = subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMIT:
        raise RuntimeError("Unexpected vLLM source commit")
    if subprocess.check_output(["git", "-C", str(args.source), "diff", "--name-only"], text=True).strip():
        raise RuntimeError("Source checkout has tracked edits")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    metadata = {
        "type": "metadata", "source_commit": commit, "python": sys.version,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "sms": sms,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip(),
        "timestamp": time.time(), "trials": args.trials,
        "timing": "CUDA graph: 32 calls sharing a fixed output, 10 replays per sample; events; excludes compilation/capture/host wrapper/allocation",
        "stream_weights": args.stream_weights,
        "methods": methods,
        "qkv_candidates": args.qkv_candidates,
        "torch_baseline": "reduced BF16 reduction disabled; not identical to default inference path",
        "weights": "synthetic Gaussian, scaled by 0.02; row-major weight transposed as in linear",
    }
    with (args.output / "measurements.jsonl").open("w", buffering=1) as stream:
        def emit(row):
            stream.write(json.dumps(row) + "\n")

        emit(metadata)

        def config_for(method, m, n, k):
            if method == "persistent_default":
                return DEFAULT.copy()
            config = _get_matmul_config(m, n, k, torch.bfloat16, DEFAULT.copy())
            if method.startswith("candidate_") and 2048 <= m <= 4096:
                config = {**config, "BLOCK_SIZE_M": 128, "num_warps": 8,
                          "BLOCK_SIZE_N": 128 if method == "candidate_128x128" else 256,
                          "num_stages": 3 if method == "candidate_128x128" else 2}
            return config

        def operation(method, a, b, c):
            if method == "torch_strict":
                return lambda: torch.mm(a, b, out=c)
            m, k = a.shape
            n = b.shape[1]
            config = config_for(method, m, n, k)
            grid = (min(sms, bi.triton.cdiv(m, config["BLOCK_SIZE_M"]) *
                        bi.triton.cdiv(n, config["BLOCK_SIZE_N"])),)
            return lambda: bi.matmul_kernel_persistent[grid](
                a, b, c, None, m, n, k, *a.stride(), *b.stride(),
                *c.stride(), 0, NUM_SMS=sms, A_LARGE=False, B_LARGE=False,
                C_LARGE=False, HAS_BIAS=False, **config,
            )

        total_failures = 0
        for name in args.shapes:
            n, k = SHAPES[name]
            torch.manual_seed(42)
            b = (torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.02).t()
            weight_bytes = n * k * 2
            copies = (min(32, 2 ** math.ceil(math.log2(max(1, 128 * 1024**2 / weight_bytes))))
                      if args.stream_weights else 1)
            weights = [b] + [b.t().clone().t() for _ in range(copies - 1)]
            emit({"type": "weight_pool", "shape": name, "copies": copies,
                  "total_bytes": copies * weight_bytes})
            # lm_head sees selected hidden states rather than every prompt token.
            rows = [m for m in args.rows if name != "lm_head" or m <= 16]
            for m in rows:
                a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                c = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
                gold = None
                if args.qkv_candidates:
                    gold = torch.empty_like(c)
                    operation("persistent_tuned", a, b, gold)()
                reference = a[:min(m, 4)].float() @ b.float()
                order = methods.copy()
                random.Random(42 + m).shuffle(order)
                for method in order:
                    fn = operation(method, a, b, c)
                    for _ in range(5):
                        fn()
                    torch.cuda.synchronize()
                    delta = c[:len(reference)].float() - reference
                    mismatched_vs_tuned = None
                    if method.startswith("candidate_"):
                        mismatched_vs_tuned = int((c.view(torch.int16) != gold.view(torch.int16)).sum())
                        total_failures += bool(mismatched_vs_tuned)
                    emit({"type": "accuracy", "shape": name, "m": m, "method": method,
                          "finite": bool(torch.isfinite(c).all()),
                          "mismatched_vs_tuned": mismatched_vs_tuned,
                          "max_abs_error_fp32": delta.abs().max().item(),
                          "normalized_rmse_fp32": (delta.square().mean().sqrt() /
                                                     reference.square().mean().sqrt()).item()})
                    graph = torch.cuda.CUDAGraph()
                    graph_ops = [operation(method, a, weight, c) for weight in weights]
                    for op in graph_ops:
                        op()
                    torch.cuda.synchronize()
                    with torch.cuda.graph(graph):
                        for index in range(32):
                            graph_ops[index % copies]()
                    samples = []
                    for trial in range(args.trials):
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(10):
                            graph.replay()
                        end.record()
                        end.synchronize()
                        elapsed_us = start.elapsed_time(end) * 1000 / 320
                        samples.append(elapsed_us)
                        emit({"type": "timing", "shape": name, "m": m, "n": n, "k": k,
                              "method": method, "trial": trial, "us": elapsed_us,
                              "config": None if method == "torch_strict" else config_for(method, m, n, k)})
                    print(name, m, method, round(statistics.median(samples), 3), "us", flush=True)
                    del graph
            # Probe both sides of every tuned M-bucket boundary, including row position.
            check_rows = [1, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 256, 257,
                          512, 513, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097]
            if name == "lm_head":
                check_rows = [1, 4, 5, 8, 9, 16]
            for seed in [17, 43]:
                torch.manual_seed(seed)
                needle = torch.randn((1, k), device="cuda", dtype=torch.bfloat16)
                for method in methods:
                    ref = torch.empty((1, n), device="cuda", dtype=torch.bfloat16)
                    operation(method, needle, b, ref)()
                    for m in check_rows:
                        a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                        c = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
                        fn = operation(method, a, b, c)
                        for position in sorted({0, m // 2, m - 1}):
                            a[position].copy_(needle[0])
                            fn()
                            got = c[position:position + 1]
                            mismatches = int((got.view(torch.int16) != ref.view(torch.int16)).sum())
                            if method == "persistent_tuned" or method.startswith("candidate_"):
                                total_failures += bool(mismatches)
                            emit({"type": "invariance", "shape": name, "seed": seed,
                                  "method": method, "m": m, "position": position,
                                  "mismatched_elements": mismatches,
                                  "max_abs_difference": (got.float() - ref.float()).abs().max().item()})
            del b, weights, graph_ops
        emit({"type": "complete", "tuned_invariance_failures": total_failures})
        if total_failures:
            raise RuntimeError("Existing tuned path failed exact invariance checks")
    print("MATMUL_PROBE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
