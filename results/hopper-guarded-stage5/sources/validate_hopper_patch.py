"""Check the table change on CPU, then exercise the real persistent kernel on Hopper."""

import argparse
import ast
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

SOURCE = "vllm/model_executor/determinism/batch_invariant_configs.py"
SHAPE = (4096, 2048)
ROWS = (1024, 1025, 2047, 2048, 2049, 2105, 2304, 3072, 4095, 4096,
        4097, 8192, 16384)
TILE = {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "num_warps": 8, "num_stages": 3}


def load_cpu_table(source):
    """Run the upstream table and resolver with a stand-in for torch.bfloat16."""
    names = {"_MatmulMConfig", "_MatmulShapeConfig", "_get_matmul_config"}
    tree = ast.parse(source)
    nodes = [node for node in tree.body if
             (isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names)
             or (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                 and node.target.id in {"_BATCH_INVARIANT_MATMUL_TUNED_CONFIGS",
                                        "_HOPPER_GENERIC_MATMUL_CONFIG"})]
    env = {"NamedTuple": NamedTuple, "torch": SimpleNamespace(dtype=str, bfloat16="bf16", float32="fp32"),
           "_TUNED_MATMUL_CONFIGS_RESOLVED": True}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), SOURCE, "exec"), env)
    return env


def validate_tables(original, candidate, stages, guarded=False):
    before, after = map(load_cpu_table, (original, candidate))
    key = "_BATCH_INVARIANT_MATMUL_TUNED_CONFIGS"
    tables = before[key]
    if tables.keys() != after[key].keys():
        raise ValueError("Architecture list changed")
    for arch, table in tables.items():
        updated = after[key][arch]
        if table.keys() != updated.keys():
            raise ValueError(f"Shape list changed for {arch}")
        for shape in table:
            if (arch, shape) != ("hopper", SHAPE) and table[shape] != updated[shape]:
                raise ValueError(f"Unexpected table change for {arch}, {shape}")
    for env in (before, after):
        env["_TUNED_MATMUL_CONFIGS_FOR_DEVICE"] = env[key]["hopper"]
        env["_TUNED_MATMUL_ARCH_FAMILY"] = "hopper"
    rows = (*range(1, 16385), 32768, 65536)
    for m in rows:
        dtype_pairs = [("bf16", None), ("fp32", None)]
        if guarded:
            dtype_pairs.extend([("bf16", "bf16"), ("bf16", "fp32")])
        for dtype, out_dtype in dtype_pairs:
            expected = before["_get_matmul_config"](m, *SHAPE, dtype, {})
            if dtype == "bf16" and out_dtype != "fp32" and 2048 <= m <= 4096:
                if expected["BLOCK_SIZE_K"] != 128:
                    raise ValueError("Unexpected upstream reduction tile")
                expected = {**expected, **TILE, "num_stages": stages}
            options = {"out_dtype": out_dtype} if guarded else {}
            actual = after["_get_matmul_config"](m, *SHAPE, dtype, {}, **options)
            if actual != expected:
                raise ValueError(f"Unexpected tile at M={m}, {dtype}, {out_dtype}: {actual}")
    print(f"Verified table selection at {len(rows):,} row counts.")


def run_gpu(source_tree, original_path, output):
    os.environ["VLLM_BATCH_INVARIANT"] = "0"
    import torch
    import vllm
    from triton.runtime.errors import OutOfResources
    from vllm.model_executor.determinism import batch_invariant as bi

    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("Use a Hopper GPU")
    if source_tree.resolve() not in Path(vllm.__file__).resolve().parents:
        raise RuntimeError("Install vLLM from the patched source tree")
    spec = spec_from_file_location("hopper_unpatched_configs", original_path)
    original = module_from_spec(spec)
    spec.loader.exec_module(original)
    def control_lookup(m, n, k, dtype, default, *, out_dtype=None):
        return original._get_matmul_config(m, n, k, dtype, default)

    lookups = {"control": control_lookup, "candidate": bi._get_matmul_config}
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x", buffering=1) as stream, torch.inference_mode():
        def record(**entry):
            stream.write(json.dumps(entry) + "\n")

        record(type="metadata", gpu=torch.cuda.get_device_name(), torch=torch.__version__,
               cuda=torch.version.cuda, source_commit=subprocess.check_output(
                   ["git", "-C", source_tree, "rev-parse", "HEAD"], text=True).strip())
        n, k = SHAPE
        failures = 0
        launch_failures = set()
        for seed in (17, 43, 101):
            torch.manual_seed(seed)
            weight = (torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * .02).t()
            x = torch.randn((max(ROWS), k), device="cuda", dtype=torch.bfloat16)
            if seed == 43:
                x[:, ::64] *= 16
            if seed == 101:
                x[x.abs() < .7] = 0
            needle = x[:1].clone()
            for dtype in (torch.bfloat16, torch.float32):
                bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
                with patch.object(bi, "_get_matmul_config", lookups["control"]):
                    reference = bi.matmul_persistent(needle, weight, out_dtype=dtype)
                for m in ROWS:
                    x[m - 1].copy_(needle[0])
                    outputs = {}
                    for name, lookup in lookups.items():
                        case = (name, m, str(dtype))
                        if case in launch_failures:
                            continue
                        try:
                            with patch.object(bi, "_get_matmul_config", lookup):
                                outputs[name] = bi.matmul_persistent(x[:m], weight, out_dtype=dtype)
                        except OutOfResources as error:
                            launch_failures.add(case)
                            record(type="launch_failure", variant=name, m=m, seed=seed,
                                   output_dtype=str(dtype), error=str(error))
                    if len(outputs) != len(lookups):
                        continue
                    offset = m - 1
                    changed = int((outputs["control"].view(bits) != outputs["candidate"].view(bits)).sum())
                    row_changed = {
                        name: int((value[offset:offset + 1].view(bits) != reference.view(bits)).sum())
                        for name, value in outputs.items()
                    }
                    failures += bool(changed or any(row_changed.values()))
                    record(type="numerical", m=m, seed=seed, output_dtype=str(dtype),
                           compared_elements=m * n, changed_elements=changed,
                           needle_changed_elements=row_changed)
                    if seed != 17 or dtype != torch.bfloat16:
                        continue
                    graphs = {}
                    for name, lookup in lookups.items():
                        with patch.object(bi, "_get_matmul_config", lookup):
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                for _ in range(8):
                                    result = bi.matmul_persistent(x[:m], weight, out_dtype=dtype)
                        graphs[name] = graph, result
                    samples = defaultdict(list)
                    order = list(graphs)
                    rng = random.Random(m)
                    for trial in range(15):
                        rng.shuffle(order)
                        for name in order:
                            start = torch.cuda.Event(enable_timing=True)
                            end = torch.cuda.Event(enable_timing=True)
                            start.record()
                            for _ in range(4):
                                graphs[name][0].replay()
                            end.record()
                            end.synchronize()
                            us = start.elapsed_time(end) * 1000 / 32
                            samples[name].append(us)
                            record(type="timing", m=m, variant=name, trial=trial, us=us)
                    print(m, {name: round(statistics.median(v), 2) for name, v in samples.items()},
                          flush=True)
        record(type="complete", numerical_failures=failures, launch_failures=len(launch_failures))
        if failures or launch_failures:
            raise RuntimeError(f"{failures} bitwise failures, {len(launch_failures)} launch failures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Checkout with patch applied")
    parser.add_argument("--guarded", action="store_true")
    parser.add_argument("--stages", type=int, choices=(2, 3), default=3)
    parser.add_argument("--output", type=Path, help="Run Hopper checks and save GPU JSONL")
    args = parser.parse_args()
    original = subprocess.check_output(["git", "-C", args.source, "show", "HEAD:" + SOURCE],
                                       text=True)
    validate_tables(original, (args.source / SOURCE).read_text(), args.stages, args.guarded)
    if args.output:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            path = Path(directory) / "original.py"
            path.write_text(original)
            run_gpu(args.source, path, args.output)


if __name__ == "__main__":
    main()
