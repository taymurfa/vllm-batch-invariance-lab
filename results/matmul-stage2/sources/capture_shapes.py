"""Record matmul calls during initialization/capture and a diagnostic generation."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path


class ShapeCaptureWorker:
    def init_worker_extension(self):
        import torch
        import vllm.model_executor.determinism.batch_invariant as bi

        self.lab_shape_counts = Counter()
        self.lab_shape_phase = "initialization"
        original = bi.matmul_persistent
        self.lab_original_matmul = original

        def observed(a, b, bias=None, out_dtype=None):
            config = bi._get_matmul_config(
                a.shape[0], b.shape[1], a.shape[1], a.dtype,
                {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128,
                 "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8,
                 "num_stages": 3, "num_warps": 8},
            )
            key = json.dumps({
                "phase": self.lab_shape_phase,
                "stream_capturing": torch.cuda.is_current_stream_capturing(),
                "m": a.shape[0], "n": b.shape[1], "k": a.shape[1],
                "a_stride": list(a.stride()), "b_stride": list(b.stride()),
                "dtype": str(a.dtype), "config": config,
            }, sort_keys=True)
            self.lab_shape_counts[key] += 1
            return original(a, b, bias=bias, out_dtype=out_dtype)

        bi.matmul_persistent = observed

    def lab_begin_generation(self):
        self.lab_shape_phase = "generation"

    def lab_get_shapes(self):
        return [{**json.loads(key), "python_calls": count}
                for key, count in self.lab_shape_counts.items()]

    def destroy_worker_extension(self):
        import vllm.model_executor.determinism.batch_invariant as bi
        bi.matmul_persistent = self.lab_original_matmul


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
    from vllm import LLM, SamplingParams

    llm = LLM(
        model="Qwen/Qwen3-1.7B", revision=args.revision,
        tokenizer_revision=args.revision, dtype="bfloat16", seed=42,
        tensor_parallel_size=1, max_model_len=2304, max_num_seqs=16,
        max_num_batched_tokens=4096, gpu_memory_utilization=0.8,
        enable_prefix_caching=False, attention_config={"backend": "FLASH_ATTN"},
        worker_extension_cls="capture_shapes.ShapeCaptureWorker",
    )
    tokenizer = llm.get_tokenizer()
    prompts = []
    for index in range(16):
        text = (f"Document {index}. Explain how numerical methods work. "
                f"Example number {index * 17 + 3}. ") * 2049
        prompts.append({"prompt_token_ids": tokenizer.encode(
            text, add_special_tokens=False)[:2048]})
    llm.collective_rpc("lab_begin_generation")
    llm.generate(prompts, SamplingParams(
        temperature=0, seed=42, max_tokens=128, min_tokens=128, ignore_eos=True,
    ), use_tqdm=False)
    shapes = llm.collective_rpc("lab_get_shapes")
    (args.output / "shapes.json").write_text(json.dumps({
        "revision": args.revision, "workers": shapes,
        "note": "Python calls include capture/warmup. Graph replays are not counted. Diagnostic instrumentation changes host overhead; no latency claim.",
    }, indent=2))
    print("SHAPE_CAPTURE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
