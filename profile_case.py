"""Profile one warmed workload separately from performance measurements."""

import argparse
import json
import os
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["0", "1"], required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--input-tokens", type=int, required=True)
    parser.add_argument("--output-tokens", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        parser.error("Use an immutable model commit SHA")
    if not 1 <= args.batch <= 16 or min(args.input_tokens, args.output_tokens) < 1:
        parser.error("Batch must be 1–16 and token lengths must be positive")
    if args.input_tokens + args.output_tokens > 2304:
        parser.error("The workload exceeds the experiment's context limit")
    if args.dry_run:
        print(json.dumps({**vars(args), "output": str(args.output)}, indent=2))
        return

    os.environ["VLLM_BATCH_INVARIANT"] = args.mode
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import LLM, SamplingParams

    args.output.mkdir(parents=True, exist_ok=False)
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
        attention_config={"backend": "FLASH_ATTN"},
        profiler_config={
            "profiler": "torch",
            "torch_profiler_dir": str(args.output.resolve()),
            "torch_profiler_with_stack": False,
            "torch_profiler_record_shapes": False,
        },
    )
    tokenizer = llm.get_tokenizer()
    prompts = []
    for index in range(args.batch):
        text = (
            f"Document {index}. Explain how numerical methods work. "
            f"Example number {index * 17 + 3}. "
        ) * (args.input_tokens + 1)
        tokens = tokenizer.encode(text, add_special_tokens=False)[: args.input_tokens]
        if len(tokens) != args.input_tokens:
            raise RuntimeError("Could not construct the exact-length input")
        prompts.append({"prompt_token_ids": tokens})
    sampling = SamplingParams(
        temperature=0,
        seed=42,
        max_tokens=args.output_tokens,
        min_tokens=args.output_tokens,
        ignore_eos=True,
    )
    for _ in range(2):
        llm.generate(prompts, sampling, use_tqdm=False)
    llm.start_profile(profile_prefix=f"mode-{args.mode}")
    try:
        for _ in range(3):
            llm.generate(prompts, sampling, use_tqdm=False)
    finally:
        llm.stop_profile()
    (args.output / "case.json").write_text(
        json.dumps({**vars(args), "output": str(args.output)}, indent=2)
    )


if __name__ == "__main__":
    main()
