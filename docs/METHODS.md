# Methods and limitations

Experiments were run on December 13, 2026. This is a model-specific research
harness and a bounded worker-hook experiment, not a general inference feature.

## Environment and timing

- Model: Qwen/Qwen3-1.7B at immutable revision
  `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, BF16, tensor parallel size 1.
- vLLM source and precompiled CUDA-wheel commit:
  `8498899ac1ddb5e1a2910d3e0fbf0c01d6006b13`.
- Python 3.14.8; PyTorch 2.14.0+cu132; H100 PCIe and H100 NVL sessions kept separate.
- Explicit FLASH_ATTN backend; seed 42; prefix caching disabled.
- `max_model_len=2304`, `max_num_seqs=16`, `max_num_batched_tokens=4096`,
  `gpu_memory_utilization=0.8`.
- Deterministic synthetic token sequences from repeated prose, exact input lengths,
  fixed output counts, greedy sampling, `ignore_eos=True`.

Model timing wraps blocking `LLM.generate`. It measures end-to-end offline batch
latency, including host overhead. The client does not create or synchronize a CUDA
context. One-token outputs are prefill-heavy probes, not isolated prefill time or
online TTFT measurements. The grid is batch 1/8/16 × input 128/2,048 × output 1/128.
Synthetic probes are not representative production traffic.

Each variant runs in a fresh interpreter. Initialization, model loading,
compilation, graph capture, and explicit warmup are excluded from timing. Caches
persist between sequential workers; these are not cold-start comparisons.

## Numerical contract

Each full worker checks three target lengths, each alone and among mixed-length
neighbors, at batch sizes 1/8/16 and two order seeds: 18 comparisons per worker.
Checks run outside timing with logprob collection enabled. The signatures compare
generated token IDs and exact hexadecimal representations of returned
top-5-plus-selected-token logprobs.

The independent repeat requires identical signatures within and across all four
workers. This does not prove equality of all logits, hidden states, inputs,
devices, versions, sampling methods, or scheduler states.

## Experiment stages

1. **PCIe overhead baseline:** invariant off/on/on/off; two exact-cell warmups and
   five timing repetitions per cell. Ordinary mode returned identical tokens in
   all 36 numerical comparisons, but logprobs differed in 24. Invariant mode passed
   all 36. Timing results are exploratory medians, without per-event JIT auditing.
2. **Profile and shape capture:** a separate three-generation profile of batch 16,
   input 2,048, output 128 identified persistent matmul as 52.1% of summed invariant
   GPU kernel duration. Shape capture recorded M=2,048/2,105/4,096 QKV calls and
   contiguous input/transposed-weight layouts. Python call counts omit CUDA graph
   replays. Profiling and instrumentation are not latency benchmarks.
3. **Kernel probe:** the current tuned path, fixed fallback, and a cuBLAS reference
   were compared on synthetic Gaussian BF16 matrices. The cuBLAS reference disables
   reduced-precision BF16 reduction; it is not the ordinary inference baseline.
   Seven CUDA-event samples each average 320 calls in replayed graphs with a fixed
   output buffer. Compilation, allocation, and host-wrapper overhead are excluded.
   Streaming probes rotate weight replicas through at least 128 MiB, beyond the
   H100's [50 MB L2 cache](https://docs.nvidia.com/cuda/archive/13.2.0/hopper-tuning-guide/index.html).
4. **PCIe candidate pilot:** invariant mode on in both variants, control/candidate/
   candidate/control, two warmups, ten trials, two selected cells. Median reductions
   were 5.4% for one output token and 2.4% for 128. A 2.065 s candidate trial remains
   in the raw data. Its cause cannot be established retroactively.
5. **NVL repeat:** same candidate, full grid, control/candidate/candidate/control,
   five request warmups, 30 trials per cell, and explicit prewarming after the first
   attempted repeat exposed measured JIT. Final accepted run: 1,440 timed batches.

## Compilation-spike diagnosis

The first NVL run recorded five matmul JIT events during measurement despite five
request warmups. Three overlapped a 1.595 s trial whose cell median was 0.463 s;
two overlapped a 2.041 s trial whose median was 1.082 s. GC overlap in those trials
was approximately 5.2 ms and 0.57 ms. These are temporal associations, not a
measurement of isolated compilation cost. The run was stopped and rejected.

The corrected worker prewarms 259 BF16 matmul calls using the model's five loaded
weight shapes, M-bucket boundaries, and specialization classes. Synchronization
occurs in the GPU worker outside measurement. A preliminary unused FP32-output
warmup hit a shared-memory limit and was removed before the accepted run.

The JIT monitor switches to error mode during measurement and records detailed
events. The accepted run had zero monitored timed JIT events. This is an
experimental warmup protocol, not a claim of optimized production startup cost.

## Statistics and regression screen

The headline statistic is the median of two process medians per variant.
Per-process medians/minima/maxima and pooled means, medians, p95, and maxima are
published without dropping samples. Each pooled distribution has 60 observations,
but only two independent workers per variant. No confidence intervals or
significance claims are made.

Before inspecting accepted results, the screen flagged median increases >3% and
large trials above `max(1.25 × process-cell median, median + 50 ms)`. Neither flag
triggered in the accepted run; the largest median increase was 1.3%. The threshold
does not establish zero regressions or a tail-latency guarantee.

GPU clocks varied, and an untargeted cell varied by 2.2%. Consequently the roughly
1.1% long-generation difference remains inconclusive. The one-token long-prompt
direction replicated across batch sizes and the earlier PCIe pilot. Absolute NVL
and PCIe timings are not pooled.

## Prior work and contribution scope

The inspected vLLM checkout already includes batch-invariance benchmarks and
architecture-specific tuned matmul tables. Relevant prior work includes:

- [Batch-invariance tracking issue #27433](https://github.com/vllm-project/vllm/issues/27433).
- [Architecture-specific tuning PR #53247](https://github.com/vllm-project/vllm/pull/53247).
- [Runtime-M selection PR #54503](https://github.com/vllm-project/vllm/pull/54503).
- [vLLM batch-invariance documentation](https://docs.vllm.ai/en/latest/features/batch_invariance/).
- [Thinking Machines' reproducible-inference discussion](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).

This project does not claim table tuning, batch invariance, or runtime-M selection
as novel. It contributes an experimental record and a candidate requiring further
validation. Any future upstream proposal requires a fresh duplicate-work check,
broader tests, and human understanding and review of every submitted change.
