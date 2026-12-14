# Hopper table candidate validation

Both experimental table patches have a blocker on H100 SXM. The three-stage tile
failed to launch for FP32 output. The two-stage tile launched for both output
types and preserved the tested bits, but it slowed an observed model shape.

The patch is based on vLLM commit
[349acd6](https://github.com/vllm-project/vllm/tree/349acd674cd14ca3e41774ebf9e6b134bb35bd07).
It replaces the Hopper BF16-input QKV tile for `N=4096, K=2048` and
`2048 <= M <= 4096`, keeping `BLOCK_SIZE_K=128`. The CPU check verified the
tile selection for BF16 and FP32 inputs at every row count from 1 through
16,384 plus 32,768 and 65,536. It also compared table entries for every other
shape and architecture. The FP32 **output** path can still reach the BF16-input
table when both operands are BF16.

| Variant | BF16 output on SXM | FP32 output on SXM |
| --- | --- | --- |
| 128×128, eight warps, three stages | 23.7–39.0% lower median kernel time at seven tested row counts inside the range | Seven candidate launch failures. Each requested 262,144 bytes of shared memory against a limit of 232,448 bytes. |
| 128×128, eight warps, two stages | Six tested row counts improved. M=2,105 regressed 13.0%, from 102.4 to 115.8 µs. | All 39 comparisons completed with bitwise equality against the control. |

The M=2,105 regression occurred in **all 15 paired timing trials**. This shape
appeared in the original Qwen3-1.7B generation trace. The two-stage kernel
matched 645,586,944 output elements for each output type across the 13 row
counts and three input distributions. That includes row counts up to 16,384,
plus independent reference-row comparisons. The three-stage variant matched
all BF16 results and the FP32 cases that launched.

Timing used warmed CUDA graphs, randomized control/candidate order within
15 pairs, and repeatedly reused input and weight tensors. The SXM run measures
kernel performance on the newer source revision. Earlier model-level results
use separate hardware and runs. The current data does not establish how the
two-stage tile affects full-model latency.

A shape bucket based only on input dtype would expose the three-stage tile to
the failing FP32-output configuration. The follow-up retains the current tile
for FP32 output and uses the three-stage tile for BF16 output.
[Guarded patch validation](HOPPER-OUTPUT-DTYPE.md)

Upstream specialization warmup also affects which configurations are compiled
before inference.
[Upstream warmup PR #74063](https://github.com/vllm-project/vllm/pull/74063)

- [Timing summary](../results/hopper-patch-stage4/summary.csv)
- [Three-stage raw records](../results/hopper-patch-stage4/hopper-validation-sweep.jsonl)
- [Two-stage raw records](../results/hopper-patch-stage4/hopper-two-stage.jsonl)
- [Three-stage experimental patch](../patches/hopper-qkv.patch)
- [Two-stage experimental patch](../patches/hopper-qkv-two-stages.patch)
- [Validator](../validate_hopper_patch.py)

From the lab checkout, after applying one of the patches to a vLLM checkout at
the commit above:

```sh
python validate_hopper_patch.py --source /path/to/vllm --stages 2
# With that patched checkout installed on Hopper, add GPU execution and JSONL output.
python validate_hopper_patch.py --source /path/to/vllm --stages 2 --output runs/hopper.jsonl
```

Use `--stages 3` for the three-stage patch. A resource or numerical failure yields
a nonzero exit after the sweep and keeps the per-case records.
