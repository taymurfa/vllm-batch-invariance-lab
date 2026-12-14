# Hopper QKV output-dtype guard

The [table-only experiment](HOPPER-PATCH.md) exposed an FP32-output launch
failure in the faster three-stage tile. The guarded patch passes the allocated
output tensor's dtype into the existing tile selector. For Hopper, BF16 inputs,
N=4,096, K=2,048, and M=2,048–4,096, FP32 output selects the original
64×64×128 tile. BF16 output selects 128×128×128 with eight warps and three
stages. The reduction tile remains 128. The selector check covered 16,386 row
counts, including the supported BF16-input output types.

On H100 SXM, the guarded kernel completed all 78 bitwise comparisons across
13 row counts, three input distributions, and two output dtypes. The 39
comparisons for each output dtype covered 645,586,944 output elements. Each
comparison also checked a reference row from a one-row matmul. There were
zero launch failures.

For BF16 output, the median kernel time dropped 23.7–39.0% across the seven
tested row counts inside the candidate range. At M=2,105 the median fell from
103.4 to 78.9 µs. These are warmed CUDA graph measurements of 15 randomized
control/candidate pairs with reused tensors.

- [Patch](../patches/hopper-qkv-output-dtype.patch)
- [Kernel measurements](../results/hopper-guarded-stage5/kernel.jsonl)
- [Kernel timing summary](../results/hopper-guarded-stage5/kernel-summary.csv)

## Full-model results

For 2,048-token prompts and one generated token, the patched vLLM source
reduced median batch latency at all three batch sizes on H100 SXM.

| Requests per batch | Control | Patched | Median change |
| ---: | ---: | ---: | ---: |
| 1 | 24.01 ms | 22.88 ms | −4.71% |
| 8 | 154.35 ms | 145.41 ms | −5.79% |
| 16 | 302.01 ms | 287.20 ms | −4.90% |

Both patched process medians were lower than both control process medians in
each of these three cells. With 128 generated tokens and the same input
length, the median improvement ranged from 0.17% to 1.94%. Across the 12
workloads, the largest median increase was 2.44%, for one request with 128
input and 128 output tokens. No cell crossed the 3% regression screen.

All 72 sampled model checks matched exactly, including token IDs and recorded
top log probabilities. The four processes returned identical check results.
The 1,440 timed batches contained zero monitored JIT events. The reported
BF16 tile configurations agreed with the expected selections at the four
boundary row counts.

This is one model on one H100 SXM with two processes per variant. The two
control medians in the cell with the 2.44% increase differed by 4.5% relative
to the faster control. The measurements support the long-prompt, one-token
finding on this device. The 128-token changes and pooled p95s are descriptive.
The model results measure offline batch completion time.

- [Latency grid](../results/hopper-guarded-stage5/model/regression-map.png)
- [Model timing summary](../results/hopper-guarded-stage5/model/summary.csv)
- [Per-process results](../results/hopper-guarded-stage5/model/variability.csv)
- [Model checks and timing diagnostics](../results/hopper-guarded-stage5/model/validation.json)

## Reproduce the experiment

The pinned vLLM source and wheel commit is
[349acd674cd14ca3e41774ebf9e6b134bb35bd07](https://github.com/vllm-project/vllm/tree/349acd674cd14ca3e41774ebf9e6b134bb35bd07).
The kernel run uses PyTorch 2.14.0+cu132. With the editable vLLM installation at
`/opt/vllm` at that commit, run the following from the lab checkout. The
default setup in the README pins the earlier NVL experiment.

```sh
export PYTHONPATH="$PWD"
patch_file="$PWD/patches/hopper-qkv-output-dtype.patch"
git -C /opt/vllm apply "$patch_file"
python validate_hopper_patch.py --source /opt/vllm --guarded --output runs/guarded-kernel.jsonl
git -C /opt/vllm apply -R "$patch_file"
python experiment_patched.py --patch "$patch_file" --output runs/guarded-model
python analyze_repeat.py runs/guarded-model
```

The model runner uses four fresh processes in control, candidate, candidate,
control order with batch invariance enabled. It applies and reverses the source
patch between workers. The experimental worker hook is disabled for both
variants. Each worker explicitly prewarms 259 matmuls, then warms each workload
five times before collecting 30 samples. Monitored compilation during timing
causes the run to fail. The model is Qwen3-1.7B in BF16 with FlashAttention.
The grid crosses batch sizes 1, 8, and 16 with input lengths 128 and 2,048 and
output lengths 1 and 128. Reported medians aggregate the two process medians
for each variant.
