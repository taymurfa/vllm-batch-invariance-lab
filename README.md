# vLLM Batch-Invariance Lab

Reproducible experiments on the cost of batch-invariant inference: an overhead
map, kernel profiles, JIT-spike diagnosis, and an experimental QKV tile change.

**Status: research prototype.** No upstream patch or PR has been submitted.
Experiments and code were developed with AI assistance. The results below are
measured pilot findings, with limitations retained alongside the data.

## Guarded source patch on H100 SXM

The patch keeps the original tile for FP32 output and chooses the faster tile
for BF16 output at the targeted QKV shape. It passed 78 bitwise kernel checks
with zero launch failures. On Qwen3-1.7B, median batch latency for 2,048 input
tokens and one output token fell **4.7–5.8%** across batch sizes 1, 8, and 16.
The four model processes completed **1,440 timed batches** and **72 exact
checks**, with zero monitored JIT events during timing. The largest median
increase across all 12 workloads was 2.4%. [Patch and measurements](docs/HOPPER-OUTPUT-DTYPE.md)

## Findings

- On H100 PCIe, the initial invariant-on/off grid showed **13.5–89.4% higher
  median offline batch latency**, depending on workload.
- A profile of the long-prompt workload attributed **52.1% of summed GPU kernel
  duration** to the invariant persistent matmul. This is diagnostic kernel work,
  not wall-clock attribution.
- A QKV tile candidate reduced isolated kernel time by about **30%** in the
  selected PCIe microbenchmark, while preserving tested BF16 output bits.
- An independent H100 NVL repeat found **4.1–4.6% lower median latency** for
  long prompts generating one token, across batch sizes 1/8/16.
- The repeat completed **1,440 timed batches**, **72 exact numerical
  comparisons**, and **zero monitored JIT events during measurement**. No cell
  exceeded the predefined >3% median-regression flag; the largest increase was 1.3%.

For batch 16 and 2,048 input tokens on H100 NVL:

| Output tokens | Current invariant kernel | Candidate | Median change |
|---|---:|---:|---:|
| 1 | 477.4 ms | 455.9 ms | −4.5% |
| 128 | 1,092.1 ms | 1,079.6 ms | −1.1% |

The long-generation result remains inconclusive: an untargeted cell varied by
2.2%, GPU clocks varied, and there were only two independent workers per variant.
No significance or tail-latency guarantee is claimed. PCIe and NVL timings are
analyzed separately.

![Independent H100 NVL regression grid](results/qkv-repeat-stage3-v3/regression-map.png)

## The candidate

For BF16 QKV multiplication with `(N, K) = (4096, 2048)` and
`2048 <= M <= 4096`, the experimental worker hook changes the tile from
64×64×128, four warps/four stages, to **128×128×128, eight warps/three stages**.
The reduction block stays at 128. M counts token rows, not requests.

Boundary checks at M=2,047/2,048/2,049/4,095/4,096/4,097 passed 134 row-invariance
comparisons for the chosen candidate and matched **75,497,472 BF16 output bit
patterns** against the current kernel. These are sampled tests, not an all-input proof.

## A useful failure: warmup missed JIT specializations

Five request warmups did not prevent later matmul specialization. The rejected
NVL run contained 1.595 s and 2.041 s trials coinciding with JIT events. Its raw
records are preserved and excluded from accepted performance results.

The corrected protocol explicitly prewarms the model's five BF16 matrix shapes
across bucket boundaries and specialization classes, then fails immediately on
monitored JIT during measurement. Compilation, GC, CPU, and GPU telemetry records
are published with the accepted repeat.

## Run locally without a GPU

Python 3.14.4+ is used for performance work. Analysis tests use the standard library.

```bash
uv venv --python 3.14 .venv
.venv/bin/python -m unittest discover -p 'test*.py'
.venv/bin/python experiment.py --dry-run --smoke
.venv/bin/python analyze_repeat.py results/qkv-repeat-stage3-v3
.venv/bin/python analyze_matmul.py results/qkv-boundaries-stage3
```

Optional plotting:

```bash
uv pip install --python .venv/bin/python -r requirements-plot.txt
.venv/bin/python render_repeat.py results/qkv-repeat-stage3-v3
```

## Reproduce on a GPU

The measured baseline uses vLLM source and precompiled-wheel commit
[`8498899ac1ddb5e1a2910d3e0fbf0c01d6006b13`](https://github.com/vllm-project/vllm/tree/8498899ac1ddb5e1a2910d3e0fbf0c01d6006b13),
Qwen/Qwen3-1.7B revision
[`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e),
BF16, Python 3.14.8, and PyTorch 2.14.0+cu132.

Copy the checkout to `/workspace/batch-invariant-lab` on a compatible Linux NVIDIA
GPU machine. The setup script installs dependencies; it does not provision compute.
It uses local disk for the environment and source checkout.

```bash
cd /workspace/batch-invariant-lab
bash setup_gpu.sh
export HF_HOME=/workspace/huggingface
export PYTHONPATH=/workspace/batch-invariant-lab
/opt/batch-lab-venv/bin/python experiment_repeat.py --output runs/repeat-new
/opt/batch-lab-venv/bin/python analyze_repeat.py runs/repeat-new
```

Read [methods and limitations](docs/METHODS.md) before interpreting the results.
The [dataset index](results/README.md) identifies accepted, exploratory, and rejected
runs, source snapshots, and reproduction commands.

## Next work

The H100 SXM table-only experiments found an FP32 shared-memory failure in the
three-stage candidate and a latency regression in the two-stage candidate.
[Hopper table-only results](docs/HOPPER-PATCH.md)

Further validation includes more independent processes, additional Hopper
devices and model shapes, and compatibility with upstream specialization
warmup. Existing architecture tuning and runtime-M
work are acknowledged in [the methods](docs/METHODS.md); this project does not
claim those mechanisms as new inventions.
