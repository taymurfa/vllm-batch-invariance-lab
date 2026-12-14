# Published experiment data

The repository includes structured raw measurements, summaries, figures, and
source snapshots. Provider setup logs, account screenshots, model weights,
compiled environments, and compressed profiler traces are not published here.
The original local artifacts are retained separately.

| Path | Status | Contents |
|---|---|---|
| `hopper-guarded-stage5/` | H100 SXM guarded source patch | BF16 and FP32 kernel checks, paired kernel timings, four model workers, timing summaries, and exact benchmark sources |
| `hopper-patch-stage4/` | Rejected table-only variants | Three-stage FP32 launch failures and the two-stage latency regression |
| `qkv-repeat-stage3-v3/` | Accepted independent NVL repeat | Four workers, 1,440 timed batches, numerical/JIT/configuration validation, telemetry, source snapshots |
| `qkv-boundaries-stage3/` | Accepted sampled kernel checks | Six boundary sizes, 134 row checks per method, full-array comparisons, exact probe source |
| `qkv-model-stage2/` | Exploratory PCIe candidate pilot | Two selected workloads, four workers, 80 timed batches; retains the latency outlier |
| `matmul-stage2/` | Exploratory kernel investigation | Captured shapes, reused-weight and streaming probes, tile candidates, source versions |
| `full-v2-2026-12-13/` | Exploratory PCIe invariant-on/off baseline | Four raw workers; summaries and overhead figure are at this directory's root |
| `rejected-jit-run/` | Rejected, incomplete NVL attempt | Complete control and partial candidate records; measured compilation events invalidate acceptance |
| `qkv-stage3-invalid-diagnosis.json` | Diagnostic only | JIT events overlapping two rejected-run spikes and GC overlap |
| `profile-summary.json`, `kernel-summary.csv` | Diagnostic only | Aggregated GPU kernel durations from separately collected PCIe traces |

`SHA256SUMS.json` inventories the published files. Raw measurement source hashes
refer to the exact scripts in each dataset's `sources/` directory. The source at
the repository root is the current harness; older snapshots intentionally differ.
The baseline used the version in `qkv-model-stage2/sources/experiment.py`, whose
hash matches its raw metadata.

## Recompute summaries

```bash
.venv/bin/python analyze_repeat.py results/qkv-repeat-stage3-v3
.venv/bin/python analyze_repeat.py results/hopper-guarded-stage5/model
.venv/bin/python analyze_matmul.py results/qkv-boundaries-stage3
.venv/bin/python analyze_qkv.py results/qkv-model-stage2
.venv/bin/python analyze.py results/full-v2-2026-12-13
```

Rendering requires the optional plotting dependencies:

```bash
.venv/bin/python render_repeat.py results/qkv-repeat-stage3-v3
.venv/bin/python render_repeat.py results/hopper-guarded-stage5/model --gpu-label 'H100 SXM'
.venv/bin/python render_results.py results/full-v2-2026-12-13
.venv/bin/python render_matmul.py
```

The GPU setup script uses `dependencies.txt` to restore the recorded package
versions. That file includes the editable `/opt/vllm` install, created first by
`setup_gpu.sh`. Do not install it as an ordinary CPU-only environment.
