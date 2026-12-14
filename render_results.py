import csv
import json
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

lab = Path(__file__).resolve().parent
sys.path.insert(0, str(lab))
from analyze import summarize

raw = Path(sys.argv[1])
rows = list(summarize(raw))
if len(rows) != 12:
    raise ValueError('Expected all twelve full-run workloads')
out = lab / 'results'
out.mkdir(exist_ok=True)
with (out / 'summary.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['batch', 'input_tokens', 'output_tokens', 'off_seconds', 'on_seconds', 'latency_overhead_pct'])
    writer.writerows(rows)

validation = []
variability = []
for file in sorted(raw.glob('round*.jsonl')):
    records = [json.loads(line) for line in file.read_text().splitlines()]
    metadata = records[0]
    checks = [r for r in records if r['type'] == 'correctness']
    validation.append({
        'round': metadata['round'], 'mode': metadata['mode'], 'checks': len(checks),
        'token_mismatches': sum(r['reference']['tokens'] != r['observed']['tokens'] for r in checks),
        'logprob_mismatches': sum(r['reference']['returned_logprobs'] != r['observed']['returned_logprobs'] for r in checks),
        'vllm_commit': metadata['vllm_commit'], 'experiment_sha256': metadata['experiment_sha256'],
    })
    cells = {}
    for record in records:
        if record['type'] == 'timing':
            key = (record['batch'], record['input_tokens'], record['output_tokens'])
            cells.setdefault(key, []).append(record['seconds'])
    for (batch, inputs, outputs), values in sorted(cells.items()):
        variability.append([metadata['round'], metadata['mode'], batch, inputs, outputs,
                            statistics.median(values), min(values), max(values)])
(out / 'validation.json').write_text(json.dumps(validation, indent=2))
with (out / 'variability.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['round', 'mode', 'batch', 'input_tokens', 'output_tokens', 'median_seconds', 'min_seconds', 'max_seconds'])
    writer.writerows(variability)

limit = max(10, np.ceil(max(abs(r[5]) for r in rows) / 10) * 10)
fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.7))
for ax, outputs in zip(axes, [1, 128]):
    matrix = np.array([[next(r[5] for r in rows if r[:3] == (batch, inputs, outputs))
                        for inputs in [128, 2048]] for batch in [1, 8, 16]])
    plot = ax.imshow(matrix, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
    ax.set_xticks([0, 1], ['128', '2,048'])
    ax.set_yticks([0, 1, 2], ['1', '8', '16'])
    ax.set_xlabel('Input tokens per request')
    ax.set_ylabel('Requests in batch')
    ax.set_title(f'{outputs} output token' + ('s' if outputs != 1 else ''), fontsize=12, pad=10)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f'{value:+.1f}%', ha='center', va='center', fontsize=13,
                color='white' if abs(value) > limit * .6 else '#17202a')
fig.suptitle('Cost of batch-invariant inference', fontsize=17, fontweight='bold', y=.98)
fig.text(.5, .885, 'Qwen3-1.7B BF16 · H100 PCIe · FLASH_ATTN · offline batch latency', ha='center', fontsize=10)
fig.subplots_adjust(top=.79, bottom=.24, left=.09, right=.83, wspace=.47)
color_axis = fig.add_axes([.87, .27, .025, .49])
fig.colorbar(plot, cax=color_axis, label='Latency change (%)')
fig.text(.5, .075, 'Pilot: two processes per mode, five trials per workload. Positive = slower.\nMedians of process medians; no confidence intervals.', ha='center', fontsize=9, color='#475569')
fig.savefig(out / 'overhead-map.png', dpi=180, facecolor='white')
print(json.dumps({'rows': rows, 'validation': validation}, indent=2))
