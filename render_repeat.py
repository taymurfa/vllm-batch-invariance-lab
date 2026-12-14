"""Plot one model comparison using the device recorded in its metadata."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path)
parser.add_argument('--gpu-label', help='Display name for the measured GPU variant')
args = parser.parse_args()
report = json.loads((args.directory / 'validation.json').read_text())
rows = report['rows']
limit = max(5, np.ceil(max(abs(row[5]) for row in rows) / 2) * 2)
fig, axes = plt.subplots(1, 2, figsize=(9, 5))
for ax, outputs in zip(axes, [1, 128]):
    matrix = np.array([[next(row[5] for row in rows if row[:3] == [batch, inputs, outputs])
                        for inputs in [128, 2048]] for batch in [1, 8, 16]])
    plot = ax.imshow(matrix, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
    ax.set_xticks([0, 1], ['128', '2,048'])
    ax.set_yticks([0, 1, 2], ['1', '8', '16'])
    ax.set_xlabel('Input tokens per request')
    ax.set_ylabel('Requests in batch')
    ax.set_title(f'{outputs} output token' + ('s' if outputs != 1 else ''))
    for (i, j), value in np.ndenumerate(matrix):
        label = '0.0%' if abs(value) < .05 else f'{value:+.1f}%'
        ax.text(j, i, label, ha='center', va='center', fontsize=13,
                color='white' if abs(value) > limit * .6 else '#17202a')
fig.suptitle('QKV candidate: independent workload regression check', fontsize=15, fontweight='bold', y=.98)
gpu = args.gpu_label or report['environment']['gpu']
fig.text(.5, .885, f'{gpu} · Qwen3-1.7B BF16 · invariant mode enabled in both variants', ha='center', fontsize=10)
fig.subplots_adjust(top=.79, bottom=.25, left=.09, right=.83, wspace=.47)
color_axis = fig.add_axes([.87, .28, .025, .48])
fig.colorbar(plot, cax=color_axis, label='Median latency change (%)')
fig.text(.5, .075, 'Negative values indicate lower latency. Medians of two process medians per variant.\n30 batches per workload per process. See the data for means, p95, maxima, and diagnostics.',
         ha='center', fontsize=8.5, color='#475569')
fig.savefig(args.directory / 'regression-map.png', dpi=180, facecolor='white')
