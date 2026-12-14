from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent / 'results/matmul-stage2'
rows=list(csv.DictReader((root/'candidates/summary.csv').open()))
methods=['torch_strict','persistent_tuned','candidate_128x128']
labels=['cuBLAS reference','Current invariant tile','Candidate invariant tile']
colors=['#94a3b8','#dc6b3e','#168b88']
fig, ax=plt.subplots(figsize=(8.2,4.9))
x=np.arange(2); width=.23
for j,(method,label,color) in enumerate(zip(methods,labels,colors)):
 selected=[next(r for r in rows if int(r['m'])==m and r['method']==method) for m in [2048,4096]]
 values=np.array([float(r['median_us']) for r in selected])
 lower=values-np.array([float(r['min_us']) for r in selected]); upper=np.array([float(r['max_us']) for r in selected])-values
 bars=ax.bar(x+(j-1)*width, values, width, label=label, color=color, yerr=[lower,upper], capsize=3)
 ax.bar_label(bars,labels=[f'{v:.1f}' for v in values],padding=5,fontsize=10)
ax.set_xticks(x,['2,048 token rows','4,096 token rows'])
ax.set_ylabel('Matmul time (µs, lower is better)')
ax.set_ylim(0,385)
ax.spines[['top','right']].set_visible(False)
ax.set_axisbelow(True);ax.grid(axis='y',alpha=.15)
ax.legend(frameon=False,loc='upper left',fontsize=9)
fig.suptitle('A targeted QKV tile change cuts kernel time by ~30%',fontsize=15,fontweight='bold',y=.98)
fig.text(.5,.905,'Qwen3-1.7B shape · N=4,096 / K=2,048 · H100 PCIe · BF16',ha='center',fontsize=10)
fig.subplots_adjust(top=.82,bottom=.23,left=.11,right=.96)
fig.text(.5,.095,'Weight replicas rotate through 128 MiB; seven CUDA-event samples per method.\nBars: medians; whiskers: min/max. Kernel result, not a full-model speedup.',ha='center',fontsize=9,color='#475569')
fig.savefig(root/'qkv-candidate.png',dpi=180,facecolor='white')
