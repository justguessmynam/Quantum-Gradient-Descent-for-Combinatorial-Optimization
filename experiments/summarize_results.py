from pathlib import Path
import json, csv
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
base = json.loads((ROOT / 'results/raw/baselines/baseline_statistics_n6_n10.json').read_text())
noise = json.loads((ROOT / 'results/raw/noise/noise_experiments.json').read_text())
out = ROOT / 'results' / 'summaries'
out.mkdir(parents=True, exist_ok=True)

groups = {}
for r in base:
    groups.setdefault((r['n'], r['graph_p'], r['method']), []).append(r['energy'])
rows = []
for (n, p, method), vals in sorted(groups.items()):
    rows.append({'n': n, 'graph_p': p, 'method': method,
                 'energy_mean': float(np.mean(vals)), 'energy_std': float(np.std(vals)), 'runs': len(vals)})
with (out / 'baseline_summary.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader(); writer.writerows(rows)

noise_groups = {}
for r in noise:
    noise_groups.setdefault((r['noise'], r['level']), []).append(r['optimal_probability'])
nrows = [{'noise': key[0], 'level': key[1], 'optimal_probability_mean': float(np.mean(vals)),
          'optimal_probability_std': float(np.std(vals)), 'runs': len(vals)}
         for key, vals in sorted(noise_groups.items())]
with (out / 'noise_summary.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=nrows[0].keys())
    writer.writeheader(); writer.writerows(nrows)

plt.figure(figsize=(8, 5))
for method in sorted(set(r['method'] for r in rows)):
    selected = [r for r in rows if r['method'] == method and r['graph_p'] == 0.5]
    plt.plot([r['n'] for r in selected], [r['energy_mean'] for r in selected], marker='o', label=method)
plt.xlabel('number of vertices n'); plt.ylabel('mean energy')
plt.title('Baseline energy at edge probability p=0.5'); plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig(out / 'baseline_energy_p05.png', dpi=180); plt.close()

plt.figure(figsize=(8, 5))
for name in ('gaussian', 'uniform', 'operator'):
    selected = [r for r in nrows if r['noise'] == name]
    plt.plot([r['level'] for r in selected], [r['optimal_probability_mean'] for r in selected], marker='o', label=name)
plt.xlabel('noise level'); plt.ylabel('mean optimal probability')
plt.title('Noise and operator perturbation'); plt.grid(True); plt.legend(); plt.tight_layout()
plt.savefig(out / 'noise_degradation.png', dpi=180); plt.close()
print('wrote', out)
