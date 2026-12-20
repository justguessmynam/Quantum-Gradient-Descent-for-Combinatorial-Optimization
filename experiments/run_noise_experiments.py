from pathlib import Path
import json, sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qgd_mis.mis import objective_C, is_independent_set, bitstring_to_vertices
from run_mis_statistics import random_graph


def run(a, noise, level, seed, iterations=200):
    rng = np.random.default_rng(seed); n = len(a)
    states = [format(i, f'0{n}b') for i in range(1 << n)]
    base = np.array([objective_C(a, s) for s in states], float)
    target = base.min(); ground = np.isclose(base, target)
    feasible = np.array([is_independent_set(a, bitstring_to_vertices(s)) for s in states])
    amp = np.ones(len(states)) / np.sqrt(len(states))
    for _ in range(iterations):
        if noise == 'gaussian': perturbed = base + rng.normal(0, level, len(base))
        elif noise == 'uniform': perturbed = base + rng.uniform(-level, level, len(base))
        elif noise == 'operator': perturbed = base * (1 + rng.normal(0, level, len(base)))
        else: perturbed = base
        amp *= 1 - 0.02 * perturbed * 2
        amp /= np.linalg.norm(amp)
    probs = amp * amp
    return {'noise': noise, 'level': level, 'seed': seed, 'optimal_probability': float(probs[ground].sum()), 'feasible_probability': float(probs[feasible].sum()), 'energy_error': float(abs(np.dot(probs, base)-target))}


def main():
    rows=[]
    for n,p in ((6,0.2),(8,0.5),(10,0.1)):
        a=random_graph(n,p,0)
        for noise in ('none','gaussian','uniform','operator'):
            for level in ((0.0,) if noise=='none' else (0.01,0.05,0.1)):
                for seed in range(3): rows.append(run(a,noise,level,seed))
    out=Path(__file__).resolve().parents[1]/'results'/'raw'/'noise';out.mkdir(parents=True,exist_ok=True)
    (out/'noise_experiments.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('runs=',len(rows))
    for noise in ('none','gaussian','uniform','operator'):
        x=[r['optimal_probability'] for r in rows if r['noise']==noise]
        print(noise,'mean_optimal_probability=',float(np.mean(x)))

if __name__=='__main__': main()
