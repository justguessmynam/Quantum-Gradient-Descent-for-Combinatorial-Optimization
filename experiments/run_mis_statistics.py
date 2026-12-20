"""Small multi-size MIS statistics using the validated NumPy QGD update."""
from pathlib import Path
import json, sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from qgd_mis.mis import objective_C, is_independent_set, bitstring_to_vertices, ground_states


def h0_energies(adjacency, states):
    """Diagonal of the historical QGD Hamiltonian H0.

    H0 = C(x) + (n-|E|)/2.  The offset is retained consistently in every
    dynamical QGD run; C(x) remains the exact combinatorial oracle.
    """
    n = len(adjacency)
    offset = (n - int(np.asarray(adjacency).sum() // 2)) / 2.0
    return np.array([objective_C(adjacency, s) + offset for s in states], dtype=float)


def random_graph(n, p, seed):
    rng = np.random.default_rng(seed)
    a = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            a[i, j] = a[j, i] = int(rng.random() < p)
    return a


def qgd_clean(a, gamma=0.02, iterations=200):
    n = len(a)
    states = [format(i, f'0{n}b') for i in range(1 << n)]
    energies = h0_energies(a, states)
    amp = np.ones(1 << n, dtype=float) / np.sqrt(1 << n)
    for _ in range(iterations):
        amp *= 1 - 2 * gamma * energies
        amp /= np.linalg.norm(amp)
    return states, energies, amp * amp


def main():
    rows = []
    for n in (6, 8, 10, 12):
        for p in (0.2, 0.5, 0.8):
            for seed in range(3):
                a = random_graph(n, p, seed)
                states, energies, probs = qgd_clean(a)
                minimum = float(energies.min())
                ground = np.isclose(energies, minimum)
                feasible = np.array([is_independent_set(a, bitstring_to_vertices(s)) for s in states])
                alpha = -minimum
                rows.append({'n': n, 'p': p, 'seed': seed, 'edges': int(a.sum()//2),
                             'alpha': alpha, 'ground_state_count': int(ground.sum()),
                             'optimal_probability': float(probs[ground].sum()),
                             'feasible_probability': float(probs[feasible].sum()),
                             'approximation_ratio': float(np.dot(probs[feasible], [-objective_C(a,s) for s,f in zip(states,feasible) if f]) / alpha) if alpha else 1.0})
    out = Path(__file__).resolve().parents[1] / 'results' / 'raw' / 'statistics'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'mis_statistics.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(f'runs={len(rows)}')
    for n in (6, 8, 10, 12):
        sub = [r for r in rows if r['n'] == n]
        print(n, 'optimal_probability_mean=', np.mean([r['optimal_probability'] for r in sub]),
              'feasible_probability_mean=', np.mean([r['feasible_probability'] for r in sub]))


if __name__ == '__main__':
    main()
