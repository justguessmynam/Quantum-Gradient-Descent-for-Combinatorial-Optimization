from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qgd_mis.legacy import historical_hamiltonian, initial_plus_state
from reproduce_tex_experiments import DENSE_TEX

h = historical_hamiltonian(DENSE_TEX)
state = initial_plus_state(10)
gamma = 0.02
iterations = 500
d = np.eye(2**10) - 2.0 * gamma * h
probabilities = []
energies = []
for _ in range(iterations):
    state = d @ state
    state /= np.linalg.norm(state)
    probabilities.append(np.abs(state[:, 0]) ** 2)
    energies.append(float(np.real((state.T @ h @ state)[0, 0])))
out = Path(__file__).resolve().parents[1] / 'results' / 'raw' / 'tex_rerun'
out.mkdir(parents=True, exist_ok=True)
diag = np.diag(h)
ground = np.isclose(diag, diag.min())
ar = np.asarray(energies) / float(diag.min())
first = int(np.flatnonzero(ar >= 0.99)[0] + 1)
state_at_first = probabilities[first - 1]
ground_bits = [format(i, '010b') for i, value in enumerate(ground) if value]
record = {
    'gamma': gamma, 'shifted_hamiltonian': False, 'iterations': iterations,
    'ground_energy': float(diag.min()), 'energy_at_50': energies[49],
    'energy_at_95': energies[94], 'energy_at_500': energies[-1],
    'AR_at_50': float(ar[49]), 'AR_at_95': float(ar[94]),
    'AR_at_500': float(ar[-1]), 'first_AR_ge_0.99_iteration': first,
    'ground_state_bitstrings': ground_bits,
    'ground_state_probabilities': [float(state_at_first[i]) for i, value in enumerate(ground) if value],
    'energy_trace': energies,
}
(out / 'G10_06_qgd_run_500.json').write_text(__import__('json').dumps(record, indent=2), encoding='utf-8')
(out / 'G10_06_AR099_comparison.json').write_text(__import__('json').dumps({
    'graph': 'G(10,0.6)', 'gamma': gamma, 'shifted_hamiltonian': False,
    'enumeration_states': 1024, 'qgd_iterations_to_threshold': first,
    'ground_energy': float(diag.min()), 'energy_at_threshold': energies[first - 1],
    'AR_at_threshold': float(ar[first - 1]),
    'ground_state_bitstrings': ground_bits,
    'ground_state_probabilities': [float(state_at_first[i]) for i, value in enumerate(ground) if value],
}, indent=2), encoding='utf-8')
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(np.arange(1024), state_at_first); ax[0].set_title('Dense G(10,0.6) probabilities at AR>=0.99')
ax[0].set_xlabel('basis index'); ax[0].set_ylabel('probability')
ax[1].plot(np.arange(1, iterations + 1), energies); ax[1].axvline(first, color='red', linestyle='--')
ax[1].set_title('Dense G(10,0.6) convergence, gamma=0.02')
ax[1].set_xlabel('iteration'); ax[1].set_ylabel('energy')
fig.tight_layout(); fig.savefig(out / 'dense_validation_rerun.png', dpi=180)
fig.savefig(Path(__file__).resolve().parents[1] / 'paper' / 'figures' / 'dense_validation_AR099.png', dpi=180)
print(out / 'dense_validation_rerun.png')
