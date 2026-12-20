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
d = np.eye(2**10) - 0.2 * h
probs = []
energies = []
for _ in range(50):
    state = d @ state
    state /= np.linalg.norm(state)
    probs.append(np.abs(state[:, 0]) ** 2)
    energies.append(float(np.real((state.T @ h @ state)[0, 0])))
out = Path(__file__).resolve().parents[1] / 'results' / 'raw' / 'tex_rerun'
out.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(np.arange(1024), probs[-1]); ax[0].set_title('Dense G(10,0.6) rerun probabilities')
ax[0].set_xlabel('basis index'); ax[0].set_ylabel('probability')
ax[1].plot(energies); ax[1].set_title('Dense G(10,0.6) rerun convergence')
ax[1].set_xlabel('iteration'); ax[1].set_ylabel('energy')
fig.tight_layout(); fig.savefig(out / 'dense_validation_rerun.png', dpi=180)
print(out / 'dense_validation_rerun.png')
