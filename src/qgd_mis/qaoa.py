"""Small MindQuantum QAOA baselines compatible with the course notebook."""
from __future__ import annotations
import numpy as np
import torch
from scipy.optimize import minimize
from mindquantum.core.circuit import Circuit, UN
from mindquantum.core.gates import H, RX, RZ, CNOT
from mindquantum.core.operators import QubitOperator, Hamiltonian
from mindquantum.simulator import Simulator


def notebook_cost_operator(adjacency: np.ndarray) -> QubitOperator:
    a = np.asarray(adjacency, dtype=int)
    n = a.shape[0]
    h = QubitOperator()
    for i in range(n):
        h += 0.5 * QubitOperator(f"Z{i}")
        for j in range(i + 1, n):
            if a[i, j]:
                h += 0.5 * QubitOperator(f"Z{i} Z{j}")
                h -= 0.5 * QubitOperator(f"Z{i}")
                h -= 0.5 * QubitOperator(f"Z{j}")
    return h


def ansatz(n: int, adjacency: np.ndarray, p: int) -> Circuit:
    circ = UN(H, n)
    for layer in range(p):
        g, b = f"Gamma{layer}", f"Beta{layer}"
        for i in range(n):
            for j in range(i + 1, n):
                if adjacency[i, j]:
                    circ += CNOT(j, i)
                    circ += RZ({g: 1.0}).on(j)
                    circ += CNOT(j, i)
                    circ += RZ({g: -1.0}).on(i)
                    circ += RZ({g: -1.0}).on(j)
            circ += RZ({g: 1.0}).on(i)
        for i in range(n):
            circ += RX({b: 2.0}).on(i)
    return circ


def run_qaoa(adjacency: np.ndarray, p: int = 1, maxiter: int = 100, seed: int = 0, shots: int = 2000) -> dict:
    a = np.asarray(adjacency, dtype=int)
    n = a.shape[0]
    simulator = Simulator("mqvector", n)
    circuit = ansatz(n, a, p)
    ham = Hamiltonian(notebook_cost_operator(a))
    grad_ops = simulator.get_expectation_with_grad(ham, circuit)
    history: list[float] = []
    def objective(params):
        value, _ = grad_ops(params)
        value = float(np.real(value))
        history.append(value)
        return value
    rng = np.random.default_rng(seed)
    x0 = np.concatenate([rng.uniform(0, 2*np.pi, p), rng.uniform(0, np.pi, p)])
    result = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
    measured = circuit.measure_all()
    counts = simulator.sampling(measured, pr=dict(zip(measured.params_name, result.x)), shots=shots).data
    return {"method": "QAOA(COBYLA)", "p": p, "maxiter": maxiter, "seed": seed,
            "energy": float(result.fun), "success": bool(result.success),
            "nfev": int(result.nfev), "history": [float(x) for x in history],
            "counts": {str(k): int(v) for k, v in counts.items()}}


def run_pfs(adjacency: np.ndarray, p: int = 2, candidates: int = 3, optimizer: str = "COBYLA",
            maxiter: int = 60, seed: int = 0, shots: int = 2000) -> dict:
    """Parameter fixing strategy: optimize one new layer at a time."""
    a = np.asarray(adjacency, dtype=int)
    n = a.shape[0]
    rng = np.random.default_rng(seed)
    simulator = Simulator("mqvector", n)
    ham = Hamiltonian(notebook_cost_operator(a))
    fixed: list[float] = []
    layer_history: list[float] = []
    optimization_history: list[float] = []
    total_evals = 0
    for depth in range(1, p + 1):
        best_value, best_params = np.inf, None
        for _ in range(candidates):
            circuit = ansatz(n, a, depth)
            grad_ops = simulator.get_expectation_with_grad(ham, circuit)
            # Parameters are ordered as all Gamma layers followed by all Beta layers.
            old_depth = depth - 1
            x0 = np.r_[fixed[:old_depth], rng.uniform(0, 2*np.pi),
                       fixed[old_depth:], rng.uniform(0, np.pi)]
            history = []
            def objective(x):
                value, _ = grad_ops(x)
                value = float(np.real(value)); history.append(value); return value
            if optimizer.upper() == "ADAM":
                x = torch.tensor(x0, dtype=torch.float32, requires_grad=True)
                opt = torch.optim.Adam([x], lr=0.01)
                for _step in range(maxiter):
                    opt.zero_grad()
                    value, grad = grad_ops(x.detach().numpy())
                    x.grad = torch.tensor(np.real(grad).reshape(x.shape), dtype=torch.float32)
                    opt.step()
                    history.append(float(np.real(value)))
                result_value, result_params, result_nfev = history[-1], x.detach().numpy(), maxiter
            else:
                result = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
                result_value, result_params, result_nfev = float(result.fun), result.x, int(result.nfev)
            optimization_history.extend(history)
            total_evals += result_nfev
            if result_value < best_value:
                best_value, best_params = result_value, result_params
        fixed = list(best_params)
        layer_history.append(best_value)
    final = ansatz(n, a, p).measure_all()
    counts = simulator.sampling(final, pr=dict(zip(final.params_name, fixed)), shots=shots).data
    return {"method": f"QAOA+PFS({optimizer})", "p": p, "candidates": candidates,
            "maxiter": maxiter, "seed": seed, "energy": best_value, "nfev": total_evals,
            "layer_history": layer_history, "history": optimization_history,
            "counts": {str(k): int(v) for k, v in counts.items()}}
