"""Run the network-cut and 0--1 knapsack QGD experiments from the course notebook.

The formulas and numerical settings follow cells 32 and 34 of
``代码的部分/完整实验QGD.ipynb``.  The script also decodes the returned states
and checks the corresponding classical quantities.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "raw" / "extensions"
OUT.mkdir(parents=True, exist_ok=True)


def pauli_z(n: int, qubit: int) -> np.ndarray:
    eye = np.eye(2)
    z = np.diag([1.0, -1.0])
    op: np.ndarray | float = 1.0
    for i in range(n):
        op = np.kron(op, z if i == qubit else eye)
    return np.asarray(op)


def initial_state(n: int) -> np.ndarray:
    state: np.ndarray | float = 1.0
    plus = np.array([[1.0], [1.0]]) / np.sqrt(2.0)
    for _ in range(n):
        state = np.kron(plus, state)
    return np.asarray(state)


def qgd(H: np.ndarray, gamma: float, epsilon: float, iterations: int,
        initial_accumulated: float = 0.0) -> tuple[np.ndarray, list[float], float]:
    state = initial_state(int(np.log2(H.shape[0])))
    # Both notebook Hamiltonians are diagonal.  Applying the operator through
    # its diagonal is algebraically identical to the dense matrix product and
    # avoids materializing the same 1024x1024 multiplication 200,000 times.
    diagonal = np.diag(H)
    accumulated = initial_accumulated
    energies: list[float] = []
    for _ in range(iterations):
        gradient = 2.0 * diagonal[:, None] * state
        accumulated += float(np.linalg.norm(gradient) ** 2)
        step = gamma / (np.sqrt(accumulated) + epsilon)
        state = (1.0 - 2.0 * step * diagonal)[:, None] * state
        state /= np.linalg.norm(state)
        energies.append(float((state.ravel() ** 2 @ diagonal).item()))
    return state, energies, accumulated


def top_states(state: np.ndarray, threshold: float = 0.001) -> list[dict]:
    probs = np.abs(state.ravel()) ** 2
    return [
        {"bitstring": format(i, f"0{int(np.log2(len(probs)))}b"), "probability": float(p)}
        for i, p in enumerate(probs)
        if p > threshold
    ]


def network_experiment() -> dict:
    # Cell 32: the six-node weighted directed network, source=0, sink=5.
    weights = np.array(
        [[0, 5, 8, 0, 0, 0], [0, 0, 3, 0, 6, 0], [0, 0, 0, 7, 0, 0],
         [0, 4, 0, 0, 6, 8], [0, 0, 0, 0, 0, 7], [0, 0, 0, 0, 0, 0]],
        dtype=float,
    )
    n, source, sink = 6, 0, 5
    eye = np.eye(2**n)
    H = np.zeros_like(eye)
    # Exact notebook expression.  The source/sink penalty fixes opposite sides.
    for i in range(n):
        for j in range(n):
            if weights[i, j] != 0:
                H += weights[i, j] * (eye + pauli_z(n, source) @ pauli_z(n, i)) @ (
                    eye + pauli_z(n, sink) @ pauli_z(n, j)
                ) / 4.0
    H += 100.0 * (eye + pauli_z(n, source) @ pauli_z(n, sink))
    state, energy, _ = qgd(H, gamma=2.0, epsilon=0.0001, iterations=100000)
    states = top_states(state)
    decoded = []
    for row in states:
        bits = row["bitstring"]
        # Notebook's output contains both orientations.  Use zero bits as the
        # source side so that source=0 and sink=1 for the displayed cut.
        source_side = [i for i, bit in enumerate(bits) if bit == "0"]
        sink_side = [i for i, bit in enumerate(bits) if bit == "1"]
        capacity = sum(weights[i, j] for i in source_side for j in sink_side)
        decoded.append({**row, "source_side": source_side, "sink_side": sink_side,
                        "cut_capacity": float(capacity),
                        "source_sink_separated": (bits[source] != bits[sink])})
    result = {
        "problem": "network_max_flow_qgd",
        "source": source, "sink": sink, "weights": weights.astype(int).tolist(),
        "settings": {"gamma": 2.0, "epsilon": 0.0001, "iterations": 100000},
        "ground_energy": energy[-1], "states": decoded,
        "max_cut_capacity_among_outputs": max(x["cut_capacity"] for x in decoded),
        "notebook_convergence_iteration": 1,
    }
    (OUT / "network_max_flow_qgd.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def knapsack_hamiltonian(values: list[int], weights: list[int], n: int, capacity: int) -> np.ndarray:
    # Exact cell-34 construction: H_f + 10(2c I - sum(w)I + sum_i w_i Z_i)^2.
    z_value = sum(values[i] * pauli_z(n, i) for i in range(n))
    z_weight = sum(weights[i] * pauli_z(n, i) for i in range(n))
    eye = np.eye(2**n)
    return 2.0 * z_value + 10.0 * (2.0 * capacity * eye - sum(weights) * eye + z_weight) ** 2


def knapsack_experiment() -> dict:
    values = [8, 4, 5, 6, 9, 10, 2, 45, 10, 3]
    weights = [1, 1, 1, 4, 2, 1, 3, 5, 8, 4]
    rows = []
    # Cell 34 runs capacities 1..20, gamma=2 and 10,000 QGD updates each.
    accumulated = 0.0  # Cell 34 keeps the global G across capacities.
    for capacity in range(1, 21):
        H = knapsack_hamiltonian(values, weights, 10, capacity)
        state, energy, accumulated = qgd(H, gamma=2.0, epsilon=0.00001,
                                         iterations=10000,
                                         initial_accumulated=accumulated)
        decoded = []
        for row in top_states(state):
            bits = row["bitstring"]
            selected = [i for i, bit in enumerate(bits) if bit == "1"]
            total_weight = sum(weights[i] for i in selected)
            total_value = sum(values[i] for i in selected)
            decoded.append({**row, "selected_items": selected,
                            "total_weight": total_weight, "total_value": total_value,
                            "feasible": total_weight <= capacity})
        rows.append({"capacity": capacity, "energy": energy[-1], "states": decoded})
    result = {
        "problem": "0_1_knapsack_qgd", "values": values, "weights": weights,
        "settings": {"gamma": 2.0, "epsilon": 0.00001, "iterations": 10000,
                      "capacities": [1, 20]},
        "runs": rows,
    }
    (OUT / "knapsack_qgd.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def write_report(network: dict, knapsack: dict) -> None:
    net = network["states"]
    last = knapsack["runs"][-1]
    lines = ["# QGD extension results", "", "## Network maximum flow", "",
             f"- ground energy: {network['ground_energy']:.10f}",
             f"- maximum decoded cut capacity: {network['max_cut_capacity_among_outputs']:.1f}",
             "- decoded states:"]
    lines += [f"  - `{x['bitstring']}` probability={x['probability']:.6f}, "
              f"cut capacity={x['cut_capacity']:.1f}, source side={x['source_side']}"
              for x in net]
    lines += ["", "## 0-1 knapsack", "", "- capacities tested: 1--20",
              f"- capacity 20 final energy: {last['energy']:.10f}",
              "- capacity 20 decoded states:"]
    lines += [f"  - `{x['bitstring']}` probability={x['probability']:.6f}, "
              f"weight={x['total_weight']}, value={x['total_value']}, feasible={x['feasible']}"
              for x in last["states"]]
    (OUT / "qgd_extensions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Compact figure used by the paper: decoded feasible QGD value versus the
    # exact classical optimum for each tested capacity, plus the flow cut.
    capacities = [row["capacity"] for row in knapsack["runs"]]
    qgd_values = [max((x["total_value"] for x in row["states"] if x["feasible"]), default=np.nan)
                  for row in knapsack["runs"]]
    values, weights = knapsack["values"], knapsack["weights"]
    exact = []
    for capacity in capacities:
        exact.append(max(sum(v * b for v, b in zip(values, bits))
                         for bits in __import__("itertools").product([0, 1], repeat=len(values))
                         if sum(w * b for w, b in zip(weights, bits)) <= capacity))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    labels = [x["bitstring"] for x in network["states"]]
    axes[0].bar(labels, [x["cut_capacity"] for x in network["states"]], color="#4472c4")
    axes[0].axhline(network["max_cut_capacity_among_outputs"], color="#c00000", ls="--", lw=1)
    axes[0].set_title("QGD network cut capacities"); axes[0].set_xlabel("Bitstring"); axes[0].set_ylabel("Capacity")
    axes[1].plot(capacities, exact, label="Exact feasible optimum", color="#c00000")
    axes[1].plot(capacities, qgd_values, "o-", label="QGD decoded value", color="#4472c4")
    axes[1].set_title("QGD knapsack sweep"); axes[1].set_xlabel("Capacity"); axes[1].set_ylabel("Value")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(ROOT / "paper" / "qgd_extensions.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    network = network_experiment()
    knapsack = knapsack_experiment()
    write_report(network, knapsack)
    print(OUT / "qgd_extensions.md")
