"""Reproduce the historical MIS QGD run from the course notebook."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qgd_mis.legacy import WEIGHT_TARGET, graph_independent_sets, qgd


def main() -> None:
    h, probs = qgd(WEIGHT_TARGET, gamma=0.02, iterations=200)
    n = WEIGHT_TARGET.shape[0]
    energies = np.diag(h)
    ground_energy = float(energies.min())
    ground_indices = np.flatnonzero(np.isclose(energies, ground_energy))
    top = np.argsort(probs)[::-1]
    graph_sets = graph_independent_sets(WEIGHT_TARGET)
    alpha = max(map(len, graph_sets))
    max_sets = [list(s) for s in graph_sets if len(s) == alpha]
    result = {
        "source": "paper/main.tex experiment configuration",
        "hamiltonian": "historical_mis_hamiltonian",
        "n": n,
        "edge_count": int(WEIGHT_TARGET.sum() // 2),
        "gamma": 0.02,
        "iterations": 200,
        "ground_energy": ground_energy,
        "ground_state_count": int(len(ground_indices)),
        "ground_state_bitstrings": [format(int(i), f"0{n}b") for i in ground_indices],
        "graph_alpha": alpha,
        "graph_max_independent_sets": max_sets,
        "top_probabilities": [
            {"bitstring": format(int(i), f"0{n}b"), "probability": float(probs[i]), "energy": float(energies[i])}
            for i in top[:12] if probs[i] > 1e-8
        ],
    }
    out = ROOT / "results" / "raw" / "reproduction"
    out.mkdir(parents=True, exist_ok=True)
    (out / "mis_qgd.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Historical MIS QGD reproduction", "", f"- graph: `完整实验QGD.ipynb` weight_target", f"- vertices: {n}", f"- edges: {result['edge_count']}", f"- ground energy: {ground_energy:.12f}", f"- graph alpha: {alpha}", "", "## Highest probabilities"]
    lines.extend(f"- `{r['bitstring']}`: p={r['probability']:.12f}, E={r['energy']:.6f}" for r in result["top_probabilities"])
    (out / "mis_qgd.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
