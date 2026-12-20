"""Small, exact MIS encoding used only for R001.

The bitstring convention is explicit: character ``i`` is vertex ``i``.
For a bitstring x, the diagonal Hamiltonian is

    C(x) = -sum_i x_i + 2 * sum_(u,v in E) x_u x_v.

Thus every infeasible set pays a positive edge penalty and the ground states
are exactly the maximum independent sets.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable, Sequence

import numpy as np


def _as_adjacency(adjacency: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
    a = np.asarray(adjacency, dtype=int)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if np.any(a < 0):
        raise ValueError("adjacency entries must be non-negative")
    if np.any(np.diag(a) != 0):
        raise ValueError("self-loops are not supported")
    if not np.array_equal(a, a.T):
        raise ValueError("MIS adjacency must be symmetric")
    return (a != 0).astype(int)


def adjacency_from_edges(n: int, edges: Iterable[tuple[int, int]]) -> np.ndarray:
    if n < 0:
        raise ValueError("n must be non-negative")
    a = np.zeros((n, n), dtype=int)
    for u, v in edges:
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"edge {(u, v)} is outside 0..{n - 1}")
        if u == v:
            raise ValueError("self-loops are not supported")
        a[u, v] = a[v, u] = 1
    return a


def bitstring_to_vertices(bitstring: str) -> tuple[int, ...]:
    if any(bit not in "01" for bit in bitstring):
        raise ValueError("bitstring must contain only 0 and 1")
    return tuple(i for i, bit in enumerate(bitstring) if bit == "1")


def vertices_to_bitstring(vertices: Iterable[int], n: int) -> str:
    selected = set(vertices)
    if any(v < 0 or v >= n for v in selected):
        raise ValueError("vertex is outside the graph")
    return "".join("1" if i in selected else "0" for i in range(n))


def is_independent_set(adjacency: Sequence[Sequence[int]] | np.ndarray, vertices: Iterable[int]) -> bool:
    a = _as_adjacency(adjacency)
    chosen = tuple(vertices)
    if len(set(chosen)) != len(chosen) or any(v < 0 or v >= a.shape[0] for v in chosen):
        raise ValueError("vertices must be distinct valid vertex indices")
    return all(a[u, v] == 0 for i, u in enumerate(chosen) for v in chosen[i + 1 :])


def objective_C(adjacency: Sequence[Sequence[int]] | np.ndarray, bitstring: str) -> int:
    a = _as_adjacency(adjacency)
    if len(bitstring) != a.shape[0]:
        raise ValueError("bitstring length must equal the number of vertices")
    x = np.fromiter((int(b) for b in bitstring), dtype=int, count=a.shape[0])
    edge_penalty = sum(int(x[u] * x[v]) for u in range(a.shape[0]) for v in range(u + 1, a.shape[0]) if a[u, v])
    return int(-x.sum() + 2 * edge_penalty)


def enumerate_states(n: int) -> list[str]:
    return ["".join(bits) for bits in product("01", repeat=n)]


def diagonal_energies(adjacency: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
    a = _as_adjacency(adjacency)
    return np.array([objective_C(a, bits) for bits in enumerate_states(a.shape[0])], dtype=float)


def explicit_hamiltonian_matrix(adjacency: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
    """Build H from explicit Kronecker Pauli-Z matrices.

    With x_i=(1-Z_i)/2 this is exactly the diagonal operator whose eigenvalue
    on |x> is objective_C(adjacency, x).
    """
    a = _as_adjacency(adjacency)
    n = a.shape[0]
    identity = np.eye(2**n)
    z = np.diag([1.0, -1.0])

    def pauli_z(i: int) -> np.ndarray:
        out = np.array([[1.0]])
        for j in range(n):
            out = np.kron(out, z if j == i else np.eye(2))
        return out

    z_ops = [pauli_z(i) for i in range(n)]
    edges = [(u, v) for u in range(n) for v in range(u + 1, n) if a[u, v]]
    h = ((len(edges) - n) / 2.0) * identity
    degree = a.sum(axis=1)
    for i in range(n):
        h = h + 0.5 * (1.0 - degree[i]) * z_ops[i]
    for u, v in edges:
        h = h + 0.5 * (z_ops[u] @ z_ops[v])
    return h


@dataclass(frozen=True)
class GroundStates:
    energy: float
    bitstrings: tuple[str, ...]

    @property
    def vertex_sets(self) -> tuple[tuple[int, ...], ...]:
        return tuple(bitstring_to_vertices(bits) for bits in self.bitstrings)


def ground_states(adjacency: Sequence[Sequence[int]] | np.ndarray) -> GroundStates:
    energies = diagonal_energies(adjacency)
    states = enumerate_states(len(np.asarray(adjacency)))
    minimum = float(energies.min())
    return GroundStates(minimum, tuple(bits for bits, value in zip(states, energies) if value == minimum))


def validate_instance(adjacency: Sequence[Sequence[int]] | np.ndarray) -> dict:
    a = _as_adjacency(adjacency)
    states = enumerate_states(a.shape[0])
    energies = diagonal_energies(a)
    explicit = explicit_hamiltonian_matrix(a)
    diagonal_match = bool(np.allclose(np.diag(explicit), energies))
    off_diagonal_zero = bool(np.allclose(explicit - np.diag(np.diag(explicit)), 0.0))
    minimum = float(energies.min())
    ground = tuple(bits for bits, value in zip(states, energies) if value == minimum)
    infeasible = [bits for bits in states if not is_independent_set(a, bitstring_to_vertices(bits))]
    infeasible_above_ground = all(objective_C(a, bits) > minimum for bits in infeasible)
    return {
        "n": int(a.shape[0]),
        "edge_count": int(a.sum() // 2),
        "state_count": len(states),
        "energy_relation_pass": diagonal_match,
        "explicit_matrix_diagonal_pass": diagonal_match,
        "explicit_matrix_off_diagonal_zero_pass": off_diagonal_zero,
        "ground_energy": minimum,
        "ground_state_count": len(ground),
        "ground_bitstrings": list(ground),
        "ground_vertex_sets": [list(bitstring_to_vertices(bits)) for bits in ground],
        "infeasible_state_count": len(infeasible),
        "infeasible_strictly_above_ground_pass": infeasible_above_ground,
        "all_checks_pass": bool(diagonal_match and off_diagonal_zero and infeasible_above_ground),
    }
