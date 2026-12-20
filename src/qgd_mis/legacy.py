"""Compatibility implementation of the MIS Hamiltonian used in the notebooks.

This module intentionally keeps the historical convention so old figures and
numbers can be reproduced.  The clean C(x) encoding lives in :mod:`qgd_mis.mis`.
"""
from __future__ import annotations

import numpy as np


WEIGHT_TARGET = np.array([
    [0,1,1,0,0,1,0,0,1,0],
    [1,0,1,1,1,1,1,1,1,1],
    [1,1,0,0,1,0,0,1,1,0],
    [0,1,0,0,0,1,1,0,0,1],
    [0,1,1,0,0,1,1,0,1,0],
    [1,1,0,1,1,0,1,1,1,1],
    [0,1,0,1,1,1,0,1,0,0],
    [0,1,1,0,0,1,1,0,0,0],
    [1,1,1,0,1,1,0,0,0,0],
    [0,1,0,1,0,1,0,0,0,0],
], dtype=int)


def pauli_z(n: int, qubit: int) -> np.ndarray:
    z = np.diag([1.0, -1.0])
    out = np.array([[1.0]])
    for i in range(n):
        out = np.kron(out, z if i == qubit else np.eye(2))
    return out


def historical_hamiltonian(weights: np.ndarray) -> np.ndarray:
    """Return the exact dense matrix from ``完整实验QGD.ipynb``."""
    a = np.asarray(weights, dtype=int)
    n = a.shape[0]
    h = np.zeros((2**n, 2**n), dtype=float)
    z = [pauli_z(n, i) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if a[i, j] != 0:
                h += (z[i] @ z[j] - z[j] - z[i]) / 2.0
        h += z[i] / 2.0
    return h


def initial_plus_state(n: int) -> np.ndarray:
    x0 = np.array([[1.0], [1.0]]) / np.sqrt(2.0)
    state = x0
    for _ in range(n - 1):
        state = np.kron(state, x0)
    return state


def qgd(weights: np.ndarray, gamma: float = 0.02, iterations: int = 200) -> tuple[np.ndarray, np.ndarray]:
    h = historical_hamiltonian(weights)
    state = initial_plus_state(weights.shape[0])
    update = np.eye(h.shape[0]) - 2.0 * gamma * h
    for _ in range(iterations):
        state = update @ state
        norm = np.linalg.norm(state)
        if norm == 0:
            raise FloatingPointError("QGD state collapsed to zero")
        state = state / norm
    probs = np.abs(state[:, 0]) ** 2
    return h, probs


def graph_independent_sets(weights: np.ndarray) -> list[tuple[int, ...]]:
    a = np.asarray(weights, dtype=int)
    n = a.shape[0]
    out = []
    for mask in range(1 << n):
        vertices = tuple(i for i in range(n) if mask & (1 << (n - 1 - i)))
        if all(not (mask & (1 << (n - 1-u))) or not (mask & (1 << (n - 1-v))) or not a[u,v]
               for u in range(n) for v in range(u+1,n)):
            out.append(vertices)
    return out
