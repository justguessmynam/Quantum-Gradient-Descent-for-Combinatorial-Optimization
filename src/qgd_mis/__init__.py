"""Minimal, dependency-light MIS encoding utilities for R001."""

from .mis import (
    adjacency_from_edges,
    bitstring_to_vertices,
    enumerate_states,
    explicit_hamiltonian_matrix,
    ground_states,
    is_independent_set,
    objective_C,
    validate_instance,
    vertices_to_bitstring,
)

__all__ = [
    "adjacency_from_edges",
    "bitstring_to_vertices",
    "enumerate_states",
    "explicit_hamiltonian_matrix",
    "ground_states",
    "is_independent_set",
    "objective_C",
    "validate_instance",
    "vertices_to_bitstring",
]
