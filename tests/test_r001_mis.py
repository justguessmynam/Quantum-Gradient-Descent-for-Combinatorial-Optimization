import unittest

import numpy as np

from qgd_mis.fixtures import HISTORICAL_SPARSE_10
from qgd_mis.mis import (
    adjacency_from_edges,
    bitstring_to_vertices,
    explicit_hamiltonian_matrix,
    ground_states,
    is_independent_set,
    objective_C,
    validate_instance,
    vertices_to_bitstring,
)


class R001CoreTests(unittest.TestCase):
    def test_edge_list_and_mapping(self):
        a = adjacency_from_edges(4, [(0, 1), (1, 2)])
        self.assertEqual(bitstring_to_vertices("1010"), (0, 2))
        self.assertEqual(vertices_to_bitstring((0, 2), 4), "1010")
        self.assertTrue(is_independent_set(a, (0, 2)))
        self.assertFalse(is_independent_set(a, (0, 1)))

    def test_hand_graphs_have_consistent_explicit_hamiltonian(self):
        graphs = [
            adjacency_from_edges(4, [(0, 1), (1, 2), (2, 3)]),
            adjacency_from_edges(5, [(0, 1), (0, 2), (1, 2), (3, 4)]),
            adjacency_from_edges(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]),
        ]
        for a in graphs:
            result = validate_instance(a)
            self.assertTrue(result["all_checks_pass"])
            h = explicit_hamiltonian_matrix(a)
            self.assertTrue(np.allclose(h, np.diag(np.diag(h))))

    def test_objective_is_the_hamiltonian_diagonal(self):
        a = adjacency_from_edges(4, [(0, 1), (2, 3)])
        h = explicit_hamiltonian_matrix(a)
        for index, bits in enumerate((f"{i:04b}" for i in range(16))):
            self.assertEqual(h[index, index], objective_C(a, bits))

    def test_ground_space_is_exactly_maximum_independent_sets(self):
        a = adjacency_from_edges(4, [(0, 1), (1, 2), (2, 3)])
        ground = ground_states(a)
        self.assertEqual(ground.energy, -2.0)
        self.assertEqual(set(ground.bitstrings), {"0101", "1001", "1010"})
        for bits in ground.bitstrings:
            self.assertTrue(is_independent_set(a, bitstring_to_vertices(bits)))

    def test_every_infeasible_state_is_strictly_above_ground(self):
        a = adjacency_from_edges(4, [(0, 1), (1, 2), (2, 3)])
        result = validate_instance(a)
        self.assertTrue(result["infeasible_strictly_above_ground_pass"])


class HistoricalRegressionTests(unittest.TestCase):
    """These tests intentionally pin the old claims and expose mismatches."""

    def test_old_sparse_claim(self):
        result = validate_instance(HISTORICAL_SPARSE_10)
        self.assertEqual(result["ground_state_count"], 12)
        self.assertEqual(result["ground_energy"], -5.0)

if __name__ == "__main__":
    unittest.main()
