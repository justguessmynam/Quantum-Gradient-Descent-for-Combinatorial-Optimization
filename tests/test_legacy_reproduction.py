import unittest
import numpy as np

from qgd_mis.legacy import WEIGHT_TARGET, historical_hamiltonian, qgd


class LegacyNotebookRegressionTests(unittest.TestCase):
    def test_weight_target_ground_energy_and_states(self):
        h, probabilities = qgd(WEIGHT_TARGET, gamma=0.02, iterations=200)
        energies = np.diag(h)
        ground = np.flatnonzero(np.isclose(energies, -12.0))
        self.assertEqual(len(ground), 2)
        self.assertEqual([format(i, "010b") for i in ground], ["1000100101", "1001100100"])
        self.assertTrue(np.allclose(probabilities[ground], 0.49994348561192375, atol=1e-12))

    def test_hamiltonian_is_diagonal(self):
        h = historical_hamiltonian(WEIGHT_TARGET)
        self.assertTrue(np.allclose(h, np.diag(np.diag(h))))
