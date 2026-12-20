import unittest
import numpy as np

from qgd_mis.fixtures import HISTORICAL_SPARSE_10
from qgd_mis.legacy import historical_hamiltonian


class TexSparseFixtureTests(unittest.TestCase):
    def test_old_hamiltonian_energy_matches_tex_claim(self):
        energy = float(np.diag(historical_hamiltonian(HISTORICAL_SPARSE_10)).min())
        self.assertEqual(energy, -4.5)
