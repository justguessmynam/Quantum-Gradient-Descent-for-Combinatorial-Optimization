"""Historical 10-vertex matrices copied read-only from an old notebook.

Source: fixed graph fixture used by the project experiments. The labels preserve
the requested regression names; R001 verifies whether the old claimed counts
and energies agree with the clean C(x) encoding.
"""

import numpy as np


HISTORICAL_SPARSE_10 = np.array([
    [0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 1, 1, 0],
    [1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
], dtype=int)

HISTORICAL_DENSE_10 = np.array([
    [0,0,1,1,1,1,1,0,0,0],
    [0,0,1,1,0,1,1,0,1,0],
    [1,1,0,1,0,1,1,0,1,0],
    [1,1,1,0,1,0,1,0,1,1],
    [1,0,0,1,0,0,0,0,1,1],
    [1,1,1,0,0,0,1,1,1,1],
    [1,1,1,1,0,1,0,1,1,0],
    [0,0,0,0,0,1,1,0,0,1],
    [0,1,1,1,1,1,1,0,0,1],
    [0,0,0,1,1,1,0,1,1,0],
], dtype=int)

