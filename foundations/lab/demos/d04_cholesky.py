"""Demo Ch. 4: Cholesky factorisation vs np.linalg.cholesky."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from foundations_scratch import cholesky

if __name__ == "__main__":
    A = np.array([[4.0, 2.0], [2.0, 3.0]])
    L = cholesky(A)
    print("L (scratch) =\n", L)
    print("L (np.linalg) =\n", np.linalg.cholesky(A))
    assert np.allclose(L, np.linalg.cholesky(A))
    print("reconstruction error max |L L^T - A| =", np.max(np.abs(L @ L.T - A)))
    assert np.allclose(L @ L.T, A)
    print("check: OK")
