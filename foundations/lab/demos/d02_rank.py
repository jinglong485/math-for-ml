"""Demo Ch. 2: rank by elimination vs np.linalg.matrix_rank."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from foundations_scratch import matrix_rank

if __name__ == "__main__":
    A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 7.0], [3.0, 6.0, 10.0]])
    print("A =\n", A)
    print("rank (scratch) =", matrix_rank(A))
    print("rank (np.linalg) =", np.linalg.matrix_rank(A))
    assert matrix_rank(A) == np.linalg.matrix_rank(A) == 2
    rng = np.random.default_rng(0)
    B = rng.standard_normal((6, 5))
    print("random 6x5 rank (scratch) =", matrix_rank(B), " ref =", np.linalg.matrix_rank(B))
    assert matrix_rank(B) == np.linalg.matrix_rank(B)
    print("check: OK")
