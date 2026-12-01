"""Demo Ch. 2: solve A x = b from scratch vs np.linalg.solve."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from foundations_scratch import solve_linear_system, matrix_inverse

if __name__ == "__main__":
    A = np.array([[2.0, 1.0], [1.0, 3.0]])
    b = np.array([5.0, 10.0])
    x = solve_linear_system(A, b)
    print("A =\n", A, "\nb =", b)
    print("x (scratch) =", x)
    print("x (np.linalg) =", np.linalg.solve(A, b))
    assert np.allclose(x, np.linalg.solve(A, b))
    print("check: max |x - x_ref| =", np.max(np.abs(x - np.linalg.solve(A, b))))
    print("A^{-1} (scratch) =\n", matrix_inverse(A))
    assert np.allclose(matrix_inverse(A), np.linalg.inv(A))
    print("inverse check: OK")
