"""Demo Ch. 7: constrained quadratic via KKT (Lagrange multipliers)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from foundations_scratch import lagrange_equality_quadratic

if __name__ == "__main__":
    # minimise 0.5 ||x||^2 subject to x1 + x2 = 1 -> x = (0.5, 0.5)
    x, lam = lagrange_equality_quadratic(np.eye(2), np.zeros(2),
                                         np.array([[1.0, 1.0]]), np.array([1.0]))
    print("x* =", x, " lambda =", lam)
    print("constraint A x =", np.array([[1.0, 1.0]]) @ x, "(should be 1)")
    assert np.allclose(x, [0.5, 0.5], atol=1e-10)
    assert np.allclose(np.array([[1.0, 1.0]]) @ x, [1.0])
    print("check: OK")
