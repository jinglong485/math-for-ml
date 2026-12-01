"""Demo Ch. 5: numerical gradient vs analytic gradient (gradcheck)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from foundations_scratch import numerical_gradient, gradient_quadratic

if __name__ == "__main__":
    A = np.array([[2.0, 0.5], [0.5, 3.0]])
    b = np.array([1.0, -2.0])
    f = lambda x: float(0.5 * x @ A @ x + b @ x)
    x = np.array([0.3, -0.7])
    g_num = numerical_gradient(f, x)
    g_ana = gradient_quadratic(A, b, x)
    print("numerical grad =", g_num)
    print("analytic  grad =", g_ana)
    print("max |diff| =", np.max(np.abs(g_num - g_ana)))
    assert np.allclose(g_num, g_ana, atol=1e-6)
    print("check: OK")
