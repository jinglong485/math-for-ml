"""Demo Ch. 7: gradient descent on a quadratic vs the known minimiser."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from foundations_scratch import gradient_descent

if __name__ == "__main__":
    A = np.array([[2.0, 0.0], [0.0, 4.0]])
    b = np.array([-2.0, -4.0])
    f = lambda x: float(0.5 * x @ A @ x + b @ x)
    g = lambda x: A @ x + b
    x, hist = gradient_descent(f, g, np.array([0.0, 0.0]), lr=0.1, n_iter=200)
    print("x* (GD) =", x, " known minimiser = [1, 1]")
    print("f(x*) =", f(x), " f([1,1]) =", f(np.array([1.0, 1.0])))
    print("loss first / last =", f(hist[0]), f(hist[-1]))
    assert np.allclose(x, [1.0, 1.0], atol=1e-6)
    assert f(hist[-1]) < f(hist[0])
    print("check: OK")
