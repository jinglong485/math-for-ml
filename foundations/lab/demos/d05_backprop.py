"""Demo Ch. 5: backprop through y = W x + b, checked by finite differences."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from foundations_scratch import backprop_affine, numerical_gradient

if __name__ == "__main__":
    W = np.array([[1.0, 2.0], [3.0, 4.0]])
    x = np.array([0.5, -1.0])
    b = np.array([0.1, 0.2])
    dy = np.array([1.0, -2.0])
    dW, dx, db = backprop_affine(dy, W, x, b)
    print("dW =\n", dW, "\ndx =", dx, " db =", db)
    assert np.allclose(dW, np.outer(dy, x)) and np.allclose(dx, W.T @ dy) and np.allclose(db, dy)
    loss = lambda xx: float(dy @ (W @ xx + b))
    print("dx (finite diff) =", numerical_gradient(loss, x))
    assert np.allclose(dx, numerical_gradient(loss, x), atol=1e-6)
    print("check: OK")
