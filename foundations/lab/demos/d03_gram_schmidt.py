"""Demo Ch. 3: Gram-Schmidt orthonormalisation vs np.linalg.qr."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from foundations_scratch import gram_schmidt

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    V = rng.standard_normal((5, 3))
    Q = gram_schmidt(V)
    print("Q^T Q =\n", Q.T @ Q)
    print("max |Q^T Q - I| =", np.max(np.abs(Q.T @ Q - np.eye(3))))
    assert np.allclose(Q.T @ Q, np.eye(3), atol=1e-10)
    Qr, _ = np.linalg.qr(V)
    print("span check: max |V - Q Q^T V| =", np.max(np.abs(V - Q @ (Q.T @ V))))
    assert np.allclose(V, Q @ (Q.T @ V), atol=1e-10)
    print("check: OK (same span as np.linalg.qr)")
