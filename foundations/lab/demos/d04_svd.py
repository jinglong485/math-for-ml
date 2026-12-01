"""Demo Ch. 4: SVD from scratch vs np.linalg.svd; rank-1 approximation."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from foundations_scratch import svd_from_scratch, low_rank_approximation

if __name__ == "__main__":
    rng = np.random.default_rng(2)
    A = rng.standard_normal((5, 4))
    U, s, Vt = svd_from_scratch(A)
    print("singular values (scratch) =", s)
    print("singular values (np.linalg) =", np.linalg.svd(A, compute_uv=False))
    assert np.allclose(s, np.linalg.svd(A, compute_uv=False), atol=1e-10)
    print("reconstruction error =", np.max(np.abs(U[:, :4] @ np.diag(s) @ Vt - A)))
    assert np.allclose(U[:, :4] @ np.diag(s) @ Vt, A, atol=1e-10)
    A1 = low_rank_approximation(A, 1)
    print("rank-1 approx error (Frobenius) =", np.linalg.norm(A - A1))
    print("rank-2 approx error =", np.linalg.norm(A - low_rank_approximation(A, 2)))
    print("check: OK")
