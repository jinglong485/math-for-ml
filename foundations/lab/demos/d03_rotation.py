"""Demo Ch. 3: 2-D and 3-D rotations (Rodrigues) vs known values."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from foundations_scratch import rotation_matrix_2d, rotation_matrix_3d

if __name__ == "__main__":
    R = rotation_matrix_2d(np.pi / 2)
    print("R2(90deg) @ [1, 0] =", R @ [1.0, 0.0])
    assert np.allclose(R @ [1.0, 0.0], [0.0, 1.0], atol=1e-12)
    R3 = rotation_matrix_3d([0, 0, 1], np.pi / 2)
    print("R3(z, 90deg) @ [1, 0, 0] =", R3 @ [1.0, 0.0, 0.0])
    assert np.allclose(R3 @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
    print("orthogonality: max |R3^T R3 - I| =", np.max(np.abs(R3.T @ R3 - np.eye(3))))
    assert np.allclose(R3.T @ R3, np.eye(3), atol=1e-12)
    print("det(R3) (np.linalg) =", np.linalg.det(R3))
    assert abs(np.linalg.det(R3) - 1.0) < 1e-12
    print("check: OK")
