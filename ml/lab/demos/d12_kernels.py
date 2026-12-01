"""Ch 12 demo: kernel matrices -- linear, RBF and polynomial."""
import numpy as np

from ml_scratch import kernel_matrix


def main():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    for kernel, kwargs in [("linear", {}), ("rbf", {"gamma": 1.0}),
                           ("poly", {"degree": 2})]:
        K = kernel_matrix(X, X, kernel=kernel, **kwargs)
        print(f"{kernel} kernel:\n{np.round(K, 3)}")
        assert np.allclose(K, K.T), "kernel matrices are symmetric"
        assert np.all(np.linalg.eigvalsh(K) >= -1e-10), "kernel matrices are PSD"
    K_rbf = kernel_matrix(X, X, kernel="rbf", gamma=1.0)
    assert K_rbf[0, 0] == 1.0 and K_rbf[0, 1] == np.exp(-1.0)
    # the RBF kernel decays with distance: neighbours are more similar than diagonals
    assert K_rbf[0, 1] > K_rbf[0, 3]
    print("check passed: all three kernels are symmetric, PSD, and behave as expected")


if __name__ == "__main__":
    main()
