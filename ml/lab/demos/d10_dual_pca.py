"""Ch 10 demo: dual (Gram-matrix) PCA agrees with primal PCA when n < d."""
import numpy as np

from ml_scratch import pca_dual_fit, pca_fit


def main():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6, 30))  # n = 6 < d = 30
    comps_p, ev_p, _ = pca_fit(X, 3)
    comps_d, ev_d, _ = pca_dual_fit(X, 3)
    print(f"primal explained variance: {np.round(ev_p, 4)}")
    print(f"dual   explained variance: {np.round(ev_d, 4)}")
    print(f"max |component| difference (up to sign): "
          f"{np.max(np.abs(np.abs(comps_p) - np.abs(comps_d))):.2e}")
    assert np.allclose(ev_d, ev_p)
    assert np.allclose(np.abs(comps_d), np.abs(comps_p), atol=1e-8)
    print("check passed: dual PCA recovers the same components and variances as primal PCA")


if __name__ == "__main__":
    main()
