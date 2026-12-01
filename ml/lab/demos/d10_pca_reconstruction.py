"""Ch 10 demo: PCA reconstruction -- error falls as components are added."""
import numpy as np

from ml_scratch import (choose_n_components, explained_variance_ratio,
                        pca_fit, pca_reconstruct, pca_transform,
                        reconstruction_error)


def main():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 5)) @ np.diag([4.0, 3.0, 2.0, 1.0, 0.5])
    comps, ev, mean = pca_fit(X, 5)
    print(f"explained variance: {np.round(ev, 2)}")
    print(f"variance ratios:    {np.round(explained_variance_ratio(ev), 3)}")
    print(f"components for 95% of variance: {choose_n_components(ev, 0.95)}")
    for k in (1, 2, 3, 5):
        comps_k, _, _ = pca_fit(X, k)
        X_hat = pca_reconstruct(pca_transform(X, comps_k, mean), comps_k, mean)
        print(f"k = {k}: reconstruction MSE = {reconstruction_error(X, X_hat):.4f}")
    comps1, _, _ = pca_fit(X, 1)
    err1 = reconstruction_error(X, pca_reconstruct(pca_transform(X, comps1, mean), comps1, mean))
    comps5, _, _ = pca_fit(X, 5)
    err5 = reconstruction_error(X, pca_reconstruct(pca_transform(X, comps5, mean), comps5, mean))
    assert err1 > err5 and err5 < 1e-12
    print("check passed: reconstruction error decreases with k and vanishes at k = d")


if __name__ == "__main__":
    main()
