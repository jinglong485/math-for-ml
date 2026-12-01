"""Ch 11 demo: EM fits a two-component Gaussian mixture to bimodal data."""
import numpy as np

from ml_scratch import em_gmm, log_likelihood_gmm, predict_gmm


def main():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.standard_normal((100, 2)) + np.array([3.0, 0.0]),
                   rng.standard_normal((100, 2)) + np.array([-3.0, 0.0])])
    y_true = np.array([0] * 100 + [1] * 100)
    weights, means, covs, hist = em_gmm(X, 2, seed=0)
    print(f"EM ran {len(hist)} iterations; log-likelihood {hist[0]:.1f} -> {hist[-1]:.1f}")
    print(f"weights: {np.round(weights, 3)}")
    print(f"means:\n{np.round(means, 3)}")
    labels = predict_gmm(X, weights, means, covs)
    acc = max(np.mean(labels == y_true), np.mean(labels == 1 - y_true))
    print(f"clustering accuracy (up to label swap): {acc:.1%}")
    assert hist[-1] > hist[0]
    assert all(hist[i + 1] >= hist[i] - 1e-6 for i in range(len(hist) - 1))
    assert acc > 0.95
    assert log_likelihood_gmm(X, weights, means, covs) == hist[-1]
    print("check passed: EM increases the log-likelihood and recovers the two clusters")


if __name__ == "__main__":
    main()
