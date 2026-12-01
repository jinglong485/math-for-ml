"""Ch 11 demo: BIC picks the number of mixture components."""
import numpy as np

from ml_scratch import bic_gmm, em_gmm, log_likelihood_gmm


def main():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.standard_normal((100, 2)) + np.array([3.0, 0.0]),
                   rng.standard_normal((100, 2)) + np.array([-3.0, 0.0])])
    for K in (1, 2, 3):
        weights, means, covs, _ = em_gmm(X, K, seed=0)
        ll = log_likelihood_gmm(X, weights, means, covs)
        print(f"K = {K}: log-likelihood = {ll:.1f}, BIC = {bic_gmm(ll, len(X), 2, K):.1f}")
    bics = []
    for K in (1, 2, 3):
        weights, means, covs, _ = em_gmm(X, K, seed=0)
        bics.append(bic_gmm(log_likelihood_gmm(X, weights, means, covs), len(X), 2, K))
    assert bics[1] < bics[0] and bics[1] < bics[2]
    print("check passed: BIC is smallest at the true K = 2")


if __name__ == "__main__":
    main()
