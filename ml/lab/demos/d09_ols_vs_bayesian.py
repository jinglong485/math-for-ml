"""Ch 9 demo: OLS vs Bayesian linear regression (posterior mean and predictive)."""
import numpy as np

from ml_scratch import (bayesian_linear_regression_posterior,
                        bayesian_predictive, ols_closed_form, predict_linear)


def main():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 1))
    w_true = np.array([1.0, 2.0])
    y = X @ w_true[1:] + w_true[0] + 0.5 * rng.standard_normal(40)

    w_ols = ols_closed_form(X, y)
    post_mean, post_cov = bayesian_linear_regression_posterior(
        X, y, np.zeros(2), np.eye(2), 0.25)
    print(f"true w      = {w_true}")
    print(f"OLS w       = {np.round(w_ols, 3)}")
    print(f"posterior w = {np.round(post_mean, 3)} (prior N(0, I) shrinks OLS toward 0)")
    assert np.allclose(post_mean, w_ols, atol=0.3)

    X_new = np.array([[0.0], [1.0], [-1.0]])
    mean, var = bayesian_predictive(X_new, post_mean, post_cov, 0.25)
    print(f"predictive means at x = 0, 1, -1: {np.round(mean, 3)}")
    print(f"predictive variances: {np.round(var, 3)} (all above the noise 0.25)")
    assert np.all(var > 0.25)
    assert np.allclose(mean, predict_linear(X_new, post_mean), atol=1e-10)
    print("check passed: Bayesian posterior is close to OLS and predictive variance grows with uncertainty")


if __name__ == "__main__":
    main()
