"""Ch 8 demo: k-fold cross-validation of OLS, and AIC/BIC model choice."""
import numpy as np

from ml_scratch import aic_bic, cross_val_mse_linear, ols_closed_form, residual_sum_of_squares


def main():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 2))
    y = 1.0 + 2.0 * X[:, 0] - X[:, 1] + 0.3 * rng.standard_normal(120)
    mse = cross_val_mse_linear(X, y, k=5, seed=0)
    print(f"5-fold CV MSE of OLS: {mse:.4f} (noise variance is 0.09)")
    assert mse < 0.2

    # AIC/BIC: a quadratic model (extra feature) barely helps here, so the
    # simpler linear model should win on BIC.
    w = ols_closed_form(X, y)
    n = len(y)
    rss = residual_sum_of_squares(X, y, w)
    loglik = -0.5 * n * (np.log(2 * np.pi * rss / n) + 1)
    aic, bic = aic_bic(loglik, 3, n)
    print(f"linear model: AIC = {aic:.1f}, BIC = {bic:.1f}")
    X2 = np.column_stack([X, X[:, 0] ** 2])
    w2 = ols_closed_form(X2, y)
    rss2 = residual_sum_of_squares(X2, y, w2)
    loglik2 = -0.5 * n * (np.log(2 * np.pi * rss2 / n) + 1)
    aic2, bic2 = aic_bic(loglik2, 4, n)
    print(f"quadratic model: AIC = {aic2:.1f}, BIC = {bic2:.1f}")
    assert bic < bic2
    print("check passed: CV error is near the noise level and BIC prefers the linear model")


if __name__ == "__main__":
    main()
