"""Ch 9 demo: ridge regression shrinks the slopes but not the intercept."""
import numpy as np

from ml_scratch import ols_closed_form, ridge_closed_form


def main():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 3))
    w_true = np.array([1.5, 2.0, -1.0, 0.5])
    y = X @ w_true[1:] + w_true[0] + 0.1 * rng.standard_normal(60)

    w_ols = ols_closed_form(X, y)
    print(f"OLS   w = {np.round(w_ols, 3)}")
    for lam in (1.0, 10.0, 1000.0):
        w_r = ridge_closed_form(X, y, lam=lam)
        print(f"ridge lam={lam:>7.1f}: w = {np.round(w_r, 3)}, "
              f"||slopes|| = {np.linalg.norm(w_r[1:]):.3f}")
    w_big = ridge_closed_form(X, y, lam=1e8)
    assert np.allclose(w_big[1:], 0, atol=1e-3)
    assert abs(w_big[0] - np.mean(y)) < 1e-3
    assert np.linalg.norm(ridge_closed_form(X, y, lam=10.0)[1:]) < np.linalg.norm(w_ols[1:])
    print("check passed: stronger regularisation shrinks the slopes toward 0, "
          "intercept stays near mean(y)")


if __name__ == "__main__":
    main()
