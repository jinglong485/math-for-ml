"""Tests for M09 -- Linear Regression (MML Chapter 9). Run: pytest tests/test_m09_linear_regression.py"""
import numpy as np
import pytest

from ml_assignments import m09_linear_regression as m09
from _helpers import forbidden_usages, require_implemented, rand, ref_lstsq, spd


def test_no_forbidden_imports():
    require_implemented(m09)
    assert forbidden_usages(m09) == []


def _data(seed=0, n=60, d=3, noise=0.05):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    w_true = np.concatenate([[1.5], rng.standard_normal(d)])
    y = X @ w_true[1:] + w_true[0] + noise * rng.standard_normal(n)
    return X, y, w_true


def test_design_matrix():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    Phi = m09.design_matrix(X)
    assert Phi.shape == (2, 3)
    assert np.allclose(Phi, [[1, 1, 2], [1, 3, 4]])
    assert np.allclose(m09.design_matrix(X, add_intercept=False), X)
    assert m09.design_matrix(np.array([1.0, 2.0, 3.0])).shape == (3, 2)


def test_ols_closed_form_recovers_weights():
    X, y, w_true = _data()
    w = m09.ols_closed_form(X, y)
    assert w.shape == (4,)
    assert np.allclose(w, w_true, atol=0.05)
    # agrees with a direct lstsq on the design matrix
    Phi = m09.design_matrix(X)
    w_ref, *_ = ref_lstsq(Phi, y, rcond=None)
    assert np.allclose(w, w_ref)


def test_ols_exact_noiseless():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((20, 2))
    w_true = np.array([2.0, -1.0, 3.0])
    y = X @ w_true[1:] + w_true[0]
    assert np.allclose(m09.ols_closed_form(X, y), w_true, atol=1e-10)


def test_ridge_shrinks_slopes_not_intercept():
    X, y, _ = _data(seed=2, noise=0.1)
    w_ols = m09.ols_closed_form(X, y)
    w_ridge = m09.ridge_closed_form(X, y, lam=10.0)
    assert np.linalg.norm(w_ridge[1:]) < np.linalg.norm(w_ols[1:])
    # lam = 0 is OLS
    assert np.allclose(m09.ridge_closed_form(X, y, lam=0.0), w_ols)
    # huge lam kills the slopes but leaves the intercept near mean(y)
    w_big = m09.ridge_closed_form(X, y, lam=1e8)
    assert np.allclose(w_big[1:], 0, atol=1e-3)
    assert w_big[0] == pytest.approx(np.mean(y), abs=1e-3)
    with pytest.raises(ValueError):
        m09.ridge_closed_form(X, y, lam=-1.0)


def test_ridge_matches_normal_equations():
    X, y, _ = _data(seed=3)
    lam = 2.5
    Phi = m09.design_matrix(X)
    P = np.eye(Phi.shape[1]); P[0, 0] = 0.0
    w_ref = np.linalg.solve(Phi.T @ Phi + lam * P, Phi.T @ y)
    assert np.allclose(m09.ridge_closed_form(X, y, lam=lam), w_ref)


def test_predict_linear_and_rss():
    X, y, w_true = _data(seed=4)
    w = m09.ols_closed_form(X, y)
    y_hat = m09.predict_linear(X, w)
    assert y_hat.shape == (60,)
    assert np.allclose(y_hat, m09.design_matrix(X) @ w)
    rss = m09.residual_sum_of_squares(X, y, w)
    assert rss == pytest.approx(float(np.sum((y - y_hat) ** 2)))
    assert rss < m09.residual_sum_of_squares(X, y, w_true + np.array([0.0, 1.0, 0.0, 0.0]))


def test_bayesian_posterior_matches_formula():
    X, y, _ = _data(seed=5, n=40, d=2)
    d = 3
    prior_mean = np.zeros(d)
    prior_cov = spd(d, seed=6)
    noise_var = 0.25
    post_mean, post_cov = m09.bayesian_linear_regression_posterior(X, y, prior_mean, prior_cov, noise_var)
    Phi = m09.design_matrix(X)
    prec = np.linalg.inv(prior_cov)
    cov_ref = np.linalg.inv(prec + Phi.T @ Phi / noise_var)
    mean_ref = cov_ref @ (prec @ prior_mean + Phi.T @ y / noise_var)
    assert np.allclose(post_cov, cov_ref)
    assert np.allclose(post_mean, mean_ref)
    assert np.allclose(post_cov, post_cov.T)
    assert np.all(np.linalg.eigvalsh(post_cov) > 0)
    with pytest.raises(ValueError):
        m09.bayesian_linear_regression_posterior(X, y, prior_mean, prior_cov, 0.0)


def test_bayesian_posterior_shrinks_to_ols_with_weak_prior():
    X, y, w_true = _data(seed=6, n=200, d=2, noise=0.1)
    post_mean, _ = m09.bayesian_linear_regression_posterior(
        X, y, np.zeros(3), 1e6 * np.eye(3), 0.01)
    assert np.allclose(post_mean, m09.ols_closed_form(X, y), atol=1e-4)
    assert np.allclose(post_mean, w_true, atol=0.05)


def test_bayesian_predictive():
    X, y, _ = _data(seed=7, n=40, d=2)
    post_mean, post_cov = m09.bayesian_linear_regression_posterior(
        X, y, np.zeros(3), np.eye(3), 0.25)
    X_new = rand(5, 2, seed=8)
    mean, var = m09.bayesian_predictive(X_new, post_mean, post_cov, 0.25)
    assert mean.shape == (5,) and var.shape == (5,)
    Phi = m09.design_matrix(X_new)
    assert np.allclose(mean, Phi @ post_mean)
    assert np.allclose(var, 0.25 + np.sum((Phi @ post_cov) * Phi, axis=1))
    assert np.all(var > 0.25)  # parameter uncertainty adds variance
    # variance grows away from the training data
    far = np.array([[100.0, 100.0]])
    _, var_far = m09.bayesian_predictive(far, post_mean, post_cov, 0.25)
    assert var_far[0] > var.max()


def test_mle_as_projection():
    X, y, _ = _data(seed=9)
    y_hat = m09.mle_as_projection(X, y)
    assert y_hat.shape == (60,)
    assert np.allclose(y_hat, m09.predict_linear(X, m09.ols_closed_form(X, y)))
    # fitted values lie in the column space: residual is orthogonal to Phi
    Phi = m09.design_matrix(X)
    assert np.allclose(Phi.T @ (y - y_hat), 0, atol=1e-8)
    # projecting twice is the same projection
    assert np.allclose(m09.mle_as_projection(X, y_hat), y_hat)


def test_r_squared():
    X, y, _ = _data(seed=10)
    w = m09.ols_closed_form(X, y)
    r2 = m09.r_squared(X, y, w)
    rss = m09.residual_sum_of_squares(X, y, w)
    tss = float(np.sum((y - np.mean(y)) ** 2))
    assert r2 == pytest.approx(1 - rss / tss)
    assert 0.9 < r2 <= 1.0  # strong signal, low noise
    # a bad model has a much lower R^2
    assert m09.r_squared(X, y, np.zeros(4)) < r2
    # constant target gives 0.0, not NaN
    assert m09.r_squared(X, np.ones(60), w) == pytest.approx(0.0)


def test_ols_gradient_is_zero_at_solution():
    # OLS is the minimiser: the normal-equation residual Phi^T (y - Phi w) vanishes.
    X, y, _ = _data(seed=11)
    w = m09.ols_closed_form(X, y)
    Phi = m09.design_matrix(X)
    assert np.allclose(Phi.T @ (y - Phi @ w), 0, atol=1e-8)


def test_predict_linear_single_feature_shape():
    X = np.array([[1.0], [2.0], [3.0]])
    w = np.array([0.5, 2.0])
    assert np.allclose(m09.predict_linear(X, w), [2.5, 4.5, 6.5])
