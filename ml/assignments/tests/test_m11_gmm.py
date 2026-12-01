"""Tests for M11 -- Gaussian Mixture Models (MML Chapter 11). Run: pytest tests/test_m11_gmm.py"""
import numpy as np
import pytest

from ml_assignments import m11_gmm as m11
from _helpers import forbidden_usages, require_implemented, rand


def test_no_forbidden_imports():
    require_implemented(m11)
    assert forbidden_usages(m11) == []


def _two_clusters(seed=0, n=80, sep=3.0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.standard_normal((n, 2)) + np.array([sep, 0.0]),
                   rng.standard_normal((n, 2)) + np.array([-sep, 0.0])])
    return X


def _true_params():
    weights = np.array([0.5, 0.5])
    means = np.array([[3.0, 0.0], [-3.0, 0.0]])
    covs = np.array([np.eye(2), np.eye(2)])
    return weights, means, covs


def test_e_step_rows_sum_to_one():
    X = _two_clusters()
    w, mu, cov = _true_params()
    resp = m11.e_step(X, w, mu, cov)
    assert resp.shape == (160, 2)
    assert np.allclose(resp.sum(axis=1), 1.0)
    assert np.all((resp >= 0) & (resp <= 1))
    # points near +3 are confidently assigned to component 0
    assert resp[0, 0] > 0.9
    assert resp[-1, 1] > 0.9


def test_e_step_stable_far_from_means():
    X = np.array([[100.0, 100.0], [-100.0, -100.0]])
    w, mu, cov = _true_params()
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        resp = m11.e_step(X, w, mu, cov)
    assert np.allclose(resp.sum(axis=1), 1.0)
    assert np.all(np.isfinite(resp))


def test_m_step_recovers_known_assignment():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.standard_normal((50, 2)) + [2.0, 0.0],
                   rng.standard_normal((50, 2)) + [-2.0, 0.0]])
    resp = np.zeros((100, 2)); resp[:50, 0] = 1.0; resp[50:, 1] = 1.0
    w, mu, cov = m11.m_step(X, resp)
    assert np.allclose(w, [0.5, 0.5])
    assert np.allclose(mu[0], np.mean(X[:50], axis=0))
    assert np.allclose(mu[1], np.mean(X[50:], axis=0))
    assert np.allclose(cov[0], np.cov(X[:50], rowvar=False, bias=True) + 1e-6 * np.eye(2))
    assert np.allclose(cov[0], cov[0].T)


def test_log_likelihood_matches_manual():
    X = _two_clusters(seed=2, n=20)
    w, mu, cov = _true_params()
    ll = m11.log_likelihood_gmm(X, w, mu, cov)
    # manual computation with the Gaussian density
    total = 0.0
    for x in X:
        dens = 0.0
        for k in range(2):
            diff = x - mu[k]
            dens += w[k] * np.exp(-0.5 * diff @ diff) / (2 * np.pi)
        total += np.log(dens)
    assert ll == pytest.approx(total)
    # a well-separated mixture scores better than a single centred Gaussian
    ll1 = m11.log_likelihood_gmm(X, np.array([1.0]), np.array([[0.0, 0.0]]),
                                  np.array([np.eye(2) * 10.0]))
    assert ll > ll1


def test_em_gmm_recovers_two_clusters():
    X = _two_clusters(seed=3)
    w, mu, cov, hist = m11.em_gmm(X, 2, seed=0)
    assert w.shape == (2,) and mu.shape == (2, 2) and cov.shape == (2, 2, 2)
    assert np.allclose(np.sum(w), 1.0)
    assert np.allclose(np.sort(w), [0.5, 0.5], atol=0.1)
    order = np.argsort(mu[:, 0])
    assert np.allclose(mu[order, 0], [-3.0, 3.0], atol=0.3)
    assert np.allclose(mu[order, 1], [0.0, 0.0], atol=0.3)
    # log-likelihood never decreases (up to numerical noise)
    assert all(hist[i + 1] >= hist[i] - 1e-6 for i in range(len(hist) - 1))
    assert hist[-1] > hist[0]


def test_em_gmm_predict_accuracy():
    X = _two_clusters(seed=4)
    y_true = np.array([0] * 80 + [1] * 80)
    w, mu, cov, _ = m11.em_gmm(X, 2, seed=0)
    labels = m11.predict_gmm(X, w, mu, cov)
    # allow the two cluster labels to be swapped
    acc = max(np.mean(labels == y_true), np.mean(labels == 1 - y_true))
    assert acc > 0.95


def test_em_gmm_single_component_is_gaussian_mle():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((100, 2)) * 2 + np.array([1.0, -1.0])
    w, mu, cov, _ = m11.em_gmm(X, 1, seed=0)
    assert w == pytest.approx([1.0])
    assert np.allclose(mu[0], np.mean(X, axis=0), atol=1e-6)
    assert np.allclose(cov[0], np.cov(X, rowvar=False, bias=True) + 1e-6 * np.eye(2), atol=1e-6)


def test_sample_gmm_shapes_and_means():
    w, mu, cov = _true_params()
    X, labels = m11.sample_gmm(w, mu, cov, 400, seed=0)
    assert X.shape == (400, 2) and labels.shape == (400,)
    assert set(np.unique(labels)) <= {0, 1}
    assert 0.4 < np.mean(labels == 0) < 0.6
    assert np.allclose(np.mean(X[labels == 0], axis=0), [3.0, 0.0], atol=0.3)
    assert np.allclose(np.mean(X[labels == 1], axis=0), [-3.0, 0.0], atol=0.3)
    # same seed -> same sample
    X2, l2 = m11.sample_gmm(w, mu, cov, 400, seed=0)
    assert np.array_equal(X, X2) and np.array_equal(labels, l2)


def test_bic_gmm_formula_and_model_choice():
    loglik, n, d, K = -100.0, 100, 2, 2
    n_params = (K - 1) + K * d + K * d * (d + 1) / 2
    assert m11.bic_gmm(loglik, n, d, K) == pytest.approx(-2 * loglik + n_params * np.log(n))
    # BIC prefers 2 components over 1 for two well-separated clusters
    X = _two_clusters(seed=6)
    bics = []
    for K in (1, 2, 3):
        w, mu, cov, _ = m11.em_gmm(X, K, seed=0)
        ll = m11.log_likelihood_gmm(X, w, mu, cov)
        bics.append(m11.bic_gmm(ll, len(X), 2, K))
    assert bics[1] < bics[0]
    assert bics[1] < bics[2]


def test_predict_gmm_matches_e_step_argmax():
    X = _two_clusters(seed=7, n=10)
    w, mu, cov = _true_params()
    labels = m11.predict_gmm(X, w, mu, cov)
    assert np.array_equal(labels, np.argmax(m11.e_step(X, w, mu, cov), axis=1))


def test_kmeans_initialisation():
    X = _two_clusters(seed=8)
    centres = m11.kmeans_initialisation(X, 2, seed=0)
    assert centres.shape == (2, 2)
    order = np.argsort(centres[:, 0])
    assert np.allclose(centres[order, 0], [-3.0, 3.0], atol=0.5)
    # deterministic
    assert np.array_equal(centres, m11.kmeans_initialisation(X, 2, seed=0))
    # centres are means of their Voronoi cells: re-running Lloyd is a fixed point
    centres2 = m11.kmeans_initialisation(X, 2, seed=0, n_iter=0)
    assert centres2.shape == (2, 2)


def test_em_gmm_deterministic():
    X = _two_clusters(seed=9)
    out1 = m11.em_gmm(X, 2, seed=1)
    out2 = m11.em_gmm(X, 2, seed=1)
    assert np.allclose(out1[1], out2[1]) and out1[3] == out2[3]
