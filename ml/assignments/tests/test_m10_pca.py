"""Tests for M10 -- Principal Component Analysis (MML Chapter 10). Run: pytest tests/test_m10_pca.py"""
import numpy as np
import pytest

from ml_assignments import m10_pca as m10
from _helpers import forbidden_usages, require_implemented, rand, ref_eigh, ref_svd


def test_no_forbidden_imports():
    require_implemented(m10)
    assert forbidden_usages(m10) == []


def test_centre_data():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    Xc, mean = m10.centre_data(X)
    assert np.allclose(mean, [3.0, 4.0])
    assert np.allclose(Xc, [[-2, -2], [0, 0], [2, 2]])
    assert np.allclose(np.mean(Xc, axis=0), 0)


def test_covariance_matrix_unbiased():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 3))
    cov = m10.covariance_matrix(X)
    assert cov.shape == (3, 3)
    assert np.allclose(cov, np.cov(X, rowvar=False))
    assert np.allclose(cov, cov.T)
    # divided by n-1, not n
    Xc = X - np.mean(X, axis=0)
    assert np.allclose(cov, (Xc.T @ Xc) / 49)
    with pytest.raises(ValueError):
        m10.covariance_matrix(np.ones((1, 3)))


def test_pca_fit_matches_eigh():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((80, 4)) @ np.diag([3.0, 2.0, 1.0, 0.5])
    comps, ev, mean = m10.pca_fit(X, 3)
    assert comps.shape == (3, 4) and ev.shape == (3,) and mean.shape == (4,)
    vals, vecs = ref_eigh(m10.covariance_matrix(X))
    order = np.argsort(vals)[::-1]
    assert np.allclose(ev, vals[order][:3])
    # eigenvectors match up to sign
    assert np.allclose(np.abs(comps), np.abs(vecs[:, order].T[:3]))
    # descending order and orthonormal rows
    assert np.all(np.diff(ev) <= 1e-12)
    assert np.allclose(comps @ comps.T, np.eye(3))
    with pytest.raises(ValueError):
        m10.pca_fit(X, 5)
    with pytest.raises(ValueError):
        m10.pca_fit(X, 0)


def test_pca_fit_matches_svd():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((60, 5))
    comps, ev, mean = m10.pca_fit(X, 5)
    Xc = X - mean
    _, s, Vt = ref_svd(Xc, full_matrices=False)
    assert np.allclose(np.abs(comps), np.abs(Vt), atol=1e-8)
    assert np.allclose(ev, s ** 2 / 59)


def test_pca_transform_reconstruct_roundtrip():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((40, 4))
    comps, _, mean = m10.pca_fit(X, 4)
    Z = m10.pca_transform(X, comps, mean)
    assert Z.shape == (40, 4)
    X_hat = m10.pca_reconstruct(Z, comps, mean)
    assert np.allclose(X_hat, X, atol=1e-10)
    # transform then reconstruct with fewer components loses information
    comps2, _, _ = m10.pca_fit(X, 2)
    err = m10.reconstruction_error(X, m10.pca_reconstruct(m10.pca_transform(X, comps2, mean), comps2, mean))
    assert err > 0


def test_explained_variance_ratio():
    ev = np.array([6.0, 3.0, 1.0])
    ratios = m10.explained_variance_ratio(ev)
    assert np.allclose(ratios, [0.6, 0.3, 0.1])
    assert ratios.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        m10.explained_variance_ratio(np.zeros(3))


def test_reconstruction_error():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert m10.reconstruction_error(X, X) == pytest.approx(0.0)
    assert m10.reconstruction_error(X, X + 1.0) == pytest.approx(1.0)
    assert m10.reconstruction_error(X, np.zeros((2, 2))) == pytest.approx(7.5)


def test_pca_reconstruction_error_decreases_with_k():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((100, 5)) @ np.diag([4.0, 3.0, 2.0, 1.0, 0.5])
    _, _, mean = m10.pca_fit(X, 5)
    errors = []
    for k in range(1, 6):
        comps, _, _ = m10.pca_fit(X, k)
        errors.append(m10.reconstruction_error(X, m10.pca_reconstruct(m10.pca_transform(X, comps, mean), comps, mean)))
    assert all(errors[i] >= errors[i + 1] - 1e-12 for i in range(4))
    assert errors[-1] == pytest.approx(0.0, abs=1e-12)
    # first component captures most of the variance of this anisotropic data
    assert errors[0] < 0.6 * m10.reconstruction_error(X, np.tile(mean, (100, 1)))


def test_pca_dual_fit_matches_primal():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((6, 20))  # n < d
    comps_p, ev_p, _ = m10.pca_fit(X, 3)
    comps_d, ev_d, _ = m10.pca_dual_fit(X, 3)
    assert comps_d.shape == (3, 20)
    assert np.allclose(ev_d, ev_p)
    assert np.allclose(np.abs(comps_d), np.abs(comps_p), atol=1e-8)
    assert np.allclose(comps_d @ comps_d.T, np.eye(3), atol=1e-8)
    with pytest.raises(ValueError):
        m10.pca_dual_fit(X, 7)


def test_pca_dual_fit_reconstructs():
    rng = np.random.default_rng(6)
    X = rng.standard_normal((8, 30))
    comps, _, mean = m10.pca_dual_fit(X, 4)
    Z = m10.pca_transform(X, comps, mean)
    X_hat = m10.pca_reconstruct(Z, comps, mean)
    # 4 of 7 nonzero components: partial but real reconstruction
    err = m10.reconstruction_error(X, X_hat)
    assert 0 < err < m10.reconstruction_error(X, np.tile(mean, (8, 1)))


def test_choose_n_components():
    ev = np.array([5.0, 3.0, 1.5, 0.5])  # ratios 0.5, 0.3, 0.15, 0.05
    assert m10.choose_n_components(ev, threshold=0.5) == 1
    assert m10.choose_n_components(ev, threshold=0.8) == 2
    assert m10.choose_n_components(ev, threshold=0.95) == 3
    assert m10.choose_n_components(ev, threshold=1.0) == 4
    assert m10.choose_n_components(ev) == 3  # default threshold 0.95
    with pytest.raises(ValueError):
        m10.choose_n_components(ev, threshold=0.0)
    with pytest.raises(ValueError):
        m10.choose_n_components(ev, threshold=1.5)


def test_pca_first_component_maximises_variance():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((200, 3)) @ np.diag([5.0, 1.0, 1.0])
    comps, ev, mean = m10.pca_fit(X, 1)
    Z = m10.pca_transform(X, comps, mean)
    assert np.var(Z, ddof=1) == pytest.approx(ev[0], rel=1e-8)
    # no other unit direction captures more variance
    for v in [np.array([0.0, 1.0, 0.0]), np.array([1.0, 1.0, 1.0]) / np.sqrt(3)]:
        assert np.var((X - mean) @ v, ddof=1) <= ev[0] * (1 + 1e-8)
