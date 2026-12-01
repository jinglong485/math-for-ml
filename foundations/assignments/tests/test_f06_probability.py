"""Tests for F06 -- Probability & Distributions (MML Ch. 6)."""
import numpy as np
import pytest

from foundations_assignments import f06_probability as f06
from _helpers import forbidden_usages, require_implemented


def test_no_forbidden_imports():
    require_implemented(f06)
    assert forbidden_usages(f06) == [], "forbidden imports/usages found"


def test_gaussian_pdf():
    assert f06.gaussian_pdf(0.0) == pytest.approx(1.0 / np.sqrt(2 * np.pi))
    assert f06.gaussian_pdf(1.0, mu=1.0, sigma=2.0) == pytest.approx(1.0 / (2 * np.sqrt(2 * np.pi)))
    assert f06.gaussian_pdf(0.0, mu=0.0, sigma=0.5) == pytest.approx(2.0 / np.sqrt(2 * np.pi))
    with pytest.raises(ValueError):
        f06.gaussian_pdf(0.0, sigma=0.0)
    with pytest.raises(ValueError):
        f06.gaussian_pdf(0.0, sigma=-1.0)


def test_gaussian_log_pdf():
    assert f06.gaussian_log_pdf(0.0, 0.0, 1.0) == pytest.approx(-0.5 * np.log(2 * np.pi))
    assert f06.gaussian_log_pdf(2.0, 0.0, 1.0) == pytest.approx(np.log(f06.gaussian_pdf(2.0)))
    with pytest.raises(ValueError):
        f06.gaussian_log_pdf(0.0, 0.0, -2.0)


def test_multivariate_gaussian_pdf():
    # standard 2-D Gaussian at the origin: 1 / (2 pi)
    assert f06.multivariate_gaussian_pdf([0.0, 0.0], [0.0, 0.0], np.eye(2)) == pytest.approx(1.0 / (2 * np.pi))
    # independent components factorise
    cov = np.diag([1.0, 4.0])
    got = f06.multivariate_gaussian_pdf([1.0, 2.0], [0.0, 0.0], cov)
    exp = f06.gaussian_pdf(1.0, 0.0, 1.0) * f06.gaussian_pdf(2.0, 0.0, 2.0)
    assert got == pytest.approx(exp, rel=1e-12)
    # correlated case, checked against the 1-D marginal-style closed form via det
    cov2 = np.array([[2.0, 0.5], [0.5, 1.0]])
    x = np.array([0.3, -0.4])
    det = 2.0 * 1.0 - 0.25
    inv = np.array([[1.0, -0.5], [-0.5, 2.0]]) / det
    exp2 = np.exp(-0.5 * x @ inv @ x) / (2 * np.pi * np.sqrt(det))
    assert f06.multivariate_gaussian_pdf(x, [0.0, 0.0], cov2) == pytest.approx(exp2, rel=1e-10)
    with pytest.raises(ValueError):
        f06.multivariate_gaussian_pdf([0.0, 0.0], [0.0, 0.0], np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError):
        f06.multivariate_gaussian_pdf([0.0], [0.0, 0.0], np.eye(2))


def test_sample_gaussian():
    s1 = f06.sample_gaussian(0.0, 1.0, 100, seed=42)
    s2 = f06.sample_gaussian(0.0, 1.0, 100, seed=42)
    assert s1.shape == (100,)
    assert np.array_equal(s1, s2)  # seeded reproducibility
    s3 = f06.sample_gaussian(0.0, 1.0, 100, seed=43)
    assert not np.array_equal(s1, s3)
    big = f06.sample_gaussian(5.0, 2.0, 20000, seed=0)
    assert abs(float(np.mean(big)) - 5.0) < 0.05
    assert abs(float(np.std(big)) - 2.0) < 0.05
    with pytest.raises(ValueError):
        f06.sample_gaussian(0.0, 0.0, 10)


def test_beta_posterior():
    assert f06.beta_posterior(1.0, 1.0, 7, 10) == (8.0, 4.0)
    assert f06.beta_posterior(2.0, 3.0, 0, 5) == (2.0, 8.0)
    # posterior mean = a / (a + b)
    a, b = f06.beta_posterior(1.0, 1.0, 7, 10)
    assert a / (a + b) == pytest.approx(8 / 12)
    with pytest.raises(ValueError):
        f06.beta_posterior(1.0, 1.0, 11, 10)
    with pytest.raises(ValueError):
        f06.beta_posterior(0.0, 1.0, 1, 2)


def test_log_sum_exp():
    assert f06.log_sum_exp([0.0, 0.0]) == pytest.approx(np.log(2.0))
    assert f06.log_sum_exp([1.0, 2.0, 3.0]) == pytest.approx(np.log(np.exp(1) + np.exp(2) + np.exp(3)))
    # no overflow for large values
    assert f06.log_sum_exp([1000.0, 1001.0]) == pytest.approx(1001.0 + np.log(1 + np.exp(-1)))
    assert f06.log_sum_exp([-1000.0, -999.0]) == pytest.approx(-999.0 + np.log(1 + np.exp(-1)))


def test_kl_gaussian_1d():
    assert f06.kl_gaussian_1d(0.0, 1.0, 0.0, 1.0) == pytest.approx(0.0)
    # KL(N(0,1) || N(0,2)) = log 2 + 1/8 - 1/2
    assert f06.kl_gaussian_1d(0.0, 1.0, 0.0, 2.0) == pytest.approx(np.log(2) + 1 / 8 - 0.5)
    assert f06.kl_gaussian_1d(1.0, 1.0, 0.0, 1.0) == pytest.approx(0.5)
    assert f06.kl_gaussian_1d(0.0, 1.0, 1.0, 1.0) >= 0.0
    with pytest.raises(ValueError):
        f06.kl_gaussian_1d(0.0, 0.0, 0.0, 1.0)


def test_empirical_mean_cov():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    mean, cov = f06.empirical_mean_cov(X)
    assert np.allclose(mean, [3.0, 4.0])
    assert np.allclose(cov, [[4.0, 4.0], [4.0, 4.0]])
    rng = np.random.default_rng(0)
    Y = rng.standard_normal((50, 3))
    m2, c2 = f06.empirical_mean_cov(Y)
    assert np.allclose(m2, np.mean(Y, axis=0))
    assert np.allclose(c2, np.cov(Y, rowvar=False))
    with pytest.raises(ValueError):
        f06.empirical_mean_cov(np.array([[1.0, 2.0]]))


def test_change_of_variables_logpdf():
    # Y = 2X: log p_Y = log p_X - log 2
    assert f06.change_of_variables_logpdf(-1.0, 0.5, 2.0, 3.0) == pytest.approx(-1.0 - np.log(2.0))
    # sign of a does not matter, only |a|; shift b does not matter
    assert f06.change_of_variables_logpdf(0.0, 1.0, -3.0, 100.0) == pytest.approx(-np.log(3.0))
    assert f06.change_of_variables_logpdf(2.0, 0.0, 1.0, 5.0) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        f06.change_of_variables_logpdf(0.0, 0.0, 0.0, 1.0)


def test_gaussian_pdf_integrates_to_one():
    xs = np.linspace(-6, 6, 1201)
    vals = np.array([f06.gaussian_pdf(float(x)) for x in xs])
    assert float(np.trapz(vals, xs)) == pytest.approx(1.0, abs=1e-4)


def test_multivariate_gaussian_pdf_1d_matches_univariate():
    for x in [-1.0, 0.0, 2.0]:
        assert f06.multivariate_gaussian_pdf([x], [0.0], np.array([[4.0]])) == pytest.approx(
            f06.gaussian_pdf(x, 0.0, 2.0), rel=1e-12)


def test_log_sum_exp_single_and_shift():
    assert f06.log_sum_exp([3.0]) == pytest.approx(3.0)
    a = np.array([1.0, 2.0, 3.0])
    assert f06.log_sum_exp(a + 10.0) == pytest.approx(f06.log_sum_exp(a) + 10.0)


def test_empirical_mean_cov_1d():
    mean, cov = f06.empirical_mean_cov(np.array([[1.0], [2.0], [3.0], [4.0]]))
    assert np.allclose(mean, [2.5])
    assert np.allclose(cov, [[5.0 / 3.0]])
