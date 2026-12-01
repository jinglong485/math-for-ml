"""Tests for M08 -- When Models Meet Data (MML Chapter 8). Run: pytest tests/test_m08_models_data.py"""
import numpy as np
import pytest

from ml_assignments import m08_models_data as m08
from _helpers import forbidden_usages, require_implemented, rand, ref_lstsq


def test_no_forbidden_imports():
    require_implemented(m08)
    assert forbidden_usages(m08) == []


def test_mean_squared_error():
    assert m08.mean_squared_error(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(0.0)
    assert m08.mean_squared_error(np.array([0.0, 0.0]), np.array([1.0, -1.0])) == pytest.approx(1.0)
    y, p = rand(20, seed=1), rand(20, seed=2)
    assert m08.mean_squared_error(y, p) == pytest.approx(float(np.mean((y - p) ** 2)))


def test_empirical_risk_regression():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 3))
    w_true = np.array([1.0, -2.0, 0.5])
    y = X @ w_true + 0.1 * rng.standard_normal(30)
    assert m08.empirical_risk_regression(X, y, w_true) == pytest.approx(float(np.mean((y - X @ w_true) ** 2)))
    assert m08.empirical_risk_regression(X, y, np.zeros(3)) > m08.empirical_risk_regression(X, y, w_true)


def test_mle_bernoulli():
    assert m08.mle_bernoulli(np.array([1, 0, 1, 1, 0])) == pytest.approx(0.6)
    assert m08.mle_bernoulli(np.zeros(5)) == pytest.approx(0.0)
    assert m08.mle_bernoulli(np.ones(4)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        m08.mle_bernoulli(np.array([]))
    with pytest.raises(ValueError):
        m08.mle_bernoulli(np.array([0, 1, 2]))
    with pytest.raises(ValueError):
        m08.mle_bernoulli(np.array([0.5, 1]))


def test_mle_gaussian():
    data = np.array([1.0, 2.0, 3.0, 4.0])
    mu, var = m08.mle_gaussian(data)
    assert mu == pytest.approx(2.5)
    assert var == pytest.approx(1.25)  # divided by n, not n-1
    rng = np.random.default_rng(3)
    data = rng.standard_normal(500) * 2 + 5
    mu, var = m08.mle_gaussian(data)
    assert mu == pytest.approx(np.mean(data)) and var == pytest.approx(np.var(data))
    with pytest.raises(ValueError):
        m08.mle_gaussian(np.array([]))


def test_train_test_split_sizes_and_disjoint():
    X = rand(50, 3, seed=0)
    y = np.arange(50)
    Xtr, Xte, ytr, yte = m08.train_test_split(X, y, test_size=0.2, seed=1)
    assert Xtr.shape == (40, 3) and Xte.shape == (10, 3)
    assert len(ytr) == 40 and len(yte) == 10
    assert set(ytr.tolist()) | set(yte.tolist()) == set(range(50))
    assert set(ytr.tolist()) & set(yte.tolist()) == set()
    # same seed -> same split; different seed -> (almost surely) different split
    _, _, ytr2, _ = m08.train_test_split(X, y, test_size=0.2, seed=1)
    assert np.array_equal(ytr, ytr2)
    _, _, ytr3, _ = m08.train_test_split(X, y, test_size=0.2, seed=2)
    assert not np.array_equal(ytr, ytr3)


def test_train_test_split_bad_size():
    X, y = rand(10, 2, seed=0), rand(10, seed=1)
    with pytest.raises(ValueError):
        m08.train_test_split(X, y, test_size=0.0)
    with pytest.raises(ValueError):
        m08.train_test_split(X, y, test_size=1.0)


def test_k_fold_indices_partition():
    folds = m08.k_fold_indices(10, 5, seed=0)
    assert len(folds) == 5
    all_test = np.concatenate([te for _, te in folds])
    assert sorted(all_test.tolist()) == list(range(10))
    for tr, te in folds:
        assert len(te) == 2 and len(tr) == 8
        assert set(tr.tolist()) & set(te.tolist()) == set()
        assert set(tr.tolist()) | set(te.tolist()) == set(range(10))


def test_k_fold_indices_uneven():
    folds = m08.k_fold_indices(11, 3, seed=4)
    sizes = sorted(len(te) for _, te in folds)
    assert sizes == [3, 4, 4]  # sizes differ by at most 1
    all_test = np.concatenate([te for _, te in folds])
    assert sorted(all_test.tolist()) == list(range(11))
    with pytest.raises(ValueError):
        m08.k_fold_indices(5, 1)
    with pytest.raises(ValueError):
        m08.k_fold_indices(5, 6)


def test_aic_bic():
    aic, bic = m08.aic_bic(-100.0, 3, 50)
    assert aic == pytest.approx(2 * 3 - 2 * (-100.0))
    assert bic == pytest.approx(3 * np.log(50) - 2 * (-100.0))
    # BIC penalises extra parameters more than AIC when log(n) > 2
    aic2, bic2 = m08.aic_bic(-100.0, 4, 50)
    assert bic2 - bic > aic2 - aic


def test_chain_joint_probability():
    assert m08.chain_joint_probability(0.6, [0.7, 0.2]) == pytest.approx(0.084)
    assert m08.chain_joint_probability(1.0, []) == pytest.approx(1.0)
    assert m08.chain_joint_probability(0.5, [0.5, 0.5, 0.5]) == pytest.approx(0.0625)
    with pytest.raises(ValueError):
        m08.chain_joint_probability(1.2, [0.5])
    with pytest.raises(ValueError):
        m08.chain_joint_probability(0.5, [-0.1])


def test_cross_val_mse_linear_recovers_signal():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 2))
    y = 1.0 + 2.0 * X[:, 0] - X[:, 1] + 0.1 * rng.standard_normal(100)
    mse = m08.cross_val_mse_linear(X, y, k=5, seed=0)
    assert mse == pytest.approx(0.01, abs=0.02)
    # pure noise target has much larger CV error than a real signal
    y_noise = rng.standard_normal(100)
    assert m08.cross_val_mse_linear(X, y_noise, k=5, seed=0) > 10 * mse


def test_cross_val_mse_linear_matches_manual_fold():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((40, 2))
    y = rng.standard_normal(40)
    folds = m08.k_fold_indices(40, 4, seed=7)
    Phi = np.column_stack([np.ones(40), X])
    mses = []
    for tr, te in folds:
        w, *_ = ref_lstsq(Phi[tr], y[tr], rcond=None)
        mses.append(float(np.mean((y[te] - Phi[te] @ w) ** 2)))
    assert m08.cross_val_mse_linear(X, y, k=4, seed=7) == pytest.approx(np.mean(mses))


def test_cross_val_mse_deterministic():
    rng = np.random.default_rng(2)
    X, y = rng.standard_normal((30, 2)), rng.standard_normal(30)
    assert m08.cross_val_mse_linear(X, y, seed=3) == m08.cross_val_mse_linear(X, y, seed=3)
    assert m08.cross_val_mse_linear(X, y, k=5, seed=3) == m08.cross_val_mse_linear(X, y, k=5, seed=3)
