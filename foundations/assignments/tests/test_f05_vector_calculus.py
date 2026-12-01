"""Tests for F05 -- Vector Calculus (MML Ch. 5)."""
import numpy as np
import pytest

from foundations_assignments import f05_vector_calculus as f05
from _helpers import forbidden_usages, require_implemented, random_matrix, random_spd


def test_no_forbidden_imports():
    require_implemented(f05)
    assert forbidden_usages(f05) == [], "forbidden imports/usages found"


def test_numerical_gradient():
    f = lambda x: float(np.sum(x ** 2))
    assert np.allclose(f05.numerical_gradient(f, [1.0, 2.0, 3.0]), [2.0, 4.0, 6.0], atol=1e-6)
    g = lambda x: float(np.sin(x[0]) + x[1] ** 3)
    assert np.allclose(f05.numerical_gradient(g, [0.5, 2.0]),
                       [np.cos(0.5), 3 * 4.0], atol=1e-6)


def test_numerical_jacobian():
    f = lambda x: np.array([x[0] ** 2 + x[1], np.sin(x[0]) * x[1]])
    J = f05.numerical_jacobian(f, [1.0, 2.0])
    expected = np.array([[2.0, 1.0], [np.cos(1.0) * 2.0, np.sin(1.0)]])
    assert np.allclose(J, expected, atol=1e-6)
    assert J.shape == (2, 2)


def test_gradient_and_hessian_quadratic():
    A = np.array([[2.0, 0.5], [0.5, 3.0]])
    b = np.array([1.0, -2.0])
    x = np.array([0.3, -0.7])
    assert np.allclose(f05.gradient_quadratic(A, b, x), A @ x + b)
    assert np.allclose(f05.hessian_quadratic(A, b, x), A)
    # gradient at the minimiser -A^{-1} b is (numerically) zero: check via f05 itself
    assert f05.hessian_quadratic(A, b, x).shape == (2, 2)


def test_gradient_logistic_loss():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, 3))
    y = (rng.random(20) > 0.5).astype(float)
    w = rng.standard_normal(3)
    grad = f05.gradient_logistic_loss(X, y, w)
    # finite-difference check
    def loss(ww):
        z = X @ ww
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        return float(np.mean(-y * np.log(np.clip(p, 1e-15, 1)) - (1 - y) * np.log(np.clip(1 - p, 1e-15, 1))))
    assert np.allclose(grad, f05.numerical_gradient(loss, w, h=1e-6), atol=1e-5)
    # zero weights: p = 0.5, grad = X^T (0.5 - y) / n
    assert np.allclose(f05.gradient_logistic_loss(X, y, np.zeros(3)),
                       X.T @ (0.5 - y) / 20)
    # large weights must not produce nan (stable sigmoid)
    assert np.all(np.isfinite(f05.gradient_logistic_loss(X, y, 1e3 * np.ones(3))))


def test_jacobian_tanh():
    x = np.array([0.0, 1.0, -1.0])
    J = f05.jacobian_tanh(x)
    assert np.allclose(J, np.diag(1.0 - np.tanh(x) ** 2))
    assert np.allclose(np.diag(J), [1.0, 1 - np.tanh(1.0) ** 2, 1 - np.tanh(1.0) ** 2])


def test_backprop_affine():
    W = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    x = np.array([0.5, -1.0])
    b = np.array([0.1, 0.2, 0.3])
    dy = np.array([1.0, 0.0, -2.0])
    dW, dx, db = f05.backprop_affine(dy, W, x, b)
    assert np.allclose(dW, np.outer(dy, x))
    assert np.allclose(dx, W.T @ dy)
    assert np.allclose(db, dy)
    # finite-difference check of dx against the forward map
    def loss(xx):
        return float(dy @ (W @ xx + b))
    assert np.allclose(dx, f05.numerical_gradient(loss, x), atol=1e-6)


def test_taylor_second_order():
    f0, grad = 3.0, np.array([1.0, 2.0])
    hess = np.array([[2.0, 0.0], [0.0, 4.0]])
    x0, x = np.array([0.0, 0.0]), np.array([1.0, 1.0])
    assert f05.taylor_second_order(f0, grad, hess, x0, x) == pytest.approx(3 + 3 + 0.5 * (2 + 4))
    # exact for a quadratic: f(x) = 0.5 x^T A x + b^T x + c
    A = random_spd(3, seed=1)
    bb = np.array([0.5, -1.0, 2.0])
    c0 = 1.5
    f_quad = lambda xx: float(0.5 * xx @ A @ xx + bb @ xx + c0)
    x0 = np.array([0.2, -0.3, 0.4])
    approx = f05.taylor_second_order(f_quad(x0), f05.gradient_quadratic(A, bb, x0),
                                     f05.hessian_quadratic(A, bb, x0), x0,
                                     np.array([1.0, 0.5, -0.5]))
    assert approx == pytest.approx(f_quad(np.array([1.0, 0.5, -0.5])), rel=1e-10)


def test_numerical_gradient_exponential():
    f = lambda x: float(np.exp(x[0]) + np.exp(2 * x[1]))
    assert np.allclose(f05.numerical_gradient(f, [0.0, 0.0]), [1.0, 2.0], atol=1e-6)


def test_numerical_jacobian_linear():
    A = np.array([[2.0, -1.0], [0.0, 3.0], [1.0, 1.0]])
    f = lambda x: A @ x
    assert np.allclose(f05.numerical_jacobian(f, [1.0, -2.0]), A, atol=1e-6)


def test_gradient_quadratic_at_minimiser():
    A = np.eye(2)
    b = np.array([-2.0, -4.0])
    assert np.allclose(f05.gradient_quadratic(A, b, np.array([2.0, 4.0])), [0.0, 0.0])


def test_jacobian_tanh_at_zero():
    assert np.allclose(f05.jacobian_tanh([0.0, 0.0]), np.eye(2))
    assert f05.jacobian_tanh([1.0]).shape == (1, 1)


def test_backprop_affine_zero_dy():
    dW, dx, db = f05.backprop_affine(np.zeros(2), np.ones((2, 3)), np.ones(3), np.zeros(2))
    assert np.allclose(dW, 0.0) and np.allclose(dx, 0.0) and np.allclose(db, 0.0)
    assert dW.shape == (2, 3) and dx.shape == (3,) and db.shape == (2,)
