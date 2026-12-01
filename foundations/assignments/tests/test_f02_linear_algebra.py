"""Tests for F02 -- Linear Algebra (MML Ch. 2). Run: pytest tests/test_f02_linear_algebra.py"""
import numpy as np
import pytest

from foundations_assignments import f02_linear_algebra as f02
from _helpers import (forbidden_usages, require_implemented, builtin_product_usages,
                      random_matrix, ref_matrix_rank, ref_solve, ref_inv, max_abs)


def test_no_forbidden_imports():
    require_implemented(f02)
    assert forbidden_usages(f02) == [], "forbidden imports/usages found"


@pytest.mark.parametrize("func", ["dot", "matmul"])
def test_no_builtin_products(func):
    require_implemented(getattr(f02, func))
    problems = builtin_product_usages(getattr(f02, func))
    assert problems == [], f"{func} must be written with loops, found: {problems}"


def test_dot():
    assert isinstance(f02.dot([1, 2, 2], [2, 0, 1]), float)
    assert f02.dot([1, 2, 2], [2, 0, 1]) == pytest.approx(4.0)
    rng = np.random.default_rng(0)
    u, v = rng.standard_normal(20), rng.standard_normal(20)
    assert f02.dot(u, v) == pytest.approx(float(np.sum(u * v)), rel=1e-12, abs=1e-12)
    with pytest.raises(ValueError):
        f02.dot([1, 2], [1, 2, 3])


def test_matmul():
    assert np.allclose(f02.matmul([[1, 2], [0, 1]], [[3, 1], [1, 0]]), [[5, 1], [1, 0]])
    A, B = random_matrix(3, 4, seed=1), random_matrix(4, 2, seed=2)
    assert np.allclose(f02.matmul(A, B), np.matmul(A, B), atol=1e-12)
    with pytest.raises(ValueError):
        f02.matmul(np.ones((2, 3)), np.ones((2, 3)))


def test_solve_linear_system():
    A = np.array([[2.0, 1.0], [1.0, 3.0]])
    b = np.array([5.0, 10.0])
    assert np.allclose(f02.solve_linear_system(A, b), ref_solve(A, b))
    rng = np.random.default_rng(3)
    A2 = rng.standard_normal((5, 5)) + 5 * np.eye(5)
    b2 = rng.standard_normal(5)
    assert np.allclose(f02.solve_linear_system(A2, b2), ref_solve(A2, b2), atol=1e-10)
    # needs pivoting: tiny leading entry
    A3 = np.array([[1e-14, 1.0], [1.0, 1.0]])
    assert np.allclose(f02.solve_linear_system(A3, [1.0, 2.0]), ref_solve(A3, [1.0, 2.0]), atol=1e-8)
    with pytest.raises(ValueError):
        f02.solve_linear_system(np.array([[1.0, 2.0], [2.0, 4.0]]), [1.0, 2.0])
    with pytest.raises(ValueError):
        f02.solve_linear_system(np.eye(2), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        f02.solve_linear_system(np.ones((2, 3)), [1.0, 2.0])


def test_matrix_inverse():
    A = np.array([[4.0, 7.0], [2.0, 6.0]])
    assert np.allclose(f02.matrix_inverse(A), ref_inv(A))
    assert np.allclose(f02.matrix_inverse(A) @ A, np.eye(2), atol=1e-12)
    rng = np.random.default_rng(4)
    A2 = rng.standard_normal((4, 4)) + 4 * np.eye(4)
    assert np.allclose(f02.matrix_inverse(A2) @ A2, np.eye(4), atol=1e-10)
    with pytest.raises(ValueError):
        f02.matrix_inverse(np.array([[1.0, 2.0], [2.0, 4.0]]))


@pytest.mark.parametrize("A, r", [
    ([[1, 2, 3], [2, 4, 7], [3, 6, 10]], 2),
    (np.eye(4), 4),
    (np.zeros((3, 5)), 0),
])
def test_matrix_rank(A, r):
    assert f02.matrix_rank(A) == r
    assert f02.matrix_rank(A) == ref_matrix_rank(np.array(A, dtype=float))


def test_column_space_basis():
    A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 7.0], [3.0, 6.0, 10.0]])
    B = f02.column_space_basis(A)
    assert B.shape == (3, 2)
    assert np.allclose(B, A[:, [0, 2]])
    assert f02.column_space_basis(np.eye(3)).shape == (3, 3)


def test_null_space_basis():
    A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 7.0], [3.0, 6.0, 10.0]])
    N = f02.null_space_basis(A)
    assert N.shape == (3, 1)
    assert np.allclose(A @ N, 0.0, atol=1e-12)
    assert np.allclose(f02.null_space_basis(np.eye(3)), np.zeros((3, 0)))
    assert f02.null_space_basis(np.zeros((2, 3))).shape == (3, 3)


def test_is_in_span():
    vecs = [[1.0, 0.0], [0.0, 1.0]]
    assert f02.is_in_span([3.0, -2.0], vecs)
    assert not f02.is_in_span([1.0, 1.0], [[1.0, 0.0]])
    assert f02.is_in_span([0.0, 0.0], [])
    assert not f02.is_in_span([1.0, 0.0], [])


def test_coordinates_in_basis():
    basis = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.allclose(f02.coordinates_in_basis([3.0, 2.0], basis), [1.0, 2.0])
    rng = np.random.default_rng(5)
    B = rng.standard_normal((3, 3)) + 3 * np.eye(3)
    v = rng.standard_normal(3)
    c = f02.coordinates_in_basis(v, B)
    assert np.allclose(B @ c, v)
    with pytest.raises(ValueError):
        f02.coordinates_in_basis([1.0, 2.0], np.array([[1.0, 2.0], [2.0, 4.0]]))
    with pytest.raises(ValueError):
        f02.coordinates_in_basis([1.0, 2.0], np.ones((2, 3)))


def test_is_affine_independent():
    assert f02.is_affine_independent([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert not f02.is_affine_independent([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    assert not f02.is_affine_independent([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [0.0, 1.0]])
    assert f02.is_affine_independent([[1.0, 2.0]])
    assert f02.is_affine_independent([[0.0, 0.0], [1.0, 0.0]])
