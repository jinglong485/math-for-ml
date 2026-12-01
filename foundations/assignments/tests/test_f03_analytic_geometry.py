"""Tests for F03 -- Analytic Geometry (MML Ch. 3)."""
import numpy as np
import pytest

from foundations_assignments import f03_analytic_geometry as f03
from _helpers import (forbidden_usages, require_implemented, random_matrix,
                      ref_norm, assert_orthonormal_columns, max_abs)


def test_no_forbidden_imports():
    require_implemented(f03)
    assert forbidden_usages(f03) == [], "forbidden imports/usages found"


def test_vector_norm():
    assert f03.vector_norm([3, -4, 0], 1) == pytest.approx(7.0)
    assert f03.vector_norm([3, -4, 0], 2) == pytest.approx(5.0)
    assert f03.vector_norm([3, -4, 0], np.inf) == pytest.approx(4.0)
    assert f03.vector_norm([1, 2, 2]) == pytest.approx(3.0)
    assert f03.vector_norm([3e200, 4e200]) == pytest.approx(5e200, rel=1e-12)
    assert f03.vector_norm([3e-200, 4e-200]) == pytest.approx(5e-200, rel=1e-12)
    assert f03.vector_norm(np.zeros(4)) == 0.0
    with pytest.raises(ValueError):
        f03.vector_norm([1, 2], p=3)


def test_inner_product():
    assert f03.inner_product([1, 2, 3], [4, 5, 6]) == pytest.approx(32.0)
    rng = np.random.default_rng(0)
    u, v = rng.standard_normal(10), rng.standard_normal(10)
    assert f03.inner_product(u, v) == pytest.approx(float(u @ v))
    with pytest.raises(ValueError):
        f03.inner_product([1, 2], [1])


def test_distance():
    assert f03.distance([0, 0], [3, 4]) == pytest.approx(5.0)
    assert f03.distance([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        f03.distance([1], [1, 2])


@pytest.mark.parametrize("u, v, deg", [([1, 0], [0, 1], 90.0), ([1, 0], [1, 0], 0.0), ([1, 0], [-1, 0], 180.0)])
def test_angle_between(u, v, deg):
    assert np.degrees(f03.angle_between(u, v)) == pytest.approx(deg)
    x = np.array([0.1, 0.2, 0.3])
    assert not np.isnan(f03.angle_between(x, 1e5 * x))
    assert f03.angle_between(x, 3 * x) == pytest.approx(0.0, abs=1e-7)
    with pytest.raises(ValueError):
        f03.angle_between([0, 0], [1, 1])


def test_gram_schmidt_textbook():
    Q = f03.gram_schmidt(np.array([[1.0, 1.0], [0.0, 1.0]]))
    assert Q.shape == (2, 2)
    assert_orthonormal_columns(Q)
    assert np.allclose(Q[:, 0], [1.0, 0.0])
    assert np.allclose(np.abs(Q[:, 1]), [0.0, 1.0])
    with pytest.raises(ValueError):
        f03.gram_schmidt(np.array([[1.0, 2.0], [2.0, 4.0]]))


def test_gram_schmidt_random():
    rng = np.random.default_rng(1)
    V = rng.standard_normal((6, 4))
    Q = f03.gram_schmidt(V)
    assert_orthonormal_columns(Q, tol=1e-10)
    # same span: each original column is a combination of Q columns
    assert max_abs(V - Q @ (Q.T @ V)) < 1e-10


def test_project_onto_subspace():
    p = f03.project_onto_subspace([1, 1, 1], np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]))
    assert np.allclose(p, [1.0, 1.0, 0.0])
    # projection onto a line through (1,2,2): 5/9 * (1,2,2)
    p2 = f03.project_onto_subspace([1, 1, 1], [[1.0, 2.0, 2.0]])
    assert np.allclose(p2, np.array([1, 2, 2]) * 5 / 9)
    assert np.allclose(f03.project_onto_subspace([1, 2], np.zeros((2, 1))), [0.0, 0.0])


def test_orthogonal_complement_basis():
    A = np.array([[1.0, 0.0, 0.0]])
    B = f03.orthogonal_complement_basis(A)
    assert B.shape == (3, 2)
    assert np.allclose(A @ B, 0.0, atol=1e-12)
    # null space of a full-rank square matrix is trivial
    assert f03.orthogonal_complement_basis(np.eye(3)).shape == (3, 0)
    A2 = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 7.0]])
    B2 = f03.orthogonal_complement_basis(A2)
    assert B2.shape == (3, 1)
    assert np.allclose(A2 @ B2, 0.0, atol=1e-12)


def test_rotation_matrix_2d():
    R = f03.rotation_matrix_2d(np.pi / 2)
    assert np.allclose(R, [[0, -1], [1, 0]], atol=1e-12)
    assert np.allclose(R @ [1.0, 0.0], [0.0, 1.0], atol=1e-12)
    R0 = f03.rotation_matrix_2d(0.0)
    assert np.allclose(R0, np.eye(2))
    assert np.allclose(R.T @ R, np.eye(2), atol=1e-12)


def test_rotation_matrix_3d():
    R = f03.rotation_matrix_3d([0, 0, 1], np.pi / 2)
    assert np.allclose(R @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    # rotation about x-axis leaves x fixed
    Rx = f03.rotation_matrix_3d([2, 0, 0], 0.7)
    assert np.allclose(Rx @ [5.0, 0.0, 0.0], [5.0, 0.0, 0.0], atol=1e-12)
    with pytest.raises(ValueError):
        f03.rotation_matrix_3d([0, 0, 0], 1.0)


def test_gram_schmidt_single_vector():
    Q = f03.gram_schmidt([[3.0, 4.0]])
    assert Q.shape == (2, 1)
    assert np.allclose(Q[:, 0], [0.6, 0.8])
    assert np.allclose(f03.gram_schmidt(np.eye(3)), np.eye(3))


def test_project_zero_and_orthogonal():
    assert np.allclose(f03.project_onto_subspace([0, 0, 0], np.eye(3)), [0, 0, 0])
    # projecting a vector already in the subspace returns it
    v = np.array([1.0, 2.0, 0.0])
    assert np.allclose(f03.project_onto_subspace(v, np.eye(3)[:, :2]), v)
    # projecting onto the orthogonal complement direction gives zero
    assert np.allclose(f03.project_onto_subspace([0.0, 0.0, 5.0], np.eye(3)[:, :2]), [0, 0, 0])
