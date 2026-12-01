"""
Assignment F03 -- Analytic Geometry (MML Chapter 3).

Rules: no numpy.linalg (or scipy). Implement norms, angles, projections
and rotations from scratch.
"""
import numpy as np


def vector_norm(x, p=2):
    """Return the p-norm ||x||_p of a vector.

    MML Sec. 3.1 (norms): ||x||_1 = sum |x_i|, ||x||_2 = sqrt(sum x_i^2),
    ||x||_inf = max |x_i|. The 2-norm is computed stably (scaled by max|x|).

    Args:
        x: 1-D array-like. p: 1, 2, or np.inf.
    Returns:
        float: the p-norm.
    Raises:
        ValueError: if p is not 1, 2, or np.inf.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def inner_product(u, v):
    """Return the inner product <u, v> = sum_i u_i v_i.

    MML Sec. 3.2 (inner products).

    Args:
        u, v: 1-D array-likes of the same length.
    Returns:
        float: the inner product.
    Raises:
        ValueError: if the lengths differ.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def distance(u, v):
    """Return the Euclidean distance ||u - v||_2.

    MML Sec. 3.1 (distance induced by the 2-norm).

    Args:
        u, v: 1-D array-likes of the same length.
    Returns:
        float: the distance.
    Raises:
        ValueError: if the lengths differ.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def angle_between(u, v):
    """Return the angle between u and v in radians, in [0, pi].

    MML Sec. 3.2: cos(theta) = <u, v> / (||u|| ||v||), clipped to [-1, 1].

    Args:
        u, v: 1-D array-likes of the same length.
    Returns:
        float: the angle in radians.
    Raises:
        ValueError: if u or v is the zero vector.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def gram_schmidt(vectors):
    """Orthonormalise vectors by (modified) Gram-Schmidt.

    MML Sec. 3.3/3.4 (orthogonality, orthonormal basis): subtract the
    projections onto previously orthonormalised vectors, then normalise.

    Args:
        vectors: (n x k) array whose columns are the vectors, or a list
            of (n,) array-likes.
    Returns:
        (n x k) float array with orthonormal columns spanning the same
        subspace, in the same order.
    Raises:
        ValueError: if the vectors are linearly dependent.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def project_onto_subspace(v, basis):
    """Return the orthogonal projection of v onto span(basis).

    MML Sec. 3.5 (orthogonal projections): orthonormalise the basis first,
    then proj = Q Q^T v.

    Args:
        v: (n,) array-like. basis: (n x k) array whose columns span the
            subspace, or a list of vectors.
    Returns:
        (n,) float array, the projection of v.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def orthogonal_complement_basis(A):
    """Return a basis for the orthogonal complement of the row space of A.

    MML Sec. 3.5/3.6: {x : A x = 0}, the null space of A, which is the
    orthogonal complement of the row space of A.

    Args:
        A: (m x n) array-like.
    Returns:
        (n x k) float array whose columns form a basis for {x : A x = 0};
        (n, 0) if that space is trivial.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def rotation_matrix_2d(theta):
    """Return the 2-D rotation matrix for angle theta (radians).

    MML Sec. 3.7 (rotations): [[cos, -sin], [sin, cos]].

    Args:
        theta: rotation angle in radians.
    Returns:
        (2 x 2) float array.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def rotation_matrix_3d(axis, theta):
    """Return the 3-D rotation matrix about `axis` by angle theta.

    MML Sec. 3.7 (rotations, Rodrigues' formula):
    R = I cos(theta) + sin(theta) [k]_x + (1 - cos(theta)) k k^T,
    where k is the unit vector along `axis`.

    Args:
        axis: (3,) array-like, the rotation axis (need not be unit).
        theta: rotation angle in radians.
    Returns:
        (3 x 3) float array.
    Raises:
        ValueError: if the axis is the zero vector.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError
