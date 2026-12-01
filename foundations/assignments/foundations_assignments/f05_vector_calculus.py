"""
Assignment F05 -- Vector Calculus (MML Chapter 5).

Rules: no numpy.linalg (or scipy). Derivatives are computed analytically
where a formula is given, and by central differences for the numerical
helpers.
"""
import numpy as np


def numerical_gradient(f, x, h=1e-6):
    """Return grad f(x) by central differences.

    MML Sec. 5.1/5.2 (gradient): (df/dx_i) ~ (f(x + h e_i) - f(x - h e_i)) / 2h.

    Args:
        f: callable R^n -> float. x: (n,) array-like. h: step size.
    Returns:
        (n,) float array, the numerical gradient.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def numerical_jacobian(f, x, h=1e-6):
    """Return the Jacobian of f at x by central differences.

    MML Sec. 5.3 (Jacobian): J_{ij} = d f_i / d x_j.

    Args:
        f: callable R^n -> R^m. x: (n,) array-like. h: step size.
    Returns:
        (m x n) float array, the numerical Jacobian.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def gradient_quadratic(A, b, x):
    """Return grad of f(x) = 0.5 x^T A x + b^T x, i.e. A x + b.

    MML Sec. 5.2/5.5 (gradient of a quadratic form, A symmetric).

    Args:
        A: (n x n) symmetric array-like. b: (n,) array-like. x: (n,) array-like.
    Returns:
        (n,) float array, A x + b.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def hessian_quadratic(A, b, x):
    """Return the Hessian of f(x) = 0.5 x^T A x + b^T x, i.e. A.

    MML Sec. 5.2/5.5 (Hessian of a quadratic form, A symmetric).

    Args:
        A: (n x n) symmetric array-like. b: (n,) array-like. x: (n,) array-like.
    Returns:
        (n x n) float array, a copy of A.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def gradient_logistic_loss(X, y, w):
    """Return the gradient of the mean logistic (binary cross-entropy) loss.

    MML Sec. 5.2/5.5 (chain rule): loss = mean_i [-y_i log p_i
    - (1 - y_i) log(1 - p_i)], p_i = sigmoid(x_i^T w);
    grad = X^T (p - y) / n, with a numerically stable sigmoid.

    Args:
        X: (n x d) array-like. y: (n,) array-like with entries in {0, 1}.
        w: (d,) array-like.
    Returns:
        (d,) float array, the gradient.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def jacobian_tanh(x):
    """Return the Jacobian of tanh applied element-wise: diag(1 - tanh^2).

    MML Sec. 5.3 (Jacobian of an element-wise function).

    Args:
        x: (n,) array-like.
    Returns:
        (n x n) float array, diag(1 - tanh(x)^2).
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def backprop_affine(dy, W, x, b):
    """Backpropagate through y = W x + b.

    MML Sec. 5.5 (chain rule / backpropagation): dW = dy x^T,
    dx = W^T dy, db = dy.

    Args:
        dy: (m,) gradient of the loss wrt y. W: (m x n) array-like.
        x: (n,) array-like. b: (m,) array-like.
    Returns:
        (dW, dx, db): dW is (m x n), dx is (n,), db is (m,).
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def taylor_second_order(f0, grad, hess, x0, x):
    """Return the second-order Taylor approximation of f at x around x0.

    MML Sec. 5.1: f(x) ~ f0 + grad^T (x - x0)
    + 0.5 (x - x0)^T Hess (x - x0).

    Args:
        f0: float, f(x0). grad: (n,) gradient at x0. hess: (n x n)
        Hessian at x0. x0: (n,) expansion point. x: (n,) evaluation point.
    Returns:
        float: the Taylor approximation.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError
