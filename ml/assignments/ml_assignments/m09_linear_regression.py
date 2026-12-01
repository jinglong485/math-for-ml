"""
Assignment M09 -- Linear Regression (MML Chapter 9).

Textbook: Mathematics for Machine Learning, Chapter 9.
Conventions: X is the RAW feature matrix (n, d) with one example per row;
a weight vector w has length d + 1, with w[0] the intercept, unless a
function says otherwise. The design matrix Phi = [1, X] adds the intercept
column. Rules: NumPy only; np.linalg is allowed.
"""
import numpy as np
def design_matrix(X, add_intercept=True):
    """MML Sec. 9.1 (linear regression): build the design matrix Phi.

    Phi = [1, X] when add_intercept is True, i.e. a column of ones is
    prepended so that w[0] is the intercept; otherwise Phi = X.

    Args:
        X: Raw feature matrix, shape (n, d) (a 1-D input is treated as a
            single feature column).
        add_intercept: Whether to prepend a column of ones.

    Returns:
        The design matrix, shape (n, d + 1) or (n, d).
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def ols_closed_form(X, y):
    """MML Sec. 9.2 (ordinary least squares): closed-form OLS weights.

    w_hat = argmin_w ||y - Phi w||^2 with Phi = [1, X], computed with
    np.linalg.lstsq (the minimum-norm solution of the normal equations
    Phi^T Phi w = Phi^T y).

    Args:
        X: Raw feature matrix, shape (n, d).
        y: Targets, shape (n,).

    Returns:
        Weight vector w of shape (d + 1,), with w[0] the intercept.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def ridge_closed_form(X, y, lam=1.0):
    """MML Sec. 9.3 (regularised least squares): ridge regression.

    w_hat = argmin_w ||y - Phi w||^2 + lam * sum_{j>=1} w_j^2 with
    Phi = [1, X]. The intercept w[0] is NOT penalised. Solved via
    (Phi^T Phi + lam * P) w = Phi^T y, where P = diag(0, 1, ..., 1).

    Args:
        X: Raw feature matrix, shape (n, d).
        y: Targets, shape (n,).
        lam: Regularisation strength, lam >= 0.

    Returns:
        Weight vector w of shape (d + 1,), with w[0] the intercept.

    Raises:
        ValueError: If lam < 0.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def predict_linear(X, w):
    """MML Sec. 9.1 (linear regression): predictions of a linear model.

    y_hat = Phi w with Phi = [1, X], i.e. y_hat = X @ w[1:] + w[0].
    X is the RAW feature matrix (no intercept column); w includes the
    intercept as its first entry.

    Args:
        X: Raw feature matrix, shape (n, d).
        w: Weight vector, shape (d + 1,).

    Returns:
        Predicted values, shape (n,).
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def residual_sum_of_squares(X, y, w):
    """MML Sec. 9.2 (ordinary least squares): residual sum of squares.

    RSS = sum_i (y_i - y_hat_i)^2 with y_hat = predict_linear(X, w).
    X is the RAW feature matrix; w includes the intercept as w[0].

    Args:
        X: Raw feature matrix, shape (n, d).
        y: Targets, shape (n,).
        w: Weight vector, shape (d + 1,).

    Returns:
        The residual sum of squares as a float.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def bayesian_linear_regression_posterior(X, y, prior_mean, prior_cov, noise_var):
    """MML Sec. 9.4 (Bayesian linear regression): Gaussian posterior over w.

    Prior w ~ N(prior_mean, prior_cov), likelihood
    y | X, w ~ N(Phi w, noise_var * I) with Phi = [1, X] (an intercept
    column is included). The posterior is Gaussian with
    post_cov = (prior_cov^{-1} + Phi^T Phi / noise_var)^{-1},
    post_mean = post_cov @ (prior_cov^{-1} prior_mean + Phi^T y / noise_var).

    Args:
        X: Raw feature matrix, shape (n, d).
        y: Targets, shape (n,).
        prior_mean: Prior mean, shape (d + 1,).
        prior_cov: Prior covariance, shape (d + 1, d + 1).
        noise_var: Observation noise variance, a positive float.

    Returns:
        (post_mean, post_cov), the posterior mean and covariance.

    Raises:
        ValueError: If noise_var <= 0.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def bayesian_predictive(X_new, post_mean, post_cov, noise_var):
    """MML Sec. 9.4 (Bayesian linear regression): predictive distribution.

    For a new raw input x, the predictive distribution of y is Gaussian
    with mean phi(x)^T post_mean and variance
    noise_var + phi(x)^T post_cov phi(x), where phi(x) = [1, x].

    Args:
        X_new: Raw feature matrix, shape (m, d).
        post_mean: Posterior mean, shape (d + 1,).
        post_cov: Posterior covariance, shape (d + 1, d + 1).
        noise_var: Observation noise variance, a positive float.

    Returns:
        (mean, var), each of shape (m,): the predictive mean and variance
        per row.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def mle_as_projection(X, y):
    """MML Sec. 9.5 (maximum likelihood as projection): fitted values.

    The MLE fitted values y_hat = Phi w_hat are the orthogonal projection
    of y onto the column space of the design matrix Phi = [1, X],
    computed via np.linalg.lstsq.

    Args:
        X: Raw feature matrix, shape (n, d).
        y: Targets, shape (n,).

    Returns:
        Fitted values y_hat, shape (n,).
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def r_squared(X, y, w):
    """MML Sec. 9.2 (ordinary least squares): coefficient of determination.

    R^2 = 1 - RSS / TSS, where RSS is the residual sum of squares of
    predict_linear(X, w) and TSS = sum_i (y_i - mean(y))^2. X is the RAW
    feature matrix; w includes the intercept as w[0].

    Args:
        X: Raw feature matrix, shape (n, d).
        y: Targets, shape (n,).
        w: Weight vector, shape (d + 1,).

    Returns:
        R^2 as a float; 0.0 when y is constant (TSS = 0).
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

