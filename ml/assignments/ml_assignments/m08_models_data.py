"""
Assignment M08 -- When Models Meet Data (MML Chapter 8).

Textbook: Mathematics for Machine Learning, Chapter 8.
Conventions: a data matrix X has one example per ROW; y is a 1-D array.
Rules: NumPy only; np.linalg is allowed. No sklearn/scipy/torch/jax/
tensorflow/autograd, and not the Lab Manual's ml_scratch module.
"""
import numpy as np
def mean_squared_error(y_true, y_pred):
    """MML Sec. 8.2 (empirical risk): mean squared error.

    MSE = (1/n) * sum_i (y_true_i - y_pred_i)^2.

    Args:
        y_true: True values, shape (n,) (or any shape, broadcastable).
        y_pred: Predicted values, same shape as y_true.

    Returns:
        The mean squared error as a float.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def empirical_risk_regression(X, y, w):
    """MML Sec. 8.2 (empirical risk): empirical risk of a linear regressor.

    R_emp(w) = (1/n) * sum_i (y_i - x_i^T w)^2, i.e. the MSE of X @ w
    against y. X is used exactly as given: if an intercept is wanted, X
    must already contain a column of ones (see m09.design_matrix).

    Args:
        X: Design matrix, shape (n, d).
        y: Targets, shape (n,).
        w: Weight vector, shape (d,).

    Returns:
        The empirical risk (mean squared error) as a float.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def mle_bernoulli(data):
    """MML Sec. 8.3 (maximum likelihood): MLE for a Bernoulli parameter.

    For data x_1, ..., x_n in {0, 1}, the likelihood is
    p^k (1 - p)^(n - k) with k = sum_i x_i, maximised at p_hat = k / n.

    Args:
        data: 1-D array of 0s and 1s.

    Returns:
        The MLE p_hat = mean(data) as a float.

    Raises:
        ValueError: If data is empty or contains values other than 0 and 1.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def mle_gaussian(data):
    """MML Sec. 8.3 (maximum likelihood): MLE for a univariate Gaussian.

    mu_hat = (1/n) * sum_i x_i and
    var_hat = (1/n) * sum_i (x_i - mu_hat)^2 (divided by n, not n - 1).

    Args:
        data: 1-D array of observations.

    Returns:
        (mu_hat, var_hat) as floats.

    Raises:
        ValueError: If data is empty.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def train_test_split(X, y, test_size=0.2, seed=0):
    """MML Sec. 8.4 (cross-validation): random train/test split.

    The rows are shuffled with np.random.default_rng(seed) and the first
    n_test = round(n * test_size) shuffled rows form the test set (at least
    one row when 0 < test_size < 1), the rest the training set.

    Args:
        X: Data matrix, shape (n, d).
        y: Targets, shape (n,).
        test_size: Fraction of rows for the test set, in (0, 1).
        seed: Seed for the shuffle.

    Returns:
        (X_train, X_test, y_train, y_test).

    Raises:
        ValueError: If test_size is not in (0, 1).
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def k_fold_indices(n, k, seed=0):
    """MML Sec. 8.4 (cross-validation): indices for k-fold cross-validation.

    The indices 0..n-1 are shuffled with np.random.default_rng(seed) and
    split into k folds whose sizes differ by at most 1 (the first
    n % k folds get one extra index).

    Args:
        n: Number of data points.
        k: Number of folds, 2 <= k <= n.
        seed: Seed for the shuffle.

    Returns:
        A list of k (train_idx, test_idx) pairs of integer arrays; the
        test indices across folds partition {0, ..., n-1}.

    Raises:
        ValueError: If k < 2 or k > n.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def aic_bic(loglik, n_params, n):
    """MML Sec. 8.5 (model selection): Akaike and Bayesian information criteria.

    AIC = 2 * n_params - 2 * loglik,
    BIC = n_params * log(n) - 2 * loglik.
    Smaller is better for both.

    Args:
        loglik: Maximised log-likelihood (float).
        n_params: Number of free parameters (int).
        n: Number of data points (int).

    Returns:
        (aic, bic) as floats.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def chain_joint_probability(p_first, conditionals):
    """MML Sec. 8.6 (graphical models): joint probability of a Markov chain.

    For a chain x_1 -> x_2 -> ... -> x_m, the chain rule gives
    p(x_1, ..., x_m) = p(x_1) * prod_{i=1}^{m-1} p(x_{i+1} | x_i).
    conditionals[i] is p(x_{i+2} | x_{i+1}) (the i-th conditional in the
    chain). Example: p_first = 0.6, conditionals = [0.7, 0.2] describes
    p(x_1) = 0.6, p(x_2 | x_1) = 0.7, p(x_3 | x_2) = 0.2, so the joint
    probability is 0.6 * 0.7 * 0.2 = 0.084.

    Args:
        p_first: Probability p(x_1), a float in [0, 1].
        conditionals: Sequence of conditional probabilities, each in [0, 1].

    Returns:
        The joint probability as a float.

    Raises:
        ValueError: If any probability is outside [0, 1].
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def cross_val_mse_linear(X, y, k=5, seed=0):
    """MML Sec. 8.4 (cross-validation): k-fold CV mean squared error of OLS.

    An intercept column of ones is added inside (Phi = [1, X]); for each
    fold, the weights are fitted by np.linalg.lstsq on the training rows
    and the MSE is evaluated on the held-out rows. The reported value is
    the mean of the k fold MSEs.

    Args:
        X: Raw feature matrix, shape (n, d).
        y: Targets, shape (n,).
        k: Number of folds.
        seed: Seed for the fold shuffle.

    Returns:
        The mean cross-validated MSE as a float.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

