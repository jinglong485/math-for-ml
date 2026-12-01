"""Lab Manual reference implementations, Part II (MML Chapters 8-12).

NumPy only; np.linalg is allowed. This module is the reference for
the demos in demos/; the assignments must NOT import it.
"""
import numpy as np

# ======================================================================
# Chapter 8 -- When Models Meet Data
# ======================================================================

def mean_squared_error(y_true, y_pred):
    """MML Sec. 8.2 (empirical risk): mean squared error.

    MSE = (1/n) * sum_i (y_true_i - y_pred_i)^2.

    Args:
        y_true: True values, shape (n,) (or any shape, broadcastable).
        y_pred: Predicted values, same shape as y_true.

    Returns:
        The mean squared error as a float.
"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))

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
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    return float(np.mean((y - X @ w) ** 2))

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
    data = np.asarray(data, dtype=float).ravel()
    if data.size == 0:
        raise ValueError("data must not be empty")
    if not np.all((data == 0.0) | (data == 1.0)):
        raise ValueError("Bernoulli data must contain only 0s and 1s")
    return float(np.mean(data))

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
    data = np.asarray(data, dtype=float).ravel()
    if data.size == 0:
        raise ValueError("data must not be empty")
    mu = float(np.mean(data))
    var = float(np.mean((data - mu) ** 2))
    return mu, var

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
    X = np.asarray(X)
    y = np.asarray(y)
    n = X.shape[0]
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")
    n_test = int(round(n * test_size))
    n_test = max(1, min(n - 1, n_test))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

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
    if k < 2 or k > n:
        raise ValueError("k must satisfy 2 <= k <= n")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    out = []
    for fold in folds:
        test_idx = np.asarray(fold)
        train_idx = np.array([i for i in perm if i not in set(test_idx.tolist())])
        out.append((train_idx, test_idx))
    return out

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
    aic = 2.0 * n_params - 2.0 * float(loglik)
    bic = n_params * np.log(float(n)) - 2.0 * float(loglik)
    return float(aic), float(bic)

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
    probs = [float(p_first)] + [float(c) for c in conditionals]
    if any(p < 0.0 or p > 1.0 for p in probs):
        raise ValueError("probabilities must lie in [0, 1]")
    result = 1.0
    for p in probs:
        result *= p
    return float(result)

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
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = X.shape[0]
    Phi = np.column_stack([np.ones(n), X])
    mses = []
    for train_idx, test_idx in k_fold_indices(n, k, seed=seed):
        w, *_ = np.linalg.lstsq(Phi[train_idx], y[train_idx], rcond=None)
        mses.append(float(np.mean((y[test_idx] - Phi[test_idx] @ w) ** 2)))
    return float(np.mean(mses))

# ======================================================================
# Chapter 9 -- Linear Regression
# ======================================================================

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
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if add_intercept:
        return np.column_stack([np.ones(X.shape[0]), X])
    return X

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
    Phi = design_matrix(X, add_intercept=True)
    y = np.asarray(y, dtype=float)
    w, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    return w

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
    if lam < 0:
        raise ValueError("lam must be >= 0")
    Phi = design_matrix(X, add_intercept=True)
    y = np.asarray(y, dtype=float)
    d = Phi.shape[1]
    P = np.eye(d)
    P[0, 0] = 0.0
    A = Phi.T @ Phi + lam * P
    b = Phi.T @ y
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]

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
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X @ w[1:] + w[0]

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
    y = np.asarray(y, dtype=float)
    return float(np.sum((y - predict_linear(X, w)) ** 2))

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
    if noise_var <= 0:
        raise ValueError("noise_var must be positive")
    Phi = design_matrix(X, add_intercept=True)
    y = np.asarray(y, dtype=float)
    prior_mean = np.asarray(prior_mean, dtype=float)
    prior_cov = np.asarray(prior_cov, dtype=float)
    prior_prec = np.linalg.inv(prior_cov)
    post_cov = np.linalg.inv(prior_prec + Phi.T @ Phi / noise_var)
    post_mean = post_cov @ (prior_prec @ prior_mean + Phi.T @ y / noise_var)
    return post_mean, post_cov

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
    Phi = design_matrix(X_new, add_intercept=True)
    post_mean = np.asarray(post_mean, dtype=float)
    post_cov = np.asarray(post_cov, dtype=float)
    mean = Phi @ post_mean
    var = float(noise_var) + np.sum((Phi @ post_cov) * Phi, axis=1)
    return mean, var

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
    Phi = design_matrix(X, add_intercept=True)
    y = np.asarray(y, dtype=float)
    w, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    return Phi @ w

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
    y = np.asarray(y, dtype=float)
    rss = residual_sum_of_squares(X, y, w)
    tss = float(np.sum((y - np.mean(y)) ** 2))
    if tss == 0.0:
        return 0.0
    return float(1.0 - rss / tss)

# ======================================================================
# Chapter 10 -- Principal Component Analysis
# ======================================================================

def centre_data(X):
    """MML Sec. 10.2 (principal component analysis): centre the data.

    X_centred = X - mean, where mean is the per-feature (column) mean.

    Args:
        X: Data matrix, shape (n, d).

    Returns:
        (X_centred, mean): the centred data, shape (n, d), and the
        per-feature mean, shape (d,).
"""
    X = np.asarray(X, dtype=float)
    mean = np.mean(X, axis=0)
    return X - mean, mean

def covariance_matrix(X):
    """MML Sec. 10.2 (principal component analysis): sample covariance.

    Sigma = (1 / (n - 1)) * X_c^T X_c, where X_c is the centred data
    (unbiased estimator, divided by n - 1).

    Args:
        X: Data matrix, shape (n, d).

    Returns:
        The covariance matrix, shape (d, d).

    Raises:
        ValueError: If X has fewer than 2 rows.
"""
    X = np.asarray(X, dtype=float)
    if X.shape[0] < 2:
        raise ValueError("need at least 2 rows for a covariance matrix")
    Xc, _ = centre_data(X)
    return (Xc.T @ Xc) / (X.shape[0] - 1)

def pca_fit(X, n_components):
    """MML Sec. 10.3 (principal component analysis): eigendecomposition PCA.

    The principal components are the eigenvectors of the (unbiased) sample
    covariance matrix, ordered by descending eigenvalue. The explained
    variance of a component is its eigenvalue.

    Args:
        X: Data matrix, shape (n, d).
        n_components: Number of components, 1 <= n_components <= d.

    Returns:
        (components, explained_variance, mean): components of shape
        (n_components, d) whose rows are the unit eigenvectors, explained
        variance of shape (n_components,) in descending order, and the
        per-feature mean, shape (d,).

    Raises:
        ValueError: If n_components is out of range.
"""
    X = np.asarray(X, dtype=float)
    if not 1 <= n_components <= X.shape[1]:
        raise ValueError("n_components must satisfy 1 <= n_components <= d")
    cov = covariance_matrix(X)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    _, mean = centre_data(X)
    return eigvecs[:, :n_components].T, eigvals[:n_components], mean

def pca_transform(X, components, mean):
    """MML Sec. 10.3 (principal component analysis): project onto components.

    Z = (X - mean) @ components^T, the coordinates of the data in the
    principal-component basis.

    Args:
        X: Data matrix, shape (n, d).
        components: Principal components, shape (k, d).
        mean: Per-feature mean, shape (d,).

    Returns:
        The projected data Z, shape (n, k).
"""
    X = np.asarray(X, dtype=float)
    components = np.asarray(components, dtype=float)
    mean = np.asarray(mean, dtype=float)
    return (X - mean) @ components.T

def pca_reconstruct(Z, components, mean):
    """MML Sec. 10.4 (reconstruction): map latent coordinates back to data.

    X_hat = Z @ components + mean.

    Args:
        Z: Projected data, shape (n, k).
        components: Principal components, shape (k, d).
        mean: Per-feature mean, shape (d,).

    Returns:
        The reconstructed data, shape (n, d).
"""
    Z = np.asarray(Z, dtype=float)
    components = np.asarray(components, dtype=float)
    mean = np.asarray(mean, dtype=float)
    return Z @ components + mean

def explained_variance_ratio(explained_variance):
    """MML Sec. 10.3 (principal component analysis): variance ratios.

    ratio_i = explained_variance_i / sum_j explained_variance_j, so the
    returned ratios sum to 1 over all components passed in.

    Args:
        explained_variance: 1-D array of explained variances.

    Returns:
        The ratios, shape (n_components,), summing to 1.

    Raises:
        ValueError: If the total explained variance is not positive.
"""
    ev = np.asarray(explained_variance, dtype=float)
    total = float(np.sum(ev))
    if total <= 0:
        raise ValueError("total explained variance must be positive")
    return ev / total

def reconstruction_error(X, X_hat):
    """MML Sec. 10.4 (reconstruction): mean squared reconstruction error.

    error = (1 / (n * d)) * sum_{i,j} (X_{ij} - X_hat_{ij})^2, the mean
    squared error per element.

    Args:
        X: Original data, shape (n, d).
        X_hat: Reconstructed data, same shape.

    Returns:
        The mean squared error per element as a float.
"""
    X = np.asarray(X, dtype=float)
    X_hat = np.asarray(X_hat, dtype=float)
    return float(np.mean((X - X_hat) ** 2))

def pca_dual_fit(X, n_components):
    """MML Sec. 10.6 (dual PCA): PCA via the Gram matrix, for n < d.

    With centred data X_c (n, d), the Gram matrix G = X_c X_c^T (n, n)
    shares its nonzero eigenvalues with (n - 1) * Sigma. If u is a unit
    eigenvector of G with eigenvalue lam > 0, then
    v = X_c^T u / sqrt(lam) is the corresponding unit eigenvector of the
    covariance matrix, with explained variance lam / (n - 1).

    Args:
        X: Data matrix, shape (n, d).
        n_components: Number of components, 1 <= n_components <= min(n, d).

    Returns:
        (components, explained_variance, mean), as in pca_fit.

    Raises:
        ValueError: If n_components is out of range.
"""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if not 1 <= n_components <= min(n, d):
        raise ValueError("n_components must satisfy 1 <= n_components <= min(n, d)")
    Xc, mean = centre_data(X)
    G = Xc @ Xc.T
    eigvals, eigvecs = np.linalg.eigh(G)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    comps = []
    variances = []
    for i in range(n_components):
        lam = eigvals[i]
        if lam <= 0:
            raise ValueError("Gram matrix has a non-positive eigenvalue among the top components")
        v = Xc.T @ eigvecs[:, i] / np.sqrt(lam)
        comps.append(v / np.linalg.norm(v))
        variances.append(lam / (n - 1))
    return np.array(comps), np.array(variances), mean

def choose_n_components(explained_variance, threshold=0.95):
    """MML Sec. 10.5 (choosing components): smallest k reaching a threshold.

    With ratios = explained_variance / sum(explained_variance), return the
    smallest k such that sum_{i<k} ratio_i >= threshold.

    Args:
        explained_variance: 1-D array of explained variances (descending).
        threshold: Target cumulative ratio, in (0, 1].

    Returns:
        The smallest k (int) whose cumulative ratio reaches threshold;
        len(explained_variance) if the threshold is only reached by all
        components.

    Raises:
        ValueError: If threshold is not in (0, 1].
"""
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    ratios = explained_variance_ratio(explained_variance)
    cumsum = np.cumsum(ratios)
    for k, c in enumerate(cumsum, start=1):
        if c >= threshold:
            return int(k)
    return int(len(ratios))

# ======================================================================
# Chapter 11 -- Gaussian Mixture Models
# ======================================================================

def _log_component_densities(X, weights, means, covs):
    """Log N(x | means[k], covs[k]) + log weights[k], shape (n, K)."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    K = len(weights)
    out = np.empty((n, K))
    for k in range(K):
        sign, logdet = np.linalg.slogdet(covs[k])
        if sign <= 0:
            raise ValueError("covariance matrix must be positive definite")
        diff = X - means[k]
        sol = np.linalg.solve(covs[k], diff.T).T
        quad = np.sum(diff * sol, axis=1)
        out[:, k] = (np.log(weights[k]) - 0.5 * (d * np.log(2 * np.pi) + logdet + quad))
    return out


def _logsumexp_rows(A):
    """log(sum_j exp(A_ij)) per row, stably."""
    m = np.max(A, axis=1, keepdims=True)
    return (m[:, 0] + np.log(np.sum(np.exp(A - m), axis=1)))

def e_step(X, weights, means, covs):
    """MML Sec. 11.2 (EM algorithm): the E-step, responsibilities.

    r_{ik} = w_k N(x_i | mu_k, Sigma_k) / sum_j w_j N(x_i | mu_j, Sigma_j),
    computed with a stable log-sum-exp so that no density underflows.

    Args:
        X: Data matrix, shape (n, d).
        weights: Mixture weights, shape (K,), summing to 1.
        means: Component means, shape (K, d).
        covs: Component covariances, shape (K, d, d).

    Returns:
        Responsibilities, shape (n, K), each row summing to 1.
"""
    X = np.asarray(X, dtype=float)
    logp = _log_component_densities(X, weights, means, covs)
    loglik = _logsumexp_rows(logp)
    return np.exp(logp - loglik[:, None])

def m_step(X, resp):
    """MML Sec. 11.2 (EM algorithm): the M-step, parameter updates.

    N_k = sum_i r_{ik}; w_k = N_k / n;
    mu_k = (1 / N_k) * sum_i r_{ik} x_i;
    Sigma_k = (1 / N_k) * sum_i r_{ik} (x_i - mu_k)(x_i - mu_k)^T
              + 1e-6 * I (regularisation keeps covariances invertible).

    Args:
        X: Data matrix, shape (n, d).
        resp: Responsibilities, shape (n, K).

    Returns:
        (weights, means, covs): weights (K,), means (K, d),
        covs (K, d, d).
"""
    X = np.asarray(X, dtype=float)
    resp = np.asarray(resp, dtype=float)
    n, d = X.shape
    K = resp.shape[1]
    Nk = np.sum(resp, axis=0)
    weights = Nk / n
    means = np.zeros((K, d))
    covs = np.zeros((K, d, d))
    overall_mean = np.mean(X, axis=0)
    Xc_all = X - overall_mean
    overall_cov = (Xc_all.T @ Xc_all) / n
    for k in range(K):
        if Nk[k] < 1e-12:
            means[k] = overall_mean
            covs[k] = overall_cov + 1e-6 * np.eye(d)
            continue
        means[k] = (resp[:, k] @ X) / Nk[k]
        diff = X - means[k]
        covs[k] = (diff * resp[:, k, None]).T @ diff / Nk[k] + 1e-6 * np.eye(d)
    return weights, means, covs

def em_gmm(X, K, seed=0, max_iter=100, tol=1e-6):
    """MML Sec. 11.2 (EM algorithm): fit a Gaussian mixture by EM.

    Initialisation: the K means are K data points chosen with
    np.random.default_rng(seed); every covariance starts as the overall
    sample covariance of X; the weights start uniform. Each iteration is
    an E-step followed by an M-step; the log-likelihood is recorded after
    each iteration, and EM stops when |ll_new - ll_old| < tol.

    Args:
        X: Data matrix, shape (n, d).
        K: Number of mixture components.
        seed: Seed for the initialisation.
        max_iter: Maximum number of EM iterations.
        tol: Convergence tolerance on the log-likelihood change.

    Returns:
        (weights, means, covs, loglik_history): weights (K,), means
        (K, d), covs (K, d, d), and the list of log-likelihoods, one per
        iteration run.
"""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    replace = K > n
    idx = rng.choice(n, size=K, replace=replace)
    means = X[idx].copy()
    Xc = X - np.mean(X, axis=0)
    overall_cov = (Xc.T @ Xc) / n + 1e-6 * np.eye(d)
    covs = np.repeat(overall_cov[None], K, axis=0)
    weights = np.full(K, 1.0 / K)
    history = []
    prev = None
    for _ in range(max_iter):
        resp = e_step(X, weights, means, covs)
        weights, means, covs = m_step(X, resp)
        ll = log_likelihood_gmm(X, weights, means, covs)
        history.append(float(ll))
        if prev is not None and abs(ll - prev) < tol:
            break
        prev = ll
    return weights, means, covs, history

def log_likelihood_gmm(X, weights, means, covs):
    """MML Sec. 11.1 (Gaussian mixture model): log-likelihood.

    ll = sum_i log( sum_k w_k N(x_i | mu_k, Sigma_k) ), computed with a
    stable log-sum-exp.

    Args:
        X: Data matrix, shape (n, d).
        weights: Mixture weights, shape (K,).
        means: Component means, shape (K, d).
        covs: Component covariances, shape (K, d, d).

    Returns:
        The log-likelihood as a float.
"""
    X = np.asarray(X, dtype=float)
    logp = _log_component_densities(X, weights, means, covs)
    return float(np.sum(_logsumexp_rows(logp)))

def sample_gmm(weights, means, covs, n, seed=0):
    """MML Sec. 11.1 (Gaussian mixture model): sample from a mixture.

    Each point first draws a component k with probability weights[k]
    (np.random.default_rng(seed)), then x ~ N(means[k], covs[k]).

    Args:
        weights: Mixture weights, shape (K,).
        means: Component means, shape (K, d).
        covs: Component covariances, shape (K, d, d).
        n: Number of points to sample.
        seed: Seed for the sampling.

    Returns:
        (X, labels): sampled points, shape (n, d), and component labels,
        shape (n,).
"""
    weights = np.asarray(weights, dtype=float)
    means = np.asarray(means, dtype=float)
    covs = np.asarray(covs, dtype=float)
    K, d = means.shape
    rng = np.random.default_rng(seed)
    labels = rng.choice(K, size=n, p=weights / np.sum(weights))
    X = np.empty((n, d))
    for k in range(K):
        mask = labels == k
        if np.any(mask):
            X[mask] = rng.multivariate_normal(means[k], covs[k], size=int(np.sum(mask)))
    return X, labels

def bic_gmm(loglik, n, d, K):
    """MML Sec. 11.3 (model selection): BIC of a Gaussian mixture.

    BIC = -2 * loglik + n_params * log(n), with
    n_params = (K - 1) + K * d + K * d * (d + 1) / 2
    (weights, means, and symmetric covariances).

    Args:
        loglik: Maximised log-likelihood (float).
        n: Number of data points.
        d: Data dimension.
        K: Number of components.

    Returns:
        The BIC as a float.
"""
    n_params = (K - 1) + K * d + K * d * (d + 1) / 2
    return float(-2.0 * float(loglik) + n_params * np.log(float(n)))

def predict_gmm(X, weights, means, covs):
    """MML Sec. 11.1 (Gaussian mixture model): hard assignment.

    Each point is assigned to the component with the largest
    responsibility (argmax of the E-step responsibilities).

    Args:
        X: Data matrix, shape (n, d).
        weights: Mixture weights, shape (K,).
        means: Component means, shape (K, d).
        covs: Component covariances, shape (K, d, d).

    Returns:
        Labels, shape (n,), with entries in {0, ..., K - 1}.
"""
    resp = e_step(X, weights, means, covs)
    return np.argmax(resp, axis=1)

def kmeans_initialisation(X, K, seed=0, n_iter=20):
    """MML Sec. 11.2 (EM algorithm): k-means (Lloyd) initialisation.

    The initial centres are K data points chosen with
    np.random.default_rng(seed); then n_iter Lloyd iterations run: assign
    each point to its nearest centre and move each centre to the mean of
    its assigned points (an empty cluster keeps its centre).

    Args:
        X: Data matrix, shape (n, d).
        K: Number of clusters.
        seed: Seed for the initial choice of centres.
        n_iter: Number of Lloyd iterations.

    Returns:
        Cluster centres (means), shape (K, d).
"""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    replace = K > n
    idx = rng.choice(n, size=K, replace=replace)
    centres = X[idx].copy()
    for _ in range(n_iter):
        dists = np.sum((X[:, None, :] - centres[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        new = centres.copy()
        for k in range(K):
            mask = labels == k
            if np.any(mask):
                new[k] = np.mean(X[mask], axis=0)
        if np.allclose(new, centres):
            centres = new
            break
        centres = new
    return centres

# ======================================================================
# Chapter 12 -- Support Vector Machines
# ======================================================================

def hinge_loss(y_true, y_score):
    """MML Sec. 12.2 (support vector machines): hinge loss.

    hinge = mean_i max(0, 1 - y_i * s_i), where y_i in {-1, +1} and s_i
    is the score (decision value) for example i.

    Args:
        y_true: True labels in {-1, +1}, shape (n,).
        y_score: Scores (decision values), shape (n,).

    Returns:
        The mean hinge loss as a float.
"""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    return float(np.mean(np.maximum(0.0, 1.0 - y_true * y_score)))

def svm_primal_objective(w, b, X, y, C):
    """MML Sec. 12.2 (support vector machines): the SVM primal objective.

    J(w, b) = (1/2) * ||w||^2 + C * sum_i max(0, 1 - y_i (x_i^T w + b)).

    Args:
        w: Weight vector, shape (d,).
        b: Bias (float).
        X: Data matrix, shape (n, d).
        y: Labels in {-1, +1}, shape (n,).
        C: Regularisation parameter (float).

    Returns:
        The primal objective value as a float.
"""
    w = np.asarray(w, dtype=float)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    scores = X @ w + float(b)
    return float(0.5 * np.dot(w, w) + C * np.sum(np.maximum(0.0, 1.0 - y * scores)))

def kernel_matrix(X1, X2, kernel='linear', gamma=None, degree=2, coef0=1.0):
    """MML Sec. 12.3 (kernels): kernel (Gram) matrix between two sets.

    linear: k(x, z) = x^T z.
    rbf:    k(x, z) = exp(-gamma * ||x - z||^2).
    poly:   k(x, z) = (gamma * x^T z + coef0)^degree.
    gamma defaults to 1 / d (d = number of features) when not given.

    Args:
        X1: First data matrix, shape (n1, d).
        X2: Second data matrix, shape (n2, d).
        kernel: "linear", "rbf" or "poly".
        gamma: Kernel coefficient (float or None).
        degree: Degree of the polynomial kernel.
        coef0: Independent term of the polynomial kernel.

    Returns:
        The kernel matrix, shape (n1, n2).

    Raises:
        ValueError: If kernel is not one of "linear", "rbf", "poly".
"""
    X1 = np.asarray(X1, dtype=float)
    X2 = np.asarray(X2, dtype=float)
    d = X1.shape[1]
    g = 1.0 / d if gamma is None else float(gamma)
    if kernel == "linear":
        return X1 @ X2.T
    if kernel == "rbf":
        sq1 = np.sum(X1 ** 2, axis=1, keepdims=True)
        sq2 = np.sum(X2 ** 2, axis=1)[None, :]
        dist2 = np.maximum(sq1 + sq2 - 2.0 * (X1 @ X2.T), 0.0)
        return np.exp(-g * dist2)
    if kernel == "poly":
        return (g * (X1 @ X2.T) + float(coef0)) ** degree
    raise ValueError(f"unknown kernel: {kernel!r}")

def svm_sgd(X, y, C=1.0, lr=0.01, epochs=100, seed=0):
    """MML Sec. 12.2 (support vector machines): Pegasos-style SGD for the SVM.

    Minimises (1/2)||w||^2 + C * sum_i hinge_i by stochastic subgradient
    steps. Each epoch shuffles the rows with np.random.default_rng(seed)
    (one rng, advanced epoch by epoch). For example i with margin
    m_i = y_i (x_i^T w + b):
      if m_i < 1: w <- (1 - lr) w + lr * C * y_i x_i;  b <- b + lr * C * y_i
      else:       w <- (1 - lr) w (the hinge subgradient is zero).
    This is a single-pass-per-epoch SGD (no averaging); the step size is
    the fixed learning rate lr.

    Args:
        X: Data matrix, shape (n, d).
        y: Labels in {-1, +1}, shape (n,).
        C: Regularisation parameter.
        lr: Learning rate (fixed step size).
        epochs: Number of passes over the data.
        seed: Seed for the per-epoch shuffles.

    Returns:
        (w, b): the learned weight vector, shape (d,), and bias (float).
"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in perm:
            margin = y[i] * (X[i] @ w + b)
            w = (1.0 - lr) * w
            if margin < 1.0:
                w = w + lr * C * y[i] * X[i]
                b = b + lr * C * y[i]
    return w, float(b)

def svm_predict(X, w, b):
    """MML Sec. 12.1 (support vector machines): SVM predictions.

    predict(x) = +1 if x^T w + b >= 0, else -1.

    Args:
        X: Data matrix, shape (n, d).
        w: Weight vector, shape (d,).
        b: Bias (float).

    Returns:
        Predicted labels in {-1, +1}, shape (n,).
"""
    scores = decision_function(X, w, b)
    return np.where(scores >= 0, 1, -1)

def decision_function(X, w, b):
    """MML Sec. 12.1 (support vector machines): decision values.

    f(x) = x^T w + b; the sign of f(x) is the predicted class and |f(x)|
    is proportional to the distance from the separating hyperplane.

    Args:
        X: Data matrix, shape (n, d).
        w: Weight vector, shape (d,).
        b: Bias (float).

    Returns:
        Decision values, shape (n,).
"""
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    return X @ w + float(b)

def geometric_margin(w):
    """MML Sec. 12.1 (support vector machines): geometric margin of a hyperplane.

    For a separating hyperplane with unit-margin constraints, the total
    geometric margin is 2 / ||w||.

    Args:
        w: Weight vector, shape (d,).

    Returns:
        The geometric margin 2 / ||w|| as a float.

    Raises:
        ValueError: If w is the zero vector.
"""
    w = np.asarray(w, dtype=float)
    norm = float(np.linalg.norm(w))
    if norm == 0.0:
        raise ValueError("w must not be the zero vector")
    return 2.0 / norm

def dual_objective(alphas, y, K):
    """MML Sec. 12.4 (dual problem): the SVM dual objective.

    D(alpha) = sum_i alpha_i
               - (1/2) * sum_{i,j} alpha_i alpha_j y_i y_j K_{ij},
    where K is the kernel matrix. Maximising D over alpha >= 0 (subject
    to sum_i alpha_i y_i = 0) is the dual SVM problem.

    Args:
        alphas: Dual variables, shape (n,).
        y: Labels in {-1, +1}, shape (n,).
        K: Kernel matrix, shape (n, n).

    Returns:
        The dual objective value as a float.
"""
    alphas = np.asarray(alphas, dtype=float)
    y = np.asarray(y, dtype=float)
    K = np.asarray(K, dtype=float)
    ay = alphas * y
    return float(np.sum(alphas) - 0.5 * ay @ K @ ay)

def support_vectors(alphas, tol=1e-6):
    """MML Sec. 12.4 (dual problem): indices of the support vectors.

    The support vectors are the training points with alpha_i > tol.

    Args:
        alphas: Dual variables, shape (n,).
        tol: Threshold; alphas above it count as support vectors.

    Returns:
        Integer array of the indices i with alphas[i] > tol.
"""
    alphas = np.asarray(alphas, dtype=float)
    return np.where(alphas > tol)[0]
