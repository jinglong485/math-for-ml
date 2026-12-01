# Machine Learning — Assignments (MML Chapters 8–12)

Five coding assignments for Part II of *Mathematics for Machine Learning*
(Deisenroth, Faisal & Ong). Each assignment is one Python module in
`ml_assignments/`; each function carries a docstring that states the textbook
section, the formula, and the exact contract (arguments, returns, errors).
Fill in everything marked `TODO`. The test suite in `tests/` grades you.

## M08 — When Models Meet Data (Chapter 8, 15 points)

`m08_models_data.py` — 9 functions.

* `mean_squared_error`, `empirical_risk_regression` — the empirical risk of a
  regressor (Sec. 8.2). `X` is used exactly as given: add an intercept column
  yourself if you want one.
* `mle_bernoulli`, `mle_gaussian` — maximum-likelihood estimates (Sec. 8.3).
  The Gaussian variance is the MLE, divided by `n`, not `n - 1`.
* `train_test_split`, `k_fold_indices`, `cross_val_mse_linear` — random
  splits and k-fold cross-validation (Sec. 8.4), all shuffled with
  `np.random.default_rng(seed)`. `cross_val_mse_linear` adds the intercept
  column inside and fits each fold with `np.linalg.lstsq`.
* `aic_bic` — model selection (Sec. 8.5): AIC = 2k − 2·loglik,
  BIC = k·log(n) − 2·loglik.
* `chain_joint_probability` — the chain rule for a Markov chain (Sec. 8.6):
  p(x₁,…,x_m) = p(x₁)·∏ p(x_{i+1}|x_i).

## M09 — Linear Regression (Chapter 9, 25 points)

`m09_linear_regression.py` — 9 functions.

* `design_matrix` — Phi = [1, X]; `w[0]` is the intercept throughout.
* `ols_closed_form` — OLS via `np.linalg.lstsq` on the design matrix
  (Sec. 9.2); `mle_as_projection` — the fitted values are the orthogonal
  projection of `y` onto the column space of Phi (Sec. 9.5).
* `ridge_closed_form` — ridge regression (Sec. 9.3). The intercept is NOT
  penalised: solve (PhiᵀPhi + lam·diag(0,1,…,1)) w = Phiᵀy.
* `predict_linear`, `residual_sum_of_squares`, `r_squared` — predictions
  from raw `X` and a `w` whose first entry is the intercept; R² = 1 − RSS/TSS
  (0.0 when `y` is constant).
* `bayesian_linear_regression_posterior`, `bayesian_predictive` — Gaussian
  posterior over `w` (Sec. 9.4) and the predictive mean/variance
  noise_var + phi(x)ᵀ post_cov phi(x).

## M10 — Principal Component Analysis (Chapter 10, 20 points)

`m10_pca.py` — 9 functions.

* `centre_data`, `covariance_matrix` — the sample covariance, divided by
  `n − 1` (Sec. 10.2).
* `pca_fit` — eigendecomposition of the covariance (Sec. 10.3): components
  are rows of a (k, d) matrix, in descending order of explained variance.
* `pca_transform`, `pca_reconstruct`, `reconstruction_error`,
  `explained_variance_ratio` — projection, reconstruction and the mean
  squared error per element (Sec. 10.4).
* `pca_dual_fit` — dual PCA via the Gram matrix X_c X_cᵀ (Sec. 10.6), for
  the n < d case; eigenvectors are mapped back and normalised.
* `choose_n_components` — the smallest k whose cumulative variance ratio
  reaches the threshold (Sec. 10.5).

## M11 — Gaussian Mixture Models (Chapter 11, 20 points)

`m11_gmm.py` — 8 functions.

* `e_step` — responsibilities (Sec. 11.2), computed with a stable
  log-sum-exp so far-away points do not underflow.
* `m_step` — weights, means and covariances, with 1e-6·I regularisation.
* `em_gmm` — EM from seeded data-point means, overall covariance and
  uniform weights; stops when the log-likelihood change is below `tol`.
* `log_likelihood_gmm`, `sample_gmm`, `predict_gmm`, `bic_gmm` — the
  mixture log-likelihood, sampling, hard assignment, and BIC with
  n_params = (K−1) + K·d + K·d·(d+1)/2 (Sec. 11.3).
* `kmeans_initialisation` — Lloyd's algorithm from seeded centres.

## M12 — Support Vector Machines (Chapter 12, 20 points)

`m12_svm.py` — 9 functions.

* `hinge_loss`, `svm_primal_objective` — mean hinge loss and the primal
  objective ½‖w‖² + C·Σ hinge (Sec. 12.2).
* `kernel_matrix` — linear, RBF and polynomial kernels (Sec. 12.3);
  gamma defaults to 1/d.
* `svm_sgd` — Pegasos-style stochastic subgradient descent (Sec. 12.2):
  each epoch shuffles with `np.random.default_rng(seed)`; a margin below 1
  takes the step w ← (1−lr)w + lr·C·y·x, b ← b + lr·C·y, otherwise the
  hinge subgradient is zero and only the shrinkage applies.
* `decision_function`, `svm_predict`, `geometric_margin` — f(x) = xᵀw + b,
  sign(f) with 0 mapping to +1, and the margin 2/‖w‖ (Sec. 12.1).
* `dual_objective`, `support_vectors` — the dual objective
  Σα − ½Σ α_i α_j y_i y_j K_ij and the indices with α > tol (Sec. 12.4).

## Lab Manual

`../lab/ml_scratch.py` holds reference implementations of all 44 functions,
organised by chapter, and `../lab/demos/` holds ten runnable demos (two per
chapter) that print a check. Run them all with `python ../lab/run_demos.py`.
The assignments must not import `ml_scratch`.
