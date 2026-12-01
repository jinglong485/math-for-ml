# Chapter 9 — Linear Regression (MML, Part II)

Original summary notes. For the full text, see the official book:
https://mml-book.github.io/ (free PDF for personal use).

## Key definitions

- **Problem formulation.** $y = x^\top\theta + \epsilon$,
  $\epsilon\sim\mathcal{N}(0,\sigma^2)$. In matrix form $y=X\theta+\epsilon$
  with a column of 1s in $X$ for the intercept.
- **Parameter estimation.** Least squares minimises $\|y-X\theta\|^2$;
  the normal equations are $X^\top X\,\hat\theta=X^\top y$. With Gaussian
  noise, least squares *is* maximum likelihood. Ridge adds
  $\lambda\|\theta\|^2$ (usually not penalising the intercept).
- **Bayesian linear regression.** Prior $\theta\sim\mathcal{N}(m_0,S_0)$,
  likelihood Gaussian $\to$ posterior Gaussian with
  $S_N^{-1}=S_0^{-1}+\sigma^{-2}X^\top X$,
  $m_N=S_N(S_0^{-1}m_0+\sigma^{-2}X^\top y)$.
  The predictive distribution at $x_*$ is Gaussian with mean
  $x_*^\top m_N$ and variance $\sigma^2 + x_*^\top S_N x_*$ — the extra
  term is parameter uncertainty.
- **Maximum likelihood as orthogonal projection.** The fitted values
  $\hat y = X\hat\theta$ are the orthogonal projection of $y$ onto the
  column space of $X$; the residual $y-\hat y$ is orthogonal to every
  column of $X$.

## Worked example

Data $y=(1,2,3)^\top$ at $x=(0,1,2)$: design matrix with intercept,
$\hat\theta=(1,1)^\top$ (intercept 1, slope 1), residuals all zero,
$R^2=1$. Add noise and the projection picture is the same — $\hat y$ is
still the closest point in the column space to $y$.

## Common pitfalls

- Penalising the intercept in ridge (it shrinks the fit towards 0
  for no reason) — centre the data or exclude it, as the assignment does.
- Using the normal equations $X^\top X$ when $X$ is ill-conditioned;
  QR / SVD-based least squares is more stable (see Ch. 4).
- Forgetting the $+\sigma^2$ in the Bayesian predictive variance.
- $R^2$ can be negative on held-out data, and is meaningless without an
  intercept.

## Assignment coverage (M09, `m09_linear_regression.py`)

| MML section | Functions |
|---|---|
| 9.1 Problem formulation | `design_matrix`, `predict_linear` |
| 9.2 Parameter estimation | `ols_closed_form`, `ridge_closed_form`, `residual_sum_of_squares`, `r_squared` |
| 9.3 Bayesian linear regression | `bayesian_linear_regression_posterior`, `bayesian_predictive` |
| 9.4 MLE as orthogonal projection | `mle_as_projection` |
