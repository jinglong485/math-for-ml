# Chapter 10 — Dimensionality Reduction with Principal Component Analysis (MML, Part II)

Original summary notes. For the full text, see the official book:
https://mml-book.github.io/ (free PDF for personal use).

## Key definitions

- **Problem setting.** Data $X\in\mathbb{R}^{n\times d}$; find a low-dimensional
  representation that loses as little as possible. Centre the data first.
- **Maximum variance perspective.** The first principal component is the unit
  direction $v$ maximising $\operatorname{Var}(Xv)=v^\top S v$ where $S$ is
  the data covariance — the top eigenvector of $S$.
- **Projection perspective.** The same components minimise reconstruction
  error: the best rank-$k$ approximation of the centred data is its
  truncated SVD (Eckart–Young again).
- **Eigenvector computation and low-rank approximations.** PCA = eigendecomposition
  of $S$ (or SVD of centred $X$). Keep the top $k$ eigenvectors; the
  explained variance is the sum of the top $k$ eigenvalues.
- **PCA in high dimensions.** When $d\gg n$, work with the $n\times n$ Gram
  matrix $X_cX_c^\top$ instead of the $d\times d$ covariance — the dual
  formulation gives the same non-zero eigenvalues and components.
- **Key steps in practice.** Centre (and possibly standardise) the data,
  compute the covariance / SVD, choose $k$ by explained-variance ratio,
  project, and check reconstruction error.
- **Latent variable perspective.** PCA is the maximum-likelihood solution of
  a linear-Gaussian latent variable model $x = Wz + \mu + \epsilon$ in the
  limit $\sigma^2\to0$ — the probabilistic view that leads to factor
  analysis and beyond.

## Worked example

Points $(1,0),(0,1),(-1,0),(0,-1)$ (already centred): covariance is
$\tfrac23 I$, so both eigenvalues are equal — there is no preferred
direction, and any orthonormal basis is a valid PCA basis. Stretch the
points to $(2,0),(0,1),(-2,0),(0,-1)$ and the first component is the
$x$-axis, explaining $4/5$ of the variance.

## Common pitfalls

- Forgetting to centre the data: the first component then points at the
  mean instead of the direction of greatest variance.
- Mixing up the sign of a component (irrelevant) with its direction
  (meaningful).
- Standardising vs not: PCA on raw features lets the largest-scale feature
  dominate; standardise when units are incomparable.
- Choosing $k$ by eigenvalue $>1$ (a heuristic) instead of by cumulative
  explained variance for the task at hand.

## Assignment coverage (M10, `m10_pca.py`)

| MML section | Functions |
|---|---|
| 10.1–10.2 Setting, maximum variance | `centre_data`, `covariance_matrix`, `pca_fit` |
| 10.3–10.4 Projection, eigenvector / low-rank | `pca_transform`, `pca_reconstruct`, `reconstruction_error` |
| 10.5 PCA in high dimensions | `pca_dual_fit` |
| 10.6 Key steps in practice | `explained_variance_ratio`, `choose_n_components` |
| 10.7 Latent variable perspective | reading only (see note above) |
