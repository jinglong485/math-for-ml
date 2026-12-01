# Chapter 4 — Matrix Decompositions (MML, Part I)

Original summary notes. For the full text, see the official book:
https://mml-book.github.io/ (free PDF for personal use).

## Key definitions

- **Determinant and trace.** $\det(A)$ is the (signed) volume scaling of the
  linear map; $\det(AB)=\det(A)\det(B)$. $\operatorname{tr}(A)=\sum_i A_{ii}$,
  and $\operatorname{tr}(AB)=\operatorname{tr}(BA)$.
- **Eigenvalues and eigenvectors.** $Av=\lambda v$, $v\ne0$. For symmetric
  $A$ all eigenvalues are real and eigenvectors for distinct eigenvalues
  are orthogonal.
- **Cholesky decomposition.** If $A$ is symmetric positive definite,
  $A=LL^\top$ with $L$ lower triangular and positive diagonal — the
  matrix analogue of a square root, and the fast way to solve $Ax=b$.
- **Eigendecomposition.** $A = V\Lambda V^{-1}$ when $A$ is diagonalisable;
  for symmetric $A$, $A = V\Lambda V^\top$ with $V$ orthogonal.
- **Singular value decomposition (SVD).** Every $A\in\mathbb{R}^{m\times n}$
  factors as $A=U\Sigma V^\top$ with $U,V$ orthogonal and $\Sigma$ diagonal
  with non-negative singular values $\sigma_1\ge\cdots\ge0$.
  $\sigma_i^2$ are the eigenvalues of $A^\top A$.
- **Matrix approximation.** The best rank-$k$ approximation to $A$ (in
  Frobenius or spectral norm) is the truncated SVD: keep the $k$ largest
  singular values. This is the Eckart–Young theorem.

## Worked example

$A=\begin{pmatrix}3&1\\1&3\end{pmatrix}$ has eigenvalues $4$ and $2$ with
eigenvectors $(1,1)^\top/\sqrt2$ and $(1,-1)^\top/\sqrt2$. So
$A = V\operatorname{diag}(4,2)V^\top$, its Cholesky factor is
$L=\begin{pmatrix}\sqrt3&0\\1/\sqrt3&\sqrt{8/3}\end{pmatrix}$, and its
singular values are $4,2$ (it is symmetric positive definite).

## Common pitfalls

- Eigenvectors are only defined up to scale (and sign); never compare them
  entry-by-entry, compare the subspaces / projections.
- The SVD via $A^\top A$ squares the condition number — small singular
  values are lost. One-sided Jacobi is more accurate (see the lab demos).
- Cholesky only works for symmetric positive definite matrices; a matrix
  with a negative eigenvalue will fail part-way through.
- $\det(A)$ from a product of pivots needs the sign of the permutations.

## Assignment coverage (F04, `f04_matrix_decompositions.py`)

| MML section | Functions |
|---|---|
| 4.1 Determinant and trace | `determinant`, `matrix_trace` |
| 4.2 Eigenvalues and eigenvectors | `eigenvalues_symmetric`, `eigendecomposition_symmetric` |
| 4.3 Cholesky | `cholesky`, `solve_via_cholesky` |
| 4.4 Eigendecomposition | `eigendecomposition_symmetric` |
| 4.5 SVD | `svd_from_scratch`, `matrix_condition_number` |
| 4.6 Matrix approximation | `low_rank_approximation` |
