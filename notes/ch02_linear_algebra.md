# Chapter 2 — Linear Algebra (MML, Part I)

Original summary notes. For the full text, see the official book:
https://mml-book.github.io/ (free PDF for personal use).

## Key definitions

- **System of linear equations.** $A x = b$ with $A \in \mathbb{R}^{m \times n}$.
  A solution exists iff $b$ lies in the column space of $A$; it is unique
  iff the columns of $A$ are linearly independent.
- **Matrix.** A rectangular array; matrix multiplication is composition of
  linear maps, $(AB)_{ij} = \sum_k A_{ik} B_{kj}$. It is associative and
  distributive, but generally not commutative.
- **Vector space.** A set closed under addition and scalar multiplication,
  with a zero vector, negatives, and the usual axioms. $\mathbb{R}^n$,
  polynomials of degree $\le n$, and $m \times n$ matrices are examples.
- **Linear independence.** Vectors $x_1,\dots,x_k$ are independent if
  $\sum_i \lambda_i x_i = 0$ forces every $\lambda_i = 0$. Otherwise one of
  them is a linear combination of the others.
- **Basis and rank.** A basis is a linearly independent spanning set. Every
  basis of a space has the same size: the dimension. $\operatorname{rank}(A)$
  is the dimension of the column space (= dimension of the row space).
- **Linear mapping.** $\Phi(x+y)=\Phi(x)+\Phi(y)$,
  $\Phi(\lambda x)=\lambda\Phi(x)$. Every linear map
  $\mathbb{R}^n \to \mathbb{R}^m$ is $x \mapsto Ax$ for a unique matrix $A$.
- **Affine space.** A translated subspace: $x_0 + U$ where $U$ is a subspace.
  Solution sets of $Ax=b$ (when non-empty) are affine spaces.

## Worked example

Solve
$$\begin{pmatrix}1&2\\3&4\end{pmatrix}x=\begin{pmatrix}5\\11\end{pmatrix}.$$
Gaussian elimination: subtract $3\times$ row 1 from row 2 to get
$x_1+2x_2=5$, $-2x_2=-4$, so $x_2=2$, $x_1=1$. The inverse is
$A^{-1}=\frac1{-2}\begin{pmatrix}4&-2\\-3&1\end{pmatrix}$, and
$A^{-1}b=(1,2)^\top$ agrees.

## Common pitfalls

- Confusing "no solution" with "infinitely many solutions": both happen
  when $A$ is singular; which one depends on $b$.
- Assuming $AB=BA$, or that $AB=0$ implies $A=0$ or $B=0$.
- Forgetting that rank is about *independent* columns, not non-zero columns.
- Treating an affine space as a subspace (it does not contain $0$ unless
  $x_0 \in U$).

## Assignment coverage (F02, `f02_linear_algebra.py`)

| MML section | Functions |
|---|---|
| 2.1–2.3 Systems, matrices, solving | `solve_linear_system`, `matrix_inverse` |
| 2.4–2.6 Vector spaces, independence, basis/rank | `matrix_rank`, `column_space_basis`, `null_space_basis`, `is_in_span`, `coordinates_in_basis` |
| 2.7–2.8 Linear mappings, affine spaces | `is_affine_independent` |
