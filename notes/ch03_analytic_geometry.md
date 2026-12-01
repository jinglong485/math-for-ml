# Chapter 3 — Analytic Geometry (MML, Part I)

Original summary notes. For the full text, see the official book:
https://mml-book.github.io/ (free PDF for personal use).

## Key definitions

- **Norm.** $\|x\|_p$ measures length. $\|x\|_1=\sum|x_i|$,
  $\|x\|_2=\sqrt{\sum x_i^2}$, $\|x\|_\infty=\max_i|x_i|$.
  Norms are positive definite, homogeneous, and satisfy the triangle inequality.
- **Inner product.** $\langle x,y\rangle = x^\top y$ in $\mathbb{R}^n$; symmetric,
  bilinear, positive definite. It induces a norm, $\|x\|=\sqrt{\langle x,x\rangle}$.
- **Length and distance.** $\|x-y\|$ is the distance between $x$ and $y$.
- **Angle.** $\cos\theta = \langle x,y\rangle/(\|x\|\|y\|)$, $\theta\in[0,\pi]$.
- **Orthonormal basis.** Vectors that are mutually orthogonal and unit length.
  Coordinates in such a basis are just inner products: $x_i=\langle x, e_i\rangle$.
- **Orthogonal complement.** $U^\perp=\{x:\langle x,u\rangle=0\ \forall u\in U\}$.
  $\mathbb{R}^n = U \oplus U^\perp$ and $\dim U + \dim U^\perp = n$.
- **Inner product of functions.** $\langle f,g\rangle=\int f(x)g(x)\,dx$ (and
  $\sum$ for sequences) — the same geometry, in infinite dimensions.
- **Orthogonal projection.** The closest point in a subspace $U$ to $x$;
  the residual $x-\pi_U(x)$ is orthogonal to $U$. For an orthonormal basis
  $Q$, $\pi_U(x)=QQ^\top x$.
- **Rotations.** Length- and angle-preserving linear maps with determinant
  $+1$. In 2-D, $R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\
  \sin\theta&\cos\theta\end{pmatrix}$; in 3-D, rotation about a unit axis
  $u$ by $\theta$ (Rodrigues' formula).

## Worked example

Project $b=(1,1,1)^\top$ onto the line through $a=(1,2,2)^\top$:
$\pi(b)=\frac{\langle a,b\rangle}{\langle a,a\rangle}a=\frac{5}{9}(1,2,2)^\top$.
Check: $b-\pi(b)$ is orthogonal to $a$ (their inner product is $0$).

## Common pitfalls

- The angle formula breaks numerically when $\cos\theta$ rounds slightly
  outside $[-1,1]$ — clip it before `arccos`.
- A projection needs an *orthonormal* basis for the simple $QQ^\top x$
  formula; with a general basis you must solve a normal-equations system.
- Orthogonal $\neq$ orthonormal: orthogonal vectors can have any length.
- Rotations preserve lengths, so a rotation matrix has orthonormal columns
  and determinant $+1$; determinant $-1$ is a reflection.

## Assignment coverage (F03, `f03_analytic_geometry.py`)

| MML section | Functions |
|---|---|
| 3.1–3.4 Norms, inner products, lengths/distances, angles | `vector_norm`, `inner_product`, `distance`, `angle_between` |
| 3.5–3.6 Orthonormal basis, orthogonal complement | `gram_schmidt`, `orthogonal_complement_basis` |
| 3.7–3.8 Inner product of functions, projections | `project_onto_subspace` |
| 3.9 Rotations | `rotation_matrix_2d`, `rotation_matrix_3d` |
