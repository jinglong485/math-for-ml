# Foundations — Assignments (MML Part I, Chapters 2–7)

Six assignments, one per chapter of Part I of *Mathematics for Machine
Learning* (Deisenroth, Faisal & Ong). Each file in
`foundations_assignments/` contains 7–9 functions to implement; every
function's docstring states the textbook section, the formula, its
arguments, return value and the errors it must raise. The docstrings are
the specification — if a test seems wrong, re-read the docstring.

## Rules

* **No `numpy.linalg`, no `scipy`, no `sklearn`/`torch`/`jax`/`tensorflow`**
  inside `foundations_assignments/`. The tests check your source and also
  make every `numpy.linalg` function raise while your code runs.
* In F02, `dot` and `matmul` must use loops only (no `@`, `np.dot`,
  `np.matmul`, `np.inner`, `np.einsum`). From F03 on, `@` is allowed.
* Only `numpy`, `pytest` (and `matplotlib`, for your own experiments) are
  available. Deterministic tests use seeded RNGs and `pytest.approx` /
  `np.allclose`.

## F02 — Linear Algebra (Ch. 2, 15 points)

`f02_linear_algebra.py`

| Function | What to implement |
| --- | --- |
| `dot(u, v)` | Dot product, loops only; `ValueError` on length mismatch. |
| `matmul(A, B)` | Matrix product, loops only; `ValueError` on inner-dimension mismatch. |
| `solve_linear_system(A, b)` | `A x = b` by Gaussian elimination with partial pivoting; `ValueError` if singular or shapes mismatch. |
| `matrix_inverse(A)` | `A^{-1}` by Gauss-Jordan on `[A \| I]`; `ValueError` if singular. |
| `matrix_rank(A, tol=1e-10)` | Rank via row-echelon form. |
| `column_space_basis(A)` | Independent columns of `A` (pivot columns), shape `(m, k)`. |
| `null_space_basis(A, tol=1e-10)` | Basis for `{x : A x = 0}` via RREF and free variables; `(n, 0)` if trivial. |
| `is_in_span(v, vectors)` | Whether `v` is a linear combination of the vectors (columns of a matrix, or a list). |
| `coordinates_in_basis(v, basis)` | Solve `v = B c`; `ValueError` if the basis is not square or is singular. |
| `is_affine_independent(points)` | Points (rows) are affinely independent iff the differences from the first point are linearly independent. |

## F03 — Analytic Geometry (Ch. 3, 15 points)

`f03_analytic_geometry.py`

| Function | What to implement |
| --- | --- |
| `vector_norm(x, p=2)` | p-norm for `p` in `{1, 2, inf}`; stable 2-norm (scale by `max\|x\|`); `ValueError` otherwise. |
| `inner_product(u, v)` | `<u, v> = sum u_i v_i`. |
| `distance(u, v)` | Euclidean distance `||u - v||_2`. |
| `angle_between(u, v)` | Angle in `[0, pi]`; clip the cosine to `[-1, 1]`; `ValueError` for a zero vector. |
| `gram_schmidt(vectors)` | Modified Gram-Schmidt; `(n, k)` orthonormal columns; `ValueError` if dependent. |
| `project_onto_subspace(v, basis)` | Orthonormalise the basis first, then `Q Q^T v`. |
| `orthogonal_complement_basis(A)` | Basis for `{x : A x = 0}` (null space of `A`). |
| `rotation_matrix_2d(theta)` | `[[cos, -sin], [sin, cos]]`. |
| `rotation_matrix_3d(axis, theta)` | Rodrigues' formula; `ValueError` for a zero axis. |

## F04 — Matrix Decompositions (Ch. 4, 20 points)

`f04_matrix_decompositions.py`

| Function | What to implement |
| --- | --- |
| `determinant(A)` | By elimination (LU with partial pivoting): sign × product of pivots. |
| `matrix_trace(A)` | `sum_i A_ii`. |
| `eigenvalues_symmetric(A)` | Jacobi iteration; sorted descending. |
| `eigendecomposition_symmetric(A)` | `(w, V)`, `A = V diag(w) V^T`, `w` descending, `V` orthonormal columns. |
| `cholesky(A)` | Lower `L` with `A = L L^T`; `ValueError` if not SPD. |
| `svd_from_scratch(A)` | `(U, s, Vt)` via eigendecomposition of `A^T A` (or `A A^T` if wide); `s` descending, tiny values zeroed. |
| `low_rank_approximation(A, k)` | Best rank-`k` approximation (Eckart–Young); `ValueError` if `k` out of range. |
| `solve_via_cholesky(A, b)` | Forward/back substitution after Cholesky. |
| `matrix_condition_number(A)` | `s_max / s_min`; `inf` if singular. |

## F05 — Vector Calculus (Ch. 5, 20 points)

`f05_vector_calculus.py`

| Function | What to implement |
| --- | --- |
| `numerical_gradient(f, x, h=1e-6)` | Central differences, `(f(x+h e_i) - f(x-h e_i)) / 2h`. |
| `numerical_jacobian(f, x, h=1e-6)` | Central differences, `J_ij = d f_i / d x_j`. |
| `gradient_quadratic(A, b, x)` | Gradient of `0.5 x^T A x + b^T x`: `A x + b` (`A` symmetric). |
| `hessian_quadratic(A, b, x)` | Hessian of the same quadratic: `A`. |
| `gradient_logistic_loss(X, y, w)` | Gradient of mean logistic loss, `X^T (p - y) / n`, stable sigmoid, `y` in `{0, 1}`. |
| `jacobian_tanh(x)` | `diag(1 - tanh(x)^2)`. |
| `backprop_affine(dy, W, x, b)` | For `y = W x + b`: `(dW, dx, db) = (dy x^T, W^T dy, dy)`. |
| `taylor_second_order(f0, grad, hess, x0, x)` | `f0 + grad·(x-x0) + 0.5 (x-x0)^T Hess (x-x0)`. |

## F06 — Probability & Distributions (Ch. 6, 15 points)

`f06_probability.py`

| Function | What to implement |
| --- | --- |
| `gaussian_pdf(x, mu=0.0, sigma=1.0)` | Univariate Gaussian density; `ValueError` if `sigma <= 0`. |
| `multivariate_gaussian_pdf(x, mu, cov)` | Density via own elimination (det/inverse); `ValueError` if `cov` is not square/SPD. |
| `gaussian_log_pdf(x, mu, sigma)` | Log-density; `ValueError` if `sigma <= 0`. |
| `sample_gaussian(mu, sigma, n, seed=0)` | `n` samples via `default_rng(seed)`. |
| `beta_posterior(alpha, beta, successes, trials)` | Conjugate update: `(alpha + s, beta + trials - s)`. |
| `log_sum_exp(a)` | Stable: `m + log(sum exp(a - m))`, `m = max(a)`. |
| `kl_gaussian_1d(mu1, sig1, mu2, sig2)` | `log(sig2/sig1) + (sig1^2 + (mu1-mu2)^2)/(2 sig2^2) - 1/2`. |
| `empirical_mean_cov(X)` | Mean and unbiased (`n-1`) sample covariance, rows are samples. |
| `change_of_variables_logpdf(logp_x, x, a, b)` | For `Y = aX + b`: `logp_x - log\|a\|`; `ValueError` if `a == 0`. |

## F07 — Continuous Optimization (Ch. 7, 15 points)

`f07_optimization.py`

| Function | What to implement |
| --- | --- |
| `gradient_descent(f, grad, x0, lr=0.1, n_iter=100)` | `x <- x - lr·grad(x)`; returns `(x, history)` where `history` is the `(n_iter+1, d)` array of iterates, `history[0] = x0`. |
| `gradient_descent_momentum(...)` | `v <- momentum·v - lr·grad(x); x <- x + v`; same history convention. |
| `adam(f, grad, x0, lr=0.01, n_iter=100, beta1=0.9, beta2=0.999, eps=1e-8)` | Adam with bias correction; same history convention. |
| `newton_method(f, grad, hess, x0, n_iter=50, tol=1e-10)` | `x <- x - H^{-1} g`, Hessian system solved by own elimination; stops early when `||g||_inf < tol` (later history rows repeat the final point). |
| `backtracking_line_search(f, grad, x, direction, alpha0=1.0, rho=0.5, c=1e-4)` | Shrink `alpha` by `rho` until the Armijo condition holds. |
| `lagrange_equality_quadratic(Q, c, A, b)` | Minimise `0.5 x^T Q x + c^T x` s.t. `A x = b` via the KKT system; returns `(x, lam)`. |
| `projected_gradient_descent_box(f, grad, x0, lo, hi, lr=0.1, n_iter=100)` | `x <- clip(x - lr·grad(x), lo, hi)`; same history convention. |
| `is_positive_semidefinite(A, tol=1e-10)` | True iff all Jacobi eigenvalues are `>= -tol`. |

## Lab

`../lab/foundations_scratch.py` contains reference implementations of the
same ideas, organised by chapter, and `../lab/demos/` has two runnable
demos per chapter (`d02_solve.py`, `d02_rank.py`, `d03_gram_schmidt.py`,
`d03_rotation.py`, `d04_cholesky.py`, `d04_svd.py`, `d05_gradcheck.py`,
`d05_backprop.py`, `d06_gaussian.py`, `d06_bayes.py`,
`d07_gradient_descent.py`, `d07_lagrange.py`). Run them all with
`python run_demos.py` in `../lab/`; each demo prints a check against
`np.linalg` where applicable.
