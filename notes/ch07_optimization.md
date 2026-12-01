# Chapter 7 — Continuous Optimization (MML, Part I)

Original summary notes. For the full text, see the official book:
https://mml-book.github.io/ (free PDF for personal use).

## Key definitions

- **Gradient descent.** $x_{t+1}=x_t-\eta\,\nabla f(x_t)$. Converges for
  smooth convex $f$ with a small enough step; too large a step diverges,
  too small a step crawls. The step size should scale like $1/L$ where $L$
  is the Lipschitz constant of the gradient.
- **Constrained optimization and Lagrange multipliers.** Minimise $f(x)$
  subject to $g(x)=0$: at an optimum, $\nabla f(x)=\lambda\,\nabla g(x)$
  for some $\lambda$ — the gradients are parallel, so no feasible
  direction decreases $f$. With $Ax=b$ and quadratic $f$, this is a linear
  (KKT) system.
- **Convex optimization.** $f$ is convex if its epigraph is convex, or
  $f(\theta x+(1-\theta)y)\le\theta f(x)+(1-\theta)f(y)$. For smooth $f$,
  convexity $\iff$ Hessian positive semidefinite everywhere. For convex
  problems every local minimum is global, and gradient descent works.
- **Momentum and Adam.** Momentum averages past gradients to damp
  oscillations in narrow valleys. Adam adapts a per-coordinate step from
  running averages of the gradient and its square, with bias correction.
- **Line search.** Choose the step by Armijo backtracking: shrink $\alpha$
  until $f(x+\alpha d)\le f(x)+c\,\alpha\,\nabla f(x)^\top d$.
- **Newton's method.** $x_{t+1}=x_t-[\nabla^2 f(x_t)]^{-1}\nabla f(x_t)$:
  minimise the local quadratic model. Quadratic convergence near a
  minimum, but needs a positive-definite Hessian and a linear solve.

## Worked example

Minimise $f(x)=\tfrac12 x^\top Q x + c^\top x$ subject to $Ax=b$. The KKT
system $\begin{pmatrix}Q&A^\top\\A&0\end{pmatrix}
\begin{pmatrix}x\\\lambda\end{pmatrix}=\begin{pmatrix}-c\\b\end{pmatrix}$
gives the optimum directly — no iteration needed for a quadratic.

## Common pitfalls

- Gradient descent on an ill-conditioned quadratic (condition number
  $\kappa$) zig-zags; the error shrinks like $((\kappa-1)/(\kappa+1))^t$.
- Newton with a non-PSD Hessian can step *uphill* — check or regularise.
- Lagrange multipliers give stationary points, not automatically minima;
  check second-order conditions / convexity.
- Projected gradient descent only works if the projection is cheap
  (a box, a ball); for general constraints use Lagrange / penalties.
- Adam's bias correction matters in the first few steps; without it the
  early steps are far too small.

## Assignment coverage (F07, `f07_optimization.py`)

| MML section | Functions |
|---|---|
| 7.1 Gradient descent | `gradient_descent`, `gradient_descent_momentum`, `adam`, `backtracking_line_search`, `newton_method` |
| 7.2 Constrained / Lagrange | `lagrange_equality_quadratic`, `projected_gradient_descent_box` |
| 7.3 Convex optimization | `is_positive_semidefinite` |
