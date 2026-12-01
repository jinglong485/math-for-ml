# Chapter 5 — Vector Calculus (MML, Part I)

Original summary notes. For the full text, see the official book:
https://mml-book.github.io/ (free PDF for personal use).

## Key definitions

- **Differentiation.** $f'(x)=\lim_{h\to0}(f(x+h)-f(x))/h$. The central
  difference $(f(x+h)-f(x-h))/(2h)$ is a much better numerical check
  ($O(h^2)$ error instead of $O(h)$).
- **Partial derivatives and gradients.** For $f:\mathbb{R}^n\to\mathbb{R}$,
  $\nabla f = (\partial f/\partial x_1,\dots,\partial f/\partial x_n)^\top$
  points in the direction of steepest ascent.
- **Gradients of vector-valued functions.** The Jacobian
  $J_{ij}=\partial f_i/\partial x_j$; the chain rule is matrix
  multiplication of Jacobians.
- **Gradients of matrices.** $\nabla_X f$ has the *shape of $X$* (the
  convention used throughout this repo). E.g. $\nabla_X \operatorname{tr}(AXB)
  = A^\top B^\top$, $\nabla_X \log\det X = X^{-\top}$.
- **Useful identities.** $\nabla_x (a^\top x)=a$,
  $\nabla_x (x^\top A x)=(A+A^\top)x$ ($=2Ax$ if $A$ symmetric),
  $\nabla_x \|x\|^2 = 2x$.
- **Backpropagation and autodiff.** Reverse-mode differentiation: push a
  gradient backwards through a computation graph, applying the chain rule
  at each node. Cost is one forward + one backward pass, independent of
  the number of parameters.
- **Higher-order derivatives.** The Hessian $\nabla^2 f$ is the matrix of
  second partials; symmetric for smooth $f$. It describes curvature.
- **Taylor series.** $f(x)\approx f(x_0)+\nabla f(x_0)^\top(x-x_0)+
  \frac12 (x-x_0)^\top \nabla^2 f(x_0)(x-x_0)$ — the basis of Newton's method
  and of most optimisation theory.

## Worked example

$f(x)=\tfrac12 x^\top A x + b^\top x$ with symmetric $A$ has
$\nabla f(x)=Ax+b$ and $\nabla^2 f(x)=A$. Check numerically: the central
difference of $f$ at a random $x$ agrees with $Ax+b$ to $\sim10^{-8}$.

## Common pitfalls

- Jacobian shape conventions differ between books (numerator vs
  denominator layout). This repo always uses "gradient has the shape of
  the variable".
- Forward differences are a poor gradient check; always use central
  differences, and pick $h\sim10^{-6}$ (too small and rounding dominates).
- Forgetting the $1/2$ in the Taylor second-order term, or the transpose
  in $\nabla_X \operatorname{tr}(X^\top A)$.
- In backprop, $dW = dy\,x^\top$ has the shape of $W$ — check shapes first,
  values second.

## Assignment coverage (F05, `f05_vector_calculus.py`)

| MML section | Functions |
|---|---|
| 5.1–5.2 Differentiation, partials/gradients | `numerical_gradient`, `gradient_quadratic` |
| 5.3–5.5 Vector/matrix gradients, identities | `numerical_jacobian`, `hessian_quadratic`, `gradient_logistic_loss`, `jacobian_tanh` |
| 5.6 Backprop / autodiff | `backprop_affine` |
| 5.7–5.8 Higher order, Taylor | `taylor_second_order` |
