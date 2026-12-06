# ADR-0010: Stable ridge solves without changing the penalty

- **Status**: Accepted
- **Date**: 2026-12-05
- **Phase**: Managed regression training
- **Related**: [DESIGN](../DESIGN.md) §5, §7, [ADR-0004](0004-training-without-torch.md), [PR #86](https://github.com/DavidObando/Hyperplane/pull/86)

## Context

Ridge normal equations square the centered design matrix's condition number. With small positive penalties
and rank-deficient data, Cholesky or Gram eigendecomposition can produce unstable results. Extended ridge CV
also previously used a d×d primal solve even when there were far fewer training rows than columns.
The chosen penalty is part of the requested model, so increasing it to hide numerical failure is not neutral.

## Decision

Use the smaller primal/dual dimension in ridge fitting and CV, including `ChooseExtended`. Reuse fold
preprocessing/decomposition across the alpha grid; the dual route does not allocate a discarded d×d Gram.

Use one-sided Jacobi SVD of centered columns for primal fitting/CV when the penalty is weak relative to the
centered squared Frobenius norm; the corresponding wide-data route orthogonalizes centered rows.
The weak-penalty threshold is `alpha <= sqrt(machine epsilon) * squared Frobenius norm`.
Failed/nonfinite primal Cholesky results also use SVD; the dual path retains its nonfinite-result fallback.

Keep the supplied alpha unchanged. Apply the ridge gain `sigma / (sigma² + alpha)` in resolved singular
directions and discard only numerically unresolved directions. Column SVD uses a rotation-tracked per-column
rank tolerance; the row path uses `machine epsilon * max(rows, columns) * FrobeniusNorm`.
Recover the unpenalized intercept from the centering means. A bounded Jacobi iteration that does not converge
fails rather than publishing a spurious fit.

Implementation: [RegressionFamily](../../src/Hyperplane/Families/Regression.gs).

## Consequences

Wide and ill-conditioned fits are more stable without altering regularization or adding a native dependency.
Weak-penalty fits pay for SVD and maintain two managed decomposition paths. Numerical fitted values and
selected CV settings can differ from older releases even with the same seed; existing compatible saved
families are loaded, not refitted. Regression tests cover primal/dual, extended CV and degenerate data.

## Alternatives considered

- **Floor alpha or add diagonal jitter.** Rejected: changes the requested regularization.
- **Always form the primal Gram matrix.** Rejected: unnecessary memory/work for wide data and poor conditioning.
- **Use SVD for every fit or add a native solver.** Not chosen: retain the cheaper normal path and managed core.
