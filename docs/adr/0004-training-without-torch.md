# ADR-0004: Training without PyTorch

- **Status**: Accepted
- **Date**: 2026-11-26
- **Phase**: Seed
- **Related**: `docs/DESIGN.md` §5

## Context

Venn trains families with PyTorch (autograd, L-BFGS, AdamW). Hyperplane must train the same small architectures
in pure managed code: multinomial logistic regression, ridge and kernel ridge, rank-r bilinear scorers, hidden-64
MLPs and the abstention residual.

## Decision

Use hand-written forward and backward passes for each fixed architecture, in float64, with in-house optimizers:
L-BFGS with strong-Wolfe line search (logistic regression, temperature fits), AdamW (bilinear and residual
families) and Cholesky solves (ridge, kernel ridge). Gradients are checked against PyTorch-generated fixtures to
1e-6. Randomness (splits, folds, episodes, initialization) comes from a seeded `Rng`, so fits are reproducible.
Cross-validation folds may run in parallel because each fold has its own seed.

## Consequences

- No ML runtime dependency; the core stays AOT compatible.
- Each new architecture needs its own gradient code and gradient tests.
- Seeded streams differ from numpy's, so fitted weights match Venn's in behaviour but not bit for bit.

## Alternatives considered

- **A general reverse-mode autograd engine.** Rejected for the seed: more code than five fixed architectures
  need, and slower without careful fusion.
- **TorchSharp or ONNX Runtime training.** Rejected: large native dependencies, not AOT friendly.
