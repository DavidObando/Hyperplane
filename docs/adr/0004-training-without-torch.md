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

Regression kernel ridge is capped at 512 examples because of quadratic storage and cubic solves; ridge
retains its 1,000,000-example ceiling. Both require CV folds 2..20, repeats 1..10 and finite positive grids
of 1..32 entries, at most 256 combined settings. Configurations are further bounded to 1024 CV fits
(`settings × folds × repeats`) and 32,000,000 prediction cells (`settings × repeats × examples`).
Request translation rejects fractional/invalid integers rather than silently selecting defaults.

Ridge chooses primal or dual storage by the smaller dimension; dual CV does not allocate a discarded d×d
Gram matrix. Training/CV/optimizer loops cooperatively check cancellation before publishing fitted families.
L-BFGS requires finite initial objectives/gradients and safely rejects nonfinite trials. Temperature fitting
permits negative-infinity class masks, but requires finite unmasked logits and skips zero-probability terms.

Refinement recorded 2026-12-06: [ADR-0010](0010-stable-ridge-solves.md) records stable ridge fallback and
[ADR-0011](0011-centered-platt-calibration.md) records centered Platt persistence. Seeded fits are not a
promise of identical artifacts across releases or platforms: arithmetic/reduction changes can alter
weights, calibration parameters and content-derived family identity. Treat a refit as a new artifact;
loading a compatible saved family does not refit it
([source](https://github.com/DavidObando/Hyperplane/commit/b7cdab5)).

### 2026-12-24 refinement: preserve logit differences

For two equal logits of `1e16`, adding `log(2)` to the maximum before subtracting the target loses
the entire loss. Keep the maximum and the log of the centered exponential sum separate in
[probability primitives](../../src/Hyperplane/Numerics/Prob.gs), linear and residual losses and
gradients, and Noul's abstention odds. [Temperature fitting](../../src/Hyperplane/Heads/HeadBundle.gs)
uses centered, scaled logits for both loss and derivative. Subtract before dividing by temperature,
unless the subtraction overflows and dividing first can recover a finite gap. Negative-infinity masks
remain excluded. This preserves the objective, not the last bits of a refit.
See [regressions](../../test/Hyperplane.Tests/NumericsTests.gs) and the
[Venn linear objective](https://github.com/markrussinovich/venn-vdm/blob/5bf9dbb1de7dca0a662dfda8e41d2458502a3f45/venn/heads/linear_choice.py#L33).

## Consequences

- No ML runtime dependency; the core stays AOT compatible.
- Each new architecture needs its own gradient code and gradient tests.
- Seeded streams differ from numpy's, so fitted weights match Venn's in behaviour but not bit for bit.

## Alternatives considered

- **A general reverse-mode autograd engine.** Rejected for the seed: more code than five fixed architectures
  need, and slower without careful fusion.
- **TorchSharp or ONNX Runtime training.** Rejected: large native dependencies, not AOT friendly.
