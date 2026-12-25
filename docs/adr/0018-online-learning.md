# ADR-0018: Separate incremental fitting, publication and monitoring

- **Status**: Accepted
- **Date**: 2026-12-24
- **Phase**: Online learning
- **Related**: [ADR-0004](0004-training-without-torch.md), [ADR-0005](0005-persistence-format.md), [Learning guide](../LEARNING.md)
- **Implementation**: [Trainer](../../src/Hyperplane/Families/OnlineChoiceTrainer.gs), [evaluation](../../src/Hyperplane/Outcomes/OffPolicy.gs), [drift](../../src/Hyperplane/Space/PopulationDriftMonitor.gs)

## Context

Labels can arrive after serving starts. Replaying a growing history through the batch fitter would require unbounded storage and repeat cross-validation. Mutating registered parameters would invalidate cached identities, bound scorers and calibration. Logged outcomes and changes in the input distribution can inform deployment, but neither is a supervised Choice label.

## Decision

Use single-writer, constant-rate softmax SGD over unit vectors with a fixed label set. Keep weights and intercepts in float64. An immutable snapshot exports detached built-in linear families for explicit publication through `DecisionService.CommitFamily`. Reuse the registry's existing weight format and reload path. Store algorithm, rate, update count and scoring identity in a checksummed `online` report entry; never present this metadata as verified batch training, a reader binding, or calibration.

Estimate IPS, self-normalized IPS and effective sample size separately from sampled action propensities and observed outcomes. Reject detectable support violations. Monitor input drift via an explicitly tested rolling window against a fixed reference using the existing permutation MMD test. Keep all three operations in managed G#.

### 2026-12-24 refinement: off-policy arithmetic

The [weight-ratio](https://github.com/DavidObando/Hyperplane/pull/115#discussion_r5051190522) and
[reward-sum](https://github.com/DavidObando/Hyperplane/pull/115#discussion_r5051190550) cases show why
normalizing weights alone is insufficient. Keep that normalization for effective sample size. For IPS
and SNIPS, first find the largest combined binary exponent of a nonzero weight and reward. Accumulate
the scaled products with compensation in a second pass, then divide before restoring the exponent.
This costs a second traversal but no per-row storage. Reject unrepresentable estimates and mixed-sign
sums where a scaled product disappears instead of silently reporting zero. See the
[regression tests](../../test/Hyperplane.Tests/OnlineLearningTests.gs).

Follow-up, 2026-12-24: one compensation term can itself lose a residual when several scales cancel.
Like [Venn's `fsum` reduction](https://github.com/markrussinovich/venn-vdm/blob/5bf9dbb1de7dca0a662dfda8e41d2458502a3f45/venn/offpolicy.py#L66),
retain [non-overlapping partials](../../src/Hyperplane/Numerics/Prob.gs) for the scaled numerator.
Use the same reduction for means containing both signs, including live outcome evidence and training
baselines. This trades extra arithmetic for preserving small terms without retaining the full history.
Products still round to float64; this is not arbitrary-precision arithmetic.

## Consequences

Training memory is independent of stream length. Existing readers of linear families can score checkpoints. Serving changes only on commit, and callers own synchronization, input offsets and deployment criteria. SGD is order-sensitive. A checksum is not authentication. Sampled actions cannot establish full policy support, and repeated drift tests require a caller-defined false-alarm policy.

## Alternatives considered

Batch refitting changes cost with history length. A custom mutable family would bypass built-in snapshot isolation and identity handling. Automatically promoting models on drift would confuse input changes with evidence that a replacement improves decisions.
