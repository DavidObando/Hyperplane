# ADR-0011: Persist centered Platt calibration

- **Status**: Accepted
- **Date**: 2026-12-04
- **Phase**: Calibration numerics and identity
- **Related**: [DESIGN](../DESIGN.md#scoped-calibration) §5, [ADR-0004](0004-training-without-torch.md), [ADR-0005](0005-persistence-format.md), [PR #85](https://github.com/DavidObando/Hyperplane/pull/85)

## Context

Binary scores may have a large common offset but small useful variation. Scaling only by absolute magnitude
can make Platt optimization poorly conditioned, and evaluating `slope * score + intercept` can lose the
variation through cancellation. Converting a stable fitted model back to those two coefficients alone
would reintroduce the problem after persistence.

## Decision

Center and standardize finite fitting scores before L-BFGS optimization. Preserve both the public slope
and intercept and an internal centered representation:
`sigmoid(slope * (score - center) + centered_intercept)`, where
`intercept = centered_intercept - slope * center`.

Scoped Platt records persist optional `center` and `centered_intercept` together. Loading checks finite
values, requires the Platt method and verifies exact consistency with the stored slope/intercept.
Serving uses the centered representation when present; calibrated scorer identity includes these parameters.
Uncentered legacy records and directly constructed `PlattModel(slope, intercept)` retain their old formula.
The version 2 calibration envelope is unchanged.

Both classes, varying scores and overlapping class score ranges remain required; centering is not
regularization and does not create a finite optimum for separated data. Scoped fitting still excludes
none targets and preserves the original none probability when splitting the remaining binary mass.

Implementation: [CalibrationTools](../../src/Hyperplane/Numerics/CalibrationTools.gs) and
[scoped records](../../src/Hyperplane/Decisions/DecisionService.gs).

## Consequences

Calibration on large-offset scores is stable across save/load. New centered records have different scorer
identities, even when their probabilities closely agree with older fits. Current code reads old records;
older implementations that ignore the added fields cannot reproduce the centered evaluation accurately.
Independent report data, not numerical conditioning, determines the calibrated flag.

## Alternatives considered

- **Persist only slope/intercept.** Rejected: loses the stable evaluation after reload.
- **Normalize only by maximum absolute score.** Rejected: hides small variation under a large offset.
- **Add regularization to obtain finite coefficients for separated data.** Not chosen: changes the fitting objective.
