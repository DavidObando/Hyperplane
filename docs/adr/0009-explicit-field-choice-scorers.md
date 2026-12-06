# ADR-0009: Explicit field-choice scoring

- **Status**: Accepted
- **Date**: 2026-12-04
- **Phase**: Family extension contract
- **Related**: [DESIGN](../DESIGN.md) §5, [ADR-0003](0003-profiles-tags-and-reader-honesty.md), [PR #82](https://github.com/DavidObando/Hyperplane/pull/82), [PR #93](https://github.com/DavidObando/Hyperplane/pull/93)

## Context

`IChoiceFamily.Fields` declares that a plural state represents one item with several fields, not a batch
of independent items. The single-vector `IChoiceScorer.Logits` contract cannot express this; scoring only
the first row discards information while appearing successful. Index rows remain single-vector items.

## Decision

Add `IFieldChoiceScorer : IChoiceScorer` with `FieldLogits(fields)` returning ordered option logits followed
by the `none` logit. A field family must bind a scorer implementing this interface. DecisionService passes
a copy of all field rows; it never falls back to scoring the first field.

Reject a single-vector state for a field family, plural choice states for a single-vector family, and
field families on IndexApply/index-row paths with `family_state`. A bound scorer lacking the field
interface fails with `family_scorer`. Custom single-vector and field scorers must return exactly K+1 finite
logits; invalid results also fail with `family_scorer`.

This is a custom-family extension seam, not implementation of built-in field-family training. Existing
single-vector families and their generic fallback behavior remain unchanged. Scoped Choice calibration
does not apply to custom/field scorers.

The interface is in [FamilyCommon](../../src/Hyperplane/Families/FamilyCommon.gs); dispatch and validation
are in [DecisionService](../../src/Hyperplane/Decisions/DecisionService.gs).

## Consequences

Custom families can implement real multi-field scoring without changing single-vector clients. Hosts must
implement the explicit interface and retain responsibility for their custom model/scorer behavior.
Previously accepted field families that depended on first-row-only scoring now fail closed.

## Alternatives considered

- **Concatenate or average fields automatically.** Rejected: the service cannot infer a trained representation.
- **Keep using `Logits(fields[0])`.** Rejected: silently ignores the family contract and the other fields.
- **Add built-in field training now.** Deferred: this change defines dispatch, not a new model architecture.
