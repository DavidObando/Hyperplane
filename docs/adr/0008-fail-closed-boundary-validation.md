# ADR-0008: Fail-closed input and artifact boundaries

- **Status**: Accepted
- **Date**: 2026-12-05
- **Phase**: Contracts and persistence
- **Related**: [DESIGN](../DESIGN.md) §3–5, [ADR-0003](0003-profiles-tags-and-reader-honesty.md), [ADR-0005](0005-persistence-format.md), [PR #79](https://github.com/DavidObando/Hyperplane/pull/79), [PR #80](https://github.com/DavidObando/Hyperplane/pull/80), [PR #81](https://github.com/DavidObando/Hyperplane/pull/81), [PR #88](https://github.com/DavidObando/Hyperplane/pull/88), [PR #89](https://github.com/DavidObando/Hyperplane/pull/89), [PR #90](https://github.com/DavidObando/Hyperplane/pull/90), [PR #92](https://github.com/DavidObando/Hyperplane/pull/92), [PR #93](https://github.com/DavidObando/Hyperplane/pull/93)

## Context

A valid JSON document or matching checksum does not establish that an input is usable. Ambiguous state
objects, overflowed tensor sizes, inconsistent model shapes and invalid cached vectors can otherwise reach
scoring or allocation. Treating all load failures as corruption would also destroy usable artifacts when
the configured reader or head is incompatible.

## Decision

Validate the represented contract at each public or stored-data boundary, rather than silently selecting
an input, coercing dimensions or propagating invalid numbers:

- Reject multiple state keys (`text`, `texts`, `vector`, `vectors`, `index_ref`) with `state_shape`,
  including before outcome dispatch. Media remains unsupported. This does not prohibit descriptive option
  text accompanying a supplied option vector.
- Validate finite values, dimensions, label indices and required nondegenerate data in geometry, outcome
  and training APIs. Preserve explicit feature-vector zero semantics; do not impose a universal zero ban.
  Reserve `none` for abstention and honor the nearest-reference confidence threshold.
- Safetensors parsing uses exact integer dimensions/offsets and checks payload bounds, shape products and
  allocation sizes before conversion. Encoding rejects inconsistent shapes and duplicate/reserved names.
  Built-in model loaders additionally validate tensor lengths, finite parameters, positive temperatures,
  ordered labels and agreement with the stored tag. Checksums remain necessary, not sufficient.
- Family generations resolve only to safe basenames within the store directory. Replacement can recover
  from an unreadable/corrupt previous manifest; cleanup cannot follow its arbitrary generation path.
  Continue ADR-0005's distinction between confirmed corruption (quarantine) and configuration/I/O failures
  (preserve and skip), including legacy residual fallback-head incompatibility.
- Cache files with wrong length, nonfinite or near-zero vectors are misses, not evidence. Atomic cache
  writes clean up staging files. Outcome exports copy vectors; searches validate queries and allow `k = 0`.
  Warm starts require the same option vectors and compatible state dimensions.
- Download head files into unique staging files, validate pinned hashes and the manifest against the
  complete staged/existing set before replacing live files, and clean up on failure.

The implementation spans [state dispatch](../../src/Hyperplane/Decisions/DecisionService.gs),
[safetensors](../../src/Hyperplane/Heads/SafeTensors.gs),
[family storage](../../src/Hyperplane/Families/FamilyStore.gs) and
[head downloads](../../src/Hyperplane/Heads/HeadBundle.gs).

### 2026-12-24 refinement: direct statistical helpers

The [ECE helpers](../../src/Hyperplane/Families/FamilyCommon.gs) reject empty or misaligned rows,
out-of-range probabilities and labels, invalid bin or bootstrap counts, and misaligned resampling
groups. [Advantage weights](../../src/Hyperplane/Families/OutcomeHead.gs) require aligned finite data,
a training slice, a known goal, a positive finite clip and finite float32 output. Invalid direct calls
raise `ArgumentException` rather than reporting a misleading metric or silently treating a typo as
minimization. This extends the checks in
[Venn's numerical validation change](https://github.com/markrussinovich/venn-vdm/pull/43).

## Consequences

Valid inputs and supported legacy formats remain usable; malformed inputs that previously reached inference
now fail explicitly. Recoverable cache entries can be recomputed, and one corrupt family need not block startup.
Validation costs work at boundaries. Some old but intrinsically invalid files are no longer loadable.
Head replacement is per-file rename, not an atomic transaction across the whole bundle; validation failure
before publication preserves live files, but a publication I/O failure can still leave a partial replacement.

## Alternatives considered

- **Trust JSON/checksums or take the first state key.** Rejected: syntactic integrity is not semantic validity.
- **Clamp, reshape or normalize away invalid data.** Rejected: this silently changes the caller's model/input.
- **Quarantine every exception.** Rejected: incompatible configuration and transient access failures are not
  proof that persisted data is corrupt.
