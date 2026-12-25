# Contributing

Use the pinned SDK/compiler in `global.json`. See [Building](README.md#building) for build, test and
server self-test commands. Run the smallest existing checks covering a change; include relevant parity,
NativeAOT, persistence or concurrency tests when those contracts change.

G# samples in `README.md` use `ansi` fences because GitHub cannot highlight G#. After changing one, run
`python3 scripts/highlight_gsharp.py`. The documentation site has its own [guide](website/README.md).

## Architecture decision records

Include an ADR in the same change when it introduces or changes a lasting decision about public behavior,
API/extension contracts, representations or reader identity, calibration/provenance, persistence/recovery,
concurrency/cancellation, numerical guarantees, dependencies/runtime boundaries, or operational limits.
A bug fix or optimization needs an ADR when it changes one of those contracts, not just because it is large.
Routine refactoring, equivalent optimizations, tests, tooling and dependency bumps that preserve existing
decisions do not need a new ADR; explain that briefly in the PR and cite the governing ADR when relevant.

- Read [DESIGN](docs/DESIGN.md) and the [existing ADRs](docs/adr) first.
- For a new decision, copy [the template](docs/adr/0000-template.md) to the next unused four-digit number
  (`NNNN-short-title.md`). Check for numbering collisions before merging.
- Update an existing ADR for clarifications or compatible refinements. Preserve its original decision/date,
  identify dated refinements and link their source.
- For a replacement or incompatible reversal, add a new ADR; mark the old one
  `Superseded by ADR-NNNN` and link both directions. Do not silently rewrite historical rationale.
- State context, the actual choice, scope, tradeoffs, compatibility/migration and alternatives. Mark status
  and decision date; distinguish measured evidence from guarantees. Link implementation files, related ADRs
  and source commits/issues/PRs. A proposed design is not an accepted implementation.
- Keep directly affected README/DESIGN guidance consistent and make new decisions discoverable from it.

## Review checklist

- [ ] ADR added/updated/superseded, or no-ADR rationale given.
- [ ] Public behavior, legacy compatibility, failure/recovery and numerical/identity implications documented.
- [ ] Implementation and focused tests support the claims; no new guarantees inferred from a benchmark.
- [ ] Relative links/anchors resolve, ADR numbering/status is consistent, and `git diff --check` passes.
