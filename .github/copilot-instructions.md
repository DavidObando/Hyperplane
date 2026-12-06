# Repository change policy

Follow [CONTRIBUTING.md](../CONTRIBUTING.md), especially its ADR policy and review checklist.
Read [DESIGN](../docs/DESIGN.md) and [existing ADRs](../docs/adr) before changing a lasting contract.

Include ADR documentation in the same change for architectural or important behavioral decisions:
public API/extension contracts, vector/reader identity, calibration/provenance, persistence/recovery,
concurrency/cancellation, numerical guarantees, runtime/dependency boundaries and operational limits.
Apply this threshold to fixes and optimizations too. Routine equivalent refactors, tests, tooling and
dependency bumps need only a brief no-ADR rationale in the change summary when they preserve these decisions.

Use [the ADR template](../docs/adr/0000-template.md) and the next unused four-digit number for new decisions.
Update existing ADRs for compatible clarifications/refinements, with dated source links. Supersede rather
than rewrite a replaced decision; link old and new records both ways. Document scope, tradeoffs,
compatibility/migration and source commits/issues/PRs, and update affected README/DESIGN links.

Before finishing, check documentation against implementation, run focused relevant existing tests for code
changes, verify document links/anchors and `git diff --check`, and report ADR coverage or the no-ADR rationale.
Documentation-only changes do not require builds or dependency installation.
