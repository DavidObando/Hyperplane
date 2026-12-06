# ADR-0002: venn-1 head parity, download and integrity

- **Status**: Accepted
- **Date**: 2026-11-26
- **Phase**: Seed
- **Related**: `docs/DESIGN.md` §2, §7

## Context

Venn's generic head (`markrussinovich/venn-1`) is a 3 MB `CosineAbstention` model. Redistribution is permitted,
but the head is versioned on Hugging Face and tied to a specific reader revision. Hyperplane needs the same
numbers as Venn to be a faithful port.

## Decision

- Implement the head forward pass exactly (centering prewarm, cosine/temperature logits, exact-erf GELU
  abstention MLP, Venn's probability rules) and test it against fixtures produced by Venn's Python code.
- Do not commit or package the weights. `HeadDownloader` fetches `universal.safetensors`, `config.json` and
  `manifest.json` from a pinned revision into a user cache on request (`hyperplane-server download-head`,
  `--download-head`), never at build time.
- `HeadBundle.Load` requires config and weights in the manifest, verifies every listed file by SHA-256,
  and checks the reader pin in the verified config. The manifest is not itself a trust anchor.
- `HeadBundle.Heuristic` is a no-weights fallback using the published baseline constants. Its answers are always
  `calibrated: false`.
- An optional test runs against the real head when `HYPERPLANE_VENN1_DIR` is set.

Refinement recorded 2026-12-05: downloads validate the complete staged/existing artifact set before
replacing live files, using unique staging files and cleanup on failure
([PR #92](https://github.com/DavidObando/Hyperplane/pull/92),
[ADR-0008](0008-fail-closed-boundary-validation.md)). Publication is per-file replacement, not an atomic
whole-directory transaction.

## Consequences

- Parity is testable in CI without network access, using a tiny synthetic head.
- First use with the real head needs a download; offline users pass `--head-dir`.
- A new head revision is a deliberate code change (new pin and hashes).

## Alternatives considered

- **Ship the head in the NuGet package.** Rejected: model updates would force library releases, and weights in
  packages are hard to audit.
- **Convert the head to a custom format.** Rejected: safetensors is simple to parse without reflection.
