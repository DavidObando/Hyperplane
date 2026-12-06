# ADR-0014: Separate native packing capacity from per-input context

- **Status**: Accepted
- **Date**: 2026-12-05
- **Phase**: Cider reader batching
- **Related**: [Cider guide](../../src/Hyperplane.Cider/README.md#native-packing-experimental-explicitly-opt-in), [ADR-0003](0003-profiles-tags-and-reader-honesty.md), [ADR-0013](0013-snapshot-reads-and-request-batching.md), [PR #94](https://github.com/DavidObando/Hyperplane/pull/94), [PR #95](https://github.com/DavidObando/Hyperplane/pull/95), [PR #100](https://github.com/DavidObando/Hyperplane/pull/100)

## Context

Several isolated sequences can share a native evaluation, but their aggregate token budget need not equal
one input's context window. Increasing `nCtx` merely to pack more rows changes truncation semantics.
Batching also must not invent per-row token metadata from aggregate counts.

## Decision

Keep single-sequence behavior by default (`maxSequencesPerBatch = 1`). Packing overloads of `FromGguf`
accept `nBatch`: zero keeps the legacy `nCtx` allocation; nonzero requires packing and
`nCtx <= nBatch <= 16384`. Use Cider's `LlamaEmbeddingCapacityOptions` for aggregate allocation while per-row
truncation/rejection stays bound to `nCtx`. Expanded native capacity is experimental and cannot assert venn-1.

Pin the requested sequence cap, native capability and reported `EmbeddingCapacity` in the reader identity
and configuration-bound packed profile, including requested/actual context and batch budgets, expansion
status and architecture. Validate capacity in returned batches and at idle native checks; observed drift
fails with `reader_provenance` and requires recreating the reader. Coordinate idle checks with embedding
admission so submissions do not wait on a live-capacity query during active native evaluation.
Direct native wrappers require an explicit native batch-size assertion for packing.

Consume ordered `RowTokens` when supplied. When absent, a native reader counts the literal prefixed input
with its special-token policy. Reuse batch vectors if one row makes its truncation status unambiguous, or
if the aggregate effective count equals the sum of original row counts, proving no row lost tokens.
Reject inconsistent counts. For a multi-row batch with ambiguous truncation, evaluate rows separately
to pair each vector with exact metadata. Generic backends without this native fallback retain unknown info.

Implementation: [CiderEmbedder](../../src/Hyperplane.Cider/CiderEmbedder.gs).

## Consequences

Larger aggregate capacity can reduce native calls without extending one input's context. Packed profiles,
cache entries and calibrated families remain isolated from unpacked or differently configured producers;
upgrading the capacity descriptor may require re-embedding/refitting packed data.
Expansion is restricted by Cider to audited gemma-embedding2 graphs with fallback; unsupported models can
still evaluate one row at a time. Fewer calls do not guarantee speedup, and larger allocations use more memory.
Ambiguous metadata can require re-evaluation rather than maximizing throughput. Runtime identity
completeness is a separate requirement (ADR-0015).

## Alternatives considered

- **Raise `nCtx` for the whole batch.** Rejected: changes per-input truncation and representation.
- **Share packed/unpacked profiles or enable packing automatically.** Rejected: vectors are not bit-identical.
- **Infer which rows truncated from aggregate counts.** Rejected: only complete accounting or a single row
  establishes that attribution.
