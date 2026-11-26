# ADR-0001: Vector-native core and reader seam

- **Status**: Accepted
- **Date**: 2026-11-26
- **Phase**: Seed
- **Related**: `docs/DESIGN.md` §1, ADR-0003

## Context

Venn pairs a PyTorch reader (EmbeddingGemma 2) with a small decision layer. The reader dominates size, startup
time and native dependencies; the decision layer is a few megabytes of math. .NET has no in-box PyTorch, and the
readers people can run in .NET (llama.cpp via Cider, ONNX, hosted APIs) differ in packaging and output.

## Decision

The core package (`Hyperplane.NET`) is vector-native. Every API accepts vectors; text is accepted only when an
`IEmbedder` is configured. The core contains no reader, no native code and no ML runtime. Readers plug in through
`IEmbedder { Profile; Embed(texts) }`, optionally wrapped by `CachedEmbedder` (content-addressed, keyed by reader,
revision, prompt, dimensions and text). `Hyperplane.Cider` is an optional adapter over Cider embedding backends.
`DeterministicEmbedder` exists only for tests and demos.

## Consequences

- The core is small, portable and NativeAOT compatible (ADR-0007). It runs where vectors are produced elsewhere
  (batch pipelines, vector databases, other services).
- Users must embed with a compatible reader themselves; text convenience depends on an adapter.
- Hyperplane does not depend on Cider; the dependency points only from the adapter package.

## Alternatives considered

- **Bundle an ONNX or llama.cpp reader in the core.** Rejected: native assets per RID, large downloads and a hard
  dependency for users who already have vectors.
- **Depend on Cider for embeddings.** Rejected for the core: it couples release cadence and native runtimes.
