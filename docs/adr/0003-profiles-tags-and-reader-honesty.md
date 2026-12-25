# ADR-0003: Profiles, vector tags and reader honesty

- **Status**: Accepted
- **Date**: 2026-11-26
- **Phase**: Seed
- **Related**: `docs/DESIGN.md` §1, §8, ADR-0001

## Context

Vectors from different readers, revisions, prompts or dimensions live in different spaces, and mixing them gives
silently wrong answers. Venn tags every vector set and refuses mismatches. In .NET, the most practical local
reader is llama.cpp (through Cider) running a GGUF conversion of EmbeddingGemma. Its vectors are close to, but not
bit-identical with, those of the PyTorch reader the venn-1 head was trained on.

## Decision

- Every store, index and family carries a `VectorTag` (profile, revision, representation, dimensions, fields).
  Checks are exact: `VectorTag.Check` raises `ContractError("vector_tag_mismatch")`, while DecisionService's
  request/profile/revision validation raises `ContractError("embedder_revision")`. Vector coordinates are never
  padded, truncated or relabeled. Reader token-context truncation is a separate, explicitly configured policy.
- Non-Venn profiles use the `experimental:` prefix and must pin a 40-hex revision.
- `Hyperplane.Cider` derives an `experimental:` profile from the backend's provenance by default. Claiming the
  `venn-1` profile needs an explicit opt-in, documented as an approximation whose agreement should be measured on
  the user's data.
- The assertion requires the exact Classification prompt/prefix, 768 dimensions and nonempty model digest;
  explicit provenance must resolve `Auto` pooling. Context/truncation configuration must be consistent across
  producers. These checks do not claim GGUF kernels are bit-identical to the pinned PyTorch reader.

## Consequences

2026-12-24: [ADR-0019](0019-typed-decisions-and-ownership.md) enforces the full profile at loaded-head construction.

- Users cannot accidentally run the venn-1 head on foreign vectors.
- Families, outcome stores and space operations work with any profile, so GGUF readers remain fully useful.

## Alternatives considered

- **Treat GGUF EmbeddingGemma as venn-1.** Rejected as a default: quantization and kernel differences shift
  vectors, and the head's calibration would silently degrade.
