# ADR-0019: Typed scoring, vector ownership and optional hybrid routing

- **Status**: Accepted
- **Date**: 2026-12-24
- **Phase**: Core / Cider adapter
- **Related**: [Reader seam](0001-vector-native-core-and-reader-seam.md), [profiles](0003-profiles-tags-and-reader-honesty.md), [persistence](0005-persistence-format.md), [online Choice](0018-online-learning.md)
- **Implementation**: [Typed decisions](../../src/Hyperplane/Decisions/VectorDecision.gs), [routing](../../src/Hyperplane.Cider/HybridRouter.gs), [ownership tests](../../test/Hyperplane.Tests/OwnershipTests.gs)

## Context

Checking only dimensions allowed a loaded Venn head to consume an unrelated embedding space.
Callers could also change cached vectors and the parameters or labels of a compiled outcome family
without publishing anything. The typed input overload still built a JSON object for every answer.

## Decision

Require `Venn1.Profile` when using a head loaded from a verified Venn manifest, including after
weight edits. This validates the profile claim, not the underlying encoder. Custom heads still
support other spaces. Keep the managed core independent of Cider.

Publish detached compiled outcome families and return detached copies; scoring uses the private
snapshot directly. Ordinary cached array results are caller-owned. `ReadOnlyRows` shares storage
through read-only spans; `CachedEmbedder.Borrowed` retains the old zero-copy contract for trusted
code. Keep reference summation order for ordinary values and rescale only on intermediate overflow
or underflow. Fail on training rewards that cannot be represented in the persisted float32 format.

Split the service by concern using a partial type, retaining one publication gate and generation.
Register typed vector questions via the existing validated registration path. Cache the resolved
typed plan per handle on the captured registry, never across generations. Public JSON contracts,
including the existing typed-input `Decide`, are unchanged. `DecideVector` exposes probabilities
in label order plus `none`, conditional expected score, calibration and scorer identity. Inputs are
single untagged vectors. `MediaReader` provides a host encoder seam for explicitly experimental
joint spaces, not an automatic alignment or an HTTP media decoder.

`Hyperplane.Cider.HybridRouter` pre-embeds route descriptions and asks Cider to decide among the
highest-ranked options only on abstention. It returns both stages' evidence separately. The host
owns the threshold, feedback policy, validation, model lifetime and any eventual tool invocation.
The [Dispatch sample](../../samples/Dispatch) shares one interactive page with the documentation;
static hosting requires no model or inference service.

## Consequences

The default cache now copies vectors; applications that relied on reference identity must opt into
borrowing. A mismatched loaded Venn head now fails at construction. Registered typed calls avoid
building request/answer DOMs on the ordinary hot path. Thresholds on heuristic models are not
calibrated probabilities, and shortlisting can exclude the correct option.

## Alternatives considered

Inferring compatibility from width fails for unrelated models. Sharing mutable arrays by default
requires trusting all downstream callers. Keeping a second inference engine in the SDK risks
drifting from registered scorer, calibration and strict fallback semantics.
