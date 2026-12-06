# ADR-0013: Snapshot reads and request-local embedding batches

- **Status**: Accepted
- **Date**: 2026-12-05
- **Phase**: Concurrent serving
- **Related**: [DESIGN](../DESIGN.md) §4–5, [ADR-0001](0001-vector-native-core-and-reader-seam.md), [ADR-0005](0005-persistence-format.md), [ADR-0006](0006-server-wire-compatibility.md), [PR #97](https://github.com/DavidObando/Hyperplane/pull/97), [PR #101](https://github.com/DavidObando/Hyperplane/pull/101), [PR #102](https://github.com/DavidObando/Hyperplane/pull/102)

## Context

Brief snapshot locks are sufficient for consistent reads, but locking the registry lookup or an entire
brute-force outcome search serializes unrelated requests. Per-option and per-training-row embedding calls
also repeatedly enter the reader and prevent backends from using their batch API.

## Decision

Publish copied `DecisionRegistry` dictionaries with a volatile reference swap; readers acquire a snapshot
without the registry writer lock. Writers still serialize durable publication. Prepared-scorer caches
retain their own lock; this is not a wholly lock-free service. In-flight questions/streams retain their
captured scorer/family/calibration generation.

Outcome search briefly locks to capture per-option partition arrays and exact-match rows, then computes
distances, filters and top-k outside the lock. Appends invalidate cached partition snapshots; a search
already holding a snapshot may omit later appends. Stored vectors/metadata are private copies, and exports
copy vectors so callers cannot mutate a captured partition through the export.

Batch Decisions API criterion text across translated questions. Native question translation batches direct
instruction/option text, and family registration batches direct text examples while restoring original row
positions and retaining original text and reader provenance. Only plain strings or single-key text objects
use the direct-text fast path; structured/tagged inputs retain full validation. Descriptive text alongside
an explicit option vector is retained for binding, not re-embedded.

Default reader access remains serialized separately from registries. Cross-request coalescing remains
explicitly opt-in through `CoalescingEmbedder`; request batching alone does not enable native packing.
Top-k selection remains exact: outcome neighbors and pooled policy ties prefer earlier cases, while
nearest-reference evidence preserves its existing higher-index tie order.

Implementation: [DecisionService](../../src/Hyperplane/Decisions/DecisionService.gs),
[DecisionsApi](../../src/Hyperplane/Decisions/DecisionsApi.gs) and
[OutcomeStores](../../src/Hyperplane/Outcomes/OutcomeStores.gs).

## Consequences

Concurrent searches no longer hold the store lock throughout numerical work. Larger embedding calls reduce
call overhead and give the reader batching opportunities, without changing wire shapes or option/row order.
Snapshots cost copied arrays/dictionaries and may keep old generations alive until readers finish.
Batch-sensitive readers can produce small numerical differences; packing/configuration isolation remains
required by ADR-0014. These are single-process snapshots, not multi-process transactions or approximate search.

## Alternatives considered

- **Hold a global lock through inference/search.** Rejected: unrelated readers block each other and writers.
- **Read mutable collections without snapshots.** Rejected: races would mix generations and append state.
- **Automatically coalesce all requests or use approximate neighbors.** Not chosen: changes latency/ownership
  or decision semantics beyond this optimization.
