# ADR-0012: Compositional cancellation and owned server runs

- **Status**: Accepted
- **Date**: 2026-12-05
- **Phase**: Operation and host lifetime
- **Related**: [DESIGN](../DESIGN.md) §5–6, [ADR-0005](0005-persistence-format.md), [ADR-0006](0006-server-wire-compatibility.md), [PR #87](https://github.com/DavidObando/Hyperplane/pull/87), [PR #91](https://github.com/DavidObando/Hyperplane/pull/91), [PR #92](https://github.com/DavidObando/Hyperplane/pull/92), [PR #105](https://github.com/DavidObando/Hyperplane/pull/105)

## Context

Numerical helpers inherit an execution-context cancellation token. Replacing an outer token with a different
inner token lets nested work escape shutdown or deadline cancellation. Likewise, stopping an HTTP listener
does not mean its accepted request tasks have finished using the run's resources.

## Decision

`OperationScope.Enter` checks both inherited and supplied tokens. Distinct cancellable tokens are linked,
so either cancels nested work. An uncancellable inner token inherits the outer token; identical tokens
avoid an extra linked source. Disposal restores the previous context and disposes the scope-owned source.
Already canceled inputs fail on entry without changing the caller's context.

Give each server run its own listener, cancellation source, accept-loop task and in-flight request collection,
protected by a lifecycle gate. Reject overlapping starts. `Stop` cancels the run and closes its listener;
`Wait` drains the accept loop and tracked requests before releasing a stopped run's cancellation source.
`Dispose` performs stop-and-wait, and the launcher owns the server through disposal. Restart requires the
previous stopped run to be drained. The coalescing reader also disposes its owned shutdown source.

When a body-read wait is canceled before `ReadAsync` itself completes, keep the rented buffer until that
read finishes; never return memory that an outstanding read may still write into.
Before writing a nonstreaming error, clear chunked mode so the replacement response has valid framing.

Implementation: [OperationScope](../../src/Hyperplane/OperationScope.gs) and
[HyperplaneServer](../../src/Hyperplane.Server/HyperplaneServer.gs).

## Consequences

Nested deadlines/shutdown cannot be masked by a local token, and run resources outlive their users.
Draining may wait indefinitely for noncooperative external work: cancellation remains cooperative, not
forced termination. HttpListener still cannot detect silent disconnects during CPU work.
ADR-0005's publication boundary is unchanged: cancellation before the manifest switch aborts staging;
a switch that wins completes the matching in-memory publication.

## Alternatives considered

- **Let the inner token replace the outer one.** Rejected: loses the outer operation's cancellation contract.
- **Dispose resources as soon as the listener closes.** Rejected: accepted requests can still use them.
- **Return pooled memory when the wait ends.** Rejected: ending a wait does not prove the underlying read ended.
