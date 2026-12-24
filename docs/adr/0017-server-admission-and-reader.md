# ADR-0017: Bound HTTP work and make local Cider readers explicit

- **Status**: Accepted
- **Date**: 2026-12-24
- **Phase**: Production server
- **Related**: [ADR-0003](0003-profiles-tags-and-reader-honesty.md), [ADR-0006](0006-server-wire-compatibility.md),
  [server options and deployment](../../src/Hyperplane.Server/README.md)
- **Implementation**: [Server](../../src/Hyperplane.Server/HyperplaneServer.gs), [limits](../../src/Hyperplane.Server/ServerLimits.gs), [tests](../../test/Hyperplane.Tests/ServerAdmissionTests.gs)

## Context

The 8 MB body limit and per-operation deadlines do not bound aggregate memory or CPU. Scheduling every
accepted context can retain arbitrarily many bodies, fits and lazy index streams. A local text reader also
has a process-wide native runtime and must not be unloaded under an outstanding call. A portable .NET tool
cannot rely on the consumer running the Cider MSBuild imports.

## Decision

The single accept loop owns a bounded set of asynchronous HTTP operations. At most 16 requests are active
and 32 more may wait asynchronously before reading their bodies. The deadline starts at admission, not when
a worker becomes available. Reject excess work inline with `503 / server_busy`, `Retry-After: 1` and a closed
connection rather than queueing additional tasks or reading the body. The short rejection write has its own
time bound. The OS and HttpListener may independently queue connections.

After the normal request guards, family and calibration PUTs share one fitting slot; index-apply POSTs have
four streaming slots. These additional gates never queue: return `503 / fit_busy` or `503 / stream_busy`
with the same retry hint. Hold slots through final output or abort, including lazy enumeration. Shutdown
cancels active and queued work and waits for both before releasing run state. The original constructor uses
these defaults. `ServerLimits` and the four CLI limits configure them per host. Direct `Handle` callers
retain control of their own admission, stream lifetime and cancellation.

This supersedes ADR-0006's restriction on loading Cider in the tool. Package only managed assemblies. For
`--reader cider`, require an absolute local `--gguf`, support an explicit `--native-library` and use explicit
CPU placement by default or the named GPU. Operators deploy a matching libllama and its dependencies.
Neither model nor runtime is downloaded. Standard vector and demo modes never initialize the native reader.

Use Cider's experimental profile and a dimension-matched heuristic head by default, never an ambient
venn-1 head. `--assert-venn1` is an operator assertion, not a verification or a guarantee of numerical
parity. Only that opt-in permits venn-1 head selection for Cider. The launcher cleans up a reader on failed
initialization; the CLI disposes a successful reader after draining. Embedded servers borrow their service.

## Consequences

Overload is visible and retryable. Health requests still compete for global capacity. A non-cooperative
reader can delay shutdown; HttpListener still cannot report a silent disconnect during CPU work. Native
compatibility and model quality are operator responsibilities; managed-only use remains portable.

## Alternatives considered

- A semaphore inside an unbounded per-request task would still retain every accepted request.
- A gate around `StreamIndex` alone would release before enumeration and output.
- Bundling the build host's native runtime would make a nominally portable tool machine-specific. Fetching
  one on first request would introduce unexpected network access and a native code supply dependency.
