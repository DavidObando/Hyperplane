# ADR-0006: Server wire compatibility and metadata naming

- **Status**: Accepted
- **Date**: 2026-11-26
- **Phase**: Seed
- **Related**: `docs/DESIGN.md` §6, `src/Hyperplane.Server/README.md`

## Context

Venn's server exposes the Decisions API (`POST /api/alpha/decisions`, shared with Jev/TypeSafe clients) plus its
own routes. Responses carry a `venn` metadata block, and existing clients parse it.

## Decision

- `hyperplane-server` implements the same routes, request validation, error codes and response shapes as Venn:
  `/api/alpha/decisions`, `/decide-batch`, `/families/{name}`, `/indexes`, `/questions/{name}`,
  `/index-apply/{handle}` (NDJSON), `/calibrations/{family}` and `/health`.
- Metadata is emitted under `hyperplane` and, identically, under `venn` for client compatibility. Vectors are
  omitted from metadata unless `X-Hyperplane-Return-Vector` (or `X-Venn-Return-Vector`) is set.
- The response `model` is the canonical profile id.
- The host is local-only by design: a `Host` allow-list (no wildcards), same-origin checks for browser requests,
  an 8 MB body cap. There is no authentication.
- Service registries are locked only for snapshots/updates, bounded scorer preparation and the final durable
  commit publication. Weight staging, calibration serialization and commit-time rebinding run outside the lock.
  Embedding, training and scoring do not hold the registry lock; readers are serialized on a separate lock.
  Streams and questions retain their captured family generation during concurrent replacements/deletions.
- Unexpected exceptions are logged to stderr (type, message, stack; not request bodies). Before output starts
  they return a typed 500. A started NDJSON stream emits a best-effort terminal `internal_error` record and
  calls `HttpListenerResponse.Abort`, not `Close`. On managed Unix HttpListener, `Abort` can still emit the
  final HTTP chunk; clients therefore must reject explicit error records as well as transport failures.
- Optional cancellation tokens flow through public request handling and deferred stream enumeration.
  Listener shutdown and detected I/O failures cancel HTTP work; started canceled streams emit a best-effort
  `request_canceled` record and abort without unexpected-error logging. HttpListener has no public disconnect
  token, so silent disconnects during CPU work cannot be detected until I/O.
- `--request-timeout-ms` / constructor `defaultRequestTimeout` optionally links a deadline into each HTTP
  operation; zero disables it by default. It covers body reads, cooperative work, writer waits and streaming.
  Expiry before response start returns `504 / deadline_exceeded`; started streams attempt a bounded terminal
  error record and abort. A family publication that already switched its manifest finishes atomically.
- Index deletion checks the atomic removal result, so concurrent duplicate deletes return one success and
  `404 / index_handle` for losers rather than racing a separate existence check.
- The server does not load the Cider reader: .NET tools do not run the native build imports Cider needs.
  Hosts that want text embedding through Cider reference `Hyperplane.Cider` in their own application.

## Consequences

2026-12-24: [ADR-0017](0017-server-admission-and-reader.md) adds bounded HTTP admission and supersedes the
original restriction on loading Cider in the server tool. The core remains independent of Cider.

- Venn and Decisions API clients work unchanged.
- The duplicated metadata block costs a few hundred bytes per response.

## Alternatives considered

- **Only `venn` metadata.** Rejected: it misattributes responses to another implementation.
- **Only `hyperplane` metadata.** Rejected: it breaks existing clients.
