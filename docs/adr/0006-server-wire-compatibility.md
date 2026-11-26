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
  an 8 MB body cap and serialized service calls. There is no authentication.
- The server does not load the Cider reader: .NET tools do not run the native build imports Cider needs.
  Hosts that want text embedding through Cider reference `Hyperplane.Cider` in their own application.

## Consequences

- Venn and Decisions API clients work unchanged.
- The duplicated metadata block costs a few hundred bytes per response.

## Alternatives considered

- **Only `venn` metadata.** Rejected: it misattributes responses to another implementation.
- **Only `hyperplane` metadata.** Rejected: it breaks existing clients.
