# ADR-0005: Persistence format

- **Status**: Accepted
- **Date**: 2026-11-26
- **Phase**: Seed
- **Related**: `docs/DESIGN.md` §4, §5

## Context

Families, calibrations and file-backed outcome stores must survive restarts, reload exactly, detect tampering,
and never leave half-written state after a crash.

## Decision

- A service `home` holds `registry/calibrations.json` and `registry/families/`.
- Each family is a JSON manifest named by the SHA-256 of the family name, plus a weights generation named
  `<key>-<uuid>` (raw float64 arrays for linear and regression families, F32 safetensors for residual families).
  The manifest's `generation` field points at the weights. Manifests record the SHA-256 of their weights; loads
  verify it and raise `InvalidDataException` on mismatch.
- Commits write the weights, then the manifest to a `.pending` file, atomically rename it, and finally delete the
  previous generation.
- JSON is written with `System.Text.Json.Nodes`; content hashes use canonical JSON.

## Consequences

- Crash-safe replacement without a database, with readable manifests.
- Not designed for concurrent writers across processes.

## Alternatives considered

- **SQLite.** Rejected for the seed: a native dependency for a handful of files.
