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
  `<key>-<uuid>` (raw float64 arrays for linear and regression families, F32 safetensors plus exact float64
  scorer arrays for new residual families).
  The manifest's `generation` field points at the weights. Manifests record the SHA-256 of their weights; loads
  verify it and raise `InvalidDataException` on mismatch.
- Built-in family manifests also bind the portable identity, training digest and split hashes. Legacy manifests
  without these fields load without claiming training provenance. Calibration records bind to the family and
  generic-head configuration. Version 2 scoped records also bind question, option and input/scorer semantics.
  Legacy numeric records are inactive by default, with an explicit warned compatibility opt-in.
  The identity format and in-memory event lineage are described in [DESIGN](../DESIGN.md#family-identity-and-lineage).
- Family manifests use canonical JSON so signed zero and full int64 seeds survive persistence. Earlier manifests
  already rounded by an older writer cannot recover the lost values and still fail identity verification.
  Callers persisting the manifest returned by direct `Save` must likewise use `CanonicalJson.Serialize`.
- Commits write the weights, then the manifest to a `.pending` file, atomically rename it, and finally delete the
  previous generation.
  Generation cleanup is best effort per file: an undeletable file does not prevent attempts on the others.
- Large staging writes, calibration serialization and question rebinding do not hold the registry lock.
  Only the manifest switch and registry publication are locked; a version check retries stale rebinding.
  Cancellation before the switch removes staged files, while a switch that wins the race completes publication.
- Calibrations also use same-directory pending files and atomic rename. Failed calibration saves roll back
  the in-memory change; family deletion mutates memory only after disk deletion succeeds.
- Startup quarantines invalid calibrations and individual bad manifests/weight generations by renaming the
  JSON file to a unique `*.invalid` name and logging the failure; healthy families still load. If quarantine
  is not permitted, the bad file is preserved in place and skipped.
  Family quarantine requires explicit JSON/data corruption (`JsonException` / `InvalidDataException`).
  Runtime reader/profile/revision/dimension incompatibilities, unavailable registered profiles or custom
  loaders, and missing/incompatible legacy residual fallback heads preserve the manifest unchanged and skip
  that family for this startup. Restoring compatible configuration retries the same manifest and generation.
  Self-contained residual families use their persisted head rather than the configured fallback head.
  Builtin loaders translate intrinsic stored-contract failures into invalid data; an arbitrary `ContractError`
  from a custom loader alone is not proof of corruption. Custom loaders can use `FamilyCompatibilityException`
  for configuration-dependent failures and `InvalidDataException` for confirmed corruption.
  Unavailable, locked, missing or permission-denied files are likewise skipped without renaming.
- File outcome stores validate and flush vector bytes and newline-terminated case records durably before
  publishing an append in memory. Recovery keeps the shorter complete prefix, drops torn JSON/vector tails
  (including vectors without any cases file), and repairs inconsistent files before accepting more appends.
  Healthy existing stores perform no file writes on open and can serve reads/searches on read-only storage.
  Legacy empty stores containing only `store.json` also open without creating data files; new stores still
  initialize both data files eagerly. Their first append creates missing files when storage is writable.
  Failed appends attempt rollback of both files independently. Incomplete rollback or disposal disables further writes
  on that instance. A single failure is rethrown unchanged; multiple failures throw an `AggregateException`
  retaining the original append/open failure first, followed by rollback failures and then disposal failures
  (cases before vectors). Cleanup attempts both streams even
  when the first close fails, including when opening the second stream fails. Memory publication follows
  successful disposal; a durable but unacknowledged complete append can survive a close failure and reopen.
  Reopen to repair the consistent prefix before writing again; in-memory reads retain
  the last acknowledged prefix.
- JSON is written with `System.Text.Json.Nodes`; content hashes use canonical JSON.
- Compiled outcome-head SHA-256 follows Venn/PyTorch float32 state-dict order: bias, left.weight, right.weight.
  New manifests identify `venn-state-dict-f32-v1`. Unmarked Hyperplane 0.1.3 assets may also verify their original
  left/right/bias digest; they load unchanged, and resaving migrates to the canonical digest. An explicit
  algorithm marker never falls back to legacy verification; present null/non-string/unknown markers are invalid.

## Consequences

2026-12-24: [ADR-0016](0016-outcome-storage.md) extends the outcome manifest and recovery algorithm.
[ADR-0015](0015-loaded-native-runtime-identity.md) describes runtime-bound cache and family eligibility.

- Crash-safe replacement without a database, with readable manifests.
- Use one live `DecisionService` per home. Its family-writer lock covers staging, publication and deletion
  cleanup; registry readers use a separate short-lived lock. Standalone `FamilyStore` access must be externally
  serialized per directory, including across instances/processes. Independent registries do not refresh each
  other, so concurrent shared-directory access is unsupported, not a transaction protocol.
- Outcome directories also require a single live writer instance. Recovery can discard an unacknowledged
  trailing append; successfully flushed, matching rows remain readable.

## Alternatives considered

- **SQLite.** Rejected for the seed: a native dependency for a handful of files.
