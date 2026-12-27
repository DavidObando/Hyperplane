# ADR-0015: Identify native readers by the loaded runtime

- **Status**: Accepted
- **Date**: 2026-12-06
- **Phase**: Reader provenance and cache compatibility
- **Related**: [Cider guide](../../src/Hyperplane.Cider/README.md#profiles-honest-by-default), [ADR-0003](0003-profiles-tags-and-reader-honesty.md), [ADR-0005](0005-persistence-format.md), [ADR-0014](0014-native-packing-capacity-and-metadata.md), [source commit](https://github.com/DavidObando/Hyperplane/commit/63e20ff)

## Context

A managed Cider/package version or expected llama.cpp revision cannot identify the native library actually
loaded. Previously the adapter left the backend unknown, preventing unsafe persistent cache reuse but also
preventing verified storage of text-fitted native families. Cider 0.1.55 exposes loaded-runtime identity.

## Decision

Snapshot `LlamaRuntime.Identity()` when constructing a native Cider reader. Form a
`cider-native-runtime/v1/<build-or-unknown>/<ggml-commit>/<descriptor-sha256>` backend identity.
The canonical descriptor contains reported build/commit/version values, SHA-256 hashes of the three
reported core library files, and ordinal-sorted, name-framed hashes of registered backend modules.
Absolute paths are needed to read the files but are not included in the descriptor; backend enumeration
order and installation location alone do not change the fingerprint.

Require a known ggml commit, an available nonempty backend registry and readable absolute paths for every
required library/module. If discovery or hashing is unavailable, leave the backend unset rather than
substituting a package constant. Other reader fields must also be known before `ReaderIdentity.Complete`
is true; direct native construction still needs the caller's batch-size assertion.

Use the existing complete-reader policy: configuration-bound persistent cache keys and v3 text-fitted
family provenance are available only for complete identities. Incomplete native identities remain
memory-only and cannot support verified persistent text-fitted families. Legacy
`cider-native-<version>/llama.cpp/...` identities remain unverifiable, not silently migrated.
This refines ADR-0003; the asserted profile, including explicit venn-1 approximation, is still separate.

Implementation: [NativeRuntimeFingerprint](../../src/Hyperplane.Cider/NativeRuntimeFingerprint.gs),
[CiderEmbedder](../../src/Hyperplane.Cider/CiderEmbedder.gs) and
[ReaderIdentity completeness](../../src/Hyperplane/Reading/ReaderIdentity.gs).

### 2026-12-24 refinement: placement and execution settings

With [Cider 0.1.62](../../build/CiderVersion.props), retain the file fingerprint and require the actual
placement to match the registered backends. Unknown placement or nonpositive thread counts leave the
identity incomplete. Include capacity, packing and both effective thread counts in `backend_configuration`,
even for a single sequence. The [native CPU smoke](../../.github/workflows/cider-native.yml) checks the
bundled build and [cache reuse](../../test/Hyperplane.Tests/CiderRuntimeIdentityTests.gs).

Older configuration keys are not reused. Re-embed or refit when a strict match is required rather than
relabeling persisted data. The matching macOS runtime is now Apple silicon only.

### 2026-12-26 refinement: the default thread count depends on the machine

Since [Cider 0.1.65](https://github.com/DavidObando/Cider/pull/103), the default thread count is capped at the
CPUs available to the process. It was 4 everywhere before. The identity still records the effective counts, so
readers with default settings now differ between a host with fewer than 4 CPUs and a larger one: disk cache
entries are not shared, and `require_reader_match` rejects a family fitted on the other host.

Identities do not change on hosts with 4 or more CPUs. The native runtime files are the same in Cider 0.1.63 and
0.1.65. Callers that need one identity across host sizes set the same `threads` on both.
Leaving the thread count out of the identity was rejected: it is an execution setting, as decided above.

### 2026-12-27 refinement: `FromGguf` accepts thread counts

Setting the count used to require constructing a `LlamaEmbedder` and repeating its batch size. A new `FromGguf`
overload takes `threads` and an optional `threadsBatch`, and combines with every existing option. 0 keeps Cider's
default and produces the same identity as leaving it out.

`FromGguf(path, 8)` already means `maxSequencesPerBatch: 8`. The new overload has
`OverloadResolutionPriority(-1)`, so C# still binds that call to the packing overload. Callers pass `threads` by
name. Existing overloads are unchanged, so compiled applications keep working. A project that sets a C# language
version below 13 must name `maxSequencesPerBatch`, because its compiler ignores the priority.

Rejected: adding parameters to the existing overloads, which breaks compiled applications; duplicating all six
overloads; and an options class, which makes the valid call `FromGguf(path, null)` ambiguous.

## Consequences

Native file/configuration changes separate cache keys and fitted provenance even when model weights match.
Construction performs file hashing and can lose persistence on deployments that hide library paths.
The fingerprint describes files at reported paths at capture time, not an attestation of loaded memory:
replacement after loading and driver differences still prevent a bit-identical-output guarantee.
Existing v1/v2 families remain usable under their tag rules; unavailable/legacy reader provenance is not
upgraded by relabeling old artifacts. Native identity tests include JIT/AOT execution and path/order cases.

## Alternatives considered

- **Use package or compile-time native versions.** Rejected: may describe a runtime that was never loaded.
- **Include installation paths.** Rejected: relocating identical files is not a different reader.
- **Keep all native identities incomplete.** No longer necessary when the runtime can provide complete evidence.
