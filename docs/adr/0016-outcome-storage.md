# ADR-0016: Exact keys, streaming recovery and optional outcome indexes

- **Status**: Accepted
- **Date**: 2026-12-24
- **Phase**: Outcome storage
- **Related**: [ADR-0005](0005-persistence-format.md)
- **Implementation**: [Stores](../../src/Hyperplane/Outcomes/OutcomeStores.gs), [recovery](../../src/Hyperplane/Outcomes/OutcomeStoreFiles.gs), [tests](../../test/Hyperplane.Tests/OutcomeStorageTests.gs)

## Context

Venn's exact-hit shortcut hashes a vector rounded to half precision. This is not equality
of feature values: `1.0001` and `1` can round together, and `70000` and `90000` both
overflow to positive infinity. Separately, reading both outcome files into arrays before
rebuilding the index duplicates the dataset at startup and limits file sizes. Some apps
need to minimize resident vector storage; others want to limit distance evaluations.

## Decision

Keep `IOutcomeStore` and its cancellation methods unchanged. All built-ins expose a copied
`Tag`, `ExactMatchPolicy`, `Count`, and `squared_l2` distance. Select a policy when creating
the store, not per query:

```gsharp
let memory = InMemoryOutcomeStore(tag, OutcomeExactMatchPolicy.Float32)
let file = FileOutcomeStore.Open(directory, tag, OutcomeExactMatchPolicy.Float32)
// After writing, keep the directory immutable for the lifetime of this view.
using let mapped = MemoryMappedOutcomeStore.Open(directory, tag)
let indexed = ApproximateOutcomeStore(tag, 256, OutcomeExactMatchPolicy.Float32)
```

- `OutcomeExactMatchPolicy.VennFloat16` remains the default. The key is SHA-256 of
  little-endian float16 components, including the sign of zero. `Float32` hashes the
  little-endian float32 components and verifies hits bit for bit. It distinguishes
  `-0` from `+0` and does not round or overflow finite float32 inputs to half.
- For `exactMatch = true` and `k > 0`, the first **eligible** key match in insertion
  order wins alone at distance zero. Otherwise rank by squared L2 using the original
  float32 components, with float64 differences and accumulation, then by insertion
  position. Different signed zeros have distance zero even if the exact shortcut misses.
  Scalar metadata filters apply before selection. `k = 0` yields empty rows.
- `FileOutcomeStore.Open(directory[, tag])` infers the persisted policy on reopen.
  Legacy and version 1 manifests without a policy mean Venn float16. New float32
  stores use `format_version: 2` and `exact_match_policy: "float32"`. Unknown or
  inconsistent markers and explicit policy mismatches fail before recovery. Do not
  open version 2 with older readers that ignore format markers. To change policy, create
  a separate store and replay original cases including IDs and metadata.
- Read `cases.jsonl` in 64 KiB chunks, tracking the byte offset after each accepted LF;
  validate one complete row of `vectors.f32` per nonblank record. This preserves blank
  lines, CRLF, UTF-8 and an initial UTF-8 BOM even during prefix repair. Use 64-bit byte
  offsets. An unterminated final line never commits. Bound each complete case (excluding
  LF) and manifest to 16 MiB; larger complete legacy records fail open without repair
  rather than silently discarding data. New writes enforce the same limit before append.
  A torn line consumes at most one record buffer regardless of its length.
- The writable file store retains the [durability contract](0005-persistence-format.md).
  Healthy opens never write. Repair truncates only mismatched vectors and streams the
  valid case prefix to a flushed sibling file before atomic replacement. A legacy
  manifest alone is empty. Each directory still requires external writer coordination.
- `MemoryMappedOutcomeStore.Open(directory[, tag])` is a read-only, exact snapshot.
  It validates the same files and builds metadata, offset and key indexes, **not** a
  managed matrix. Search reads rows via a read-only `MemoryMappedViewAccessor` into
  one reusable query scratch vector. Empty stores require no mapping. Incomplete stores
  must first be repaired by `FileOutcomeStore.Open`. Do not replace, truncate or write
  files while mapped. Dispose the store after use; reads and disposal serialize, and
  search/export after disposal throw `ObjectDisposedException`.
- `ApproximateOutcomeStore(tag, candidateCount = 128, exactMatchPolicy = …)` is writable
  and in memory. Per option, the first indexed search of each immutable snapshot sorts
  positions by the widest-range coordinate (lowest axis on ties), then insertion order.
  Binary search locates the query; expand to nearer projected neighbors on either side
  (left first on ties), skipping filtered rows until `max(k, candidateCount)` eligible
  rows are found or the partition is exhausted. Rerank candidates by full squared L2.
  Exact-key lookups still consider **all** eligible key matches. Writes invalidate that
  option's snapshot. `Export()` always copies all rows, including for the mapped store.

## Consequences

Streaming bounds **recovery workspace**, not the final memory index. Mapping saves the
managed vector matrix but still scans all rows on open and faults in pages during search.
Export materializes a matrix. The projection index costs O(nd + n log n) to build and
O(n) extra positions per partition of n rows and d dimensions. Warm queries usually
visit O(log n + budget) positions before reranking; selective filters can require O(n).
Narrow budgets can miss true neighbors, especially with outliers or high-dimensional
features. Increasing the budget explores a nested candidate set and becomes exact when
it covers all eligible rows. Measure recall against `InMemoryOutcomeStore` on application
queries; there is no distribution-independent recall guarantee.

## Alternatives considered

Changing the default key would silently alter existing decisions. Post-filtering a fixed
candidate set can return too few results. A native ANN engine or database would add
packaging and deployment dependencies. The managed index instead favors read-heavy,
batched updates, with exact scanning still the default.
