# Benchmarks

`bench/Hyperplane.Bench` is a headless G# console harness that times the CPU paths of the Hyperplane library on
synthetic data. Nothing is downloaded and no reader model is loaded, so the numbers measure cost, not accuracy.

## Method

- **Data.** Unit vectors (default d = 768) drawn around random unit cluster centers with Gaussian noise
  (noise norm ≈ 0.6–1.0), seeded by `Rng` so every run sees the same data.
- **Head.** A synthetic `CosineAbstentionHead` with venn-1's baseline temperature and a random abstention MLP
  (hidden = 512), wrapped in a `DecisionService` with a `DeterministicEmbedder` of the same dimension.
- **Timing.** Each benchmark runs `--warmup` untimed iterations, then `--iterations` timed ones with
  `Stopwatch`; the table reports mean, lower median (p50) and minimum wall time. Family fits use
  `--fit-iterations` and skip warmup (except the cheap C = 1 linear fit, which also warms the shared numerics).
  Throughput is work units per second at the mean time.
- **Allocation.** Bytes/op uses `GC.GetAllocatedBytesForCurrentThread` around the timed loop and sample
  sorting (the latter's small allocation is amortized across iterations); concurrent workers' allocations
  are not included. It measures managed allocation, not retained memory or native memory.
- **Suites.**
  - `geometric`: `RegisterIndex` from JSON, `NearestReference` through `DecisionService.Decide`, and the
    `SpaceOps` kernels behind `SetMembership` (leave-one-out k-NN cutoff), odd-one-out (`knn5`) and
    `PopulationShift` (permutation-calibrated RBF MMD).
  - `head`: question prewarm (`Prepare`), raw `PreparedQuestion.LogitsBatch`, `IndexApply` through `Decide`
    (≤ 512 rows) and NDJSON `StreamIndex` over a registered index.
  - `family`: `LinearChoiceFamily.Fit` (fixed C = 1 and the default 5-value C grid) and `RegressionFamily.Fit`
    (`ridge`, `kernel_ridge`), each with K-fold CV.
  - `family-decide`: fit a linear choice family once (C = 1, seed 0, `--folds`), commit it to the service,
    then time `DecisionService.Decide` with an inline question, a registered `question_ref`, or the typed
    vector and reference overload. Setup,
    fitting, registration and validation are outside the timed region. The harness verifies fitted provenance,
    family identity and matching probabilities before timing, so it cannot silently measure the generic head.
    Each call uses the same prebuilt JSON DOM with one vector state and one choice question; the timing includes
    service resolution, scoring and response DOM construction, but excludes text embedding, wire parsing,
    response serialization, networking and training. The same suite also measures `Rank` over up to 512
    candidates with a manually constructed, uncalibrated pointwise family and a prebuilt JSON request;
    its setup is untimed. These are not model accuracy benchmarks.
  - `concurrency`: one and four workers each use their own prebuilt JSON request to score the same inline or
    prepared question on a shared service. Each timed iteration includes worker creation and synchronization.

## Running

```bash
dotnet run --project bench/Hyperplane.Bench -c Release                 # full run, about 1 minute
dotnet run --project bench/Hyperplane.Bench -c Release -- --quick      # small sizes, about 20 s
dotnet run --project bench/Hyperplane.Bench -c Release -- --suite head --rows 4096 --iterations 10
dotnet run --project bench/Hyperplane.Bench -c Release -- --suite family-decide --dims 48 --fit-rows 200 --fit-classes 2 --folds 3 --warmup 100 --iterations 1000 --seed 7
dotnet run --project bench/Hyperplane.Bench -c Release -- --help       # all options
```

Progress goes to stderr and the markdown report to stdout, so `> results.md` captures just the report.
Options: `--suite geometric,head,family,family-decide`, `--dims`, `--clusters`, `--refs`, `--members`, `--population`,
`--permutations`, `--rows`, `--options`, `--hidden`, `--fit-rows`, `--fit-classes`, `--folds`, `--iterations`,
`--fit-iterations`, `--warmup`, `--seed`.

## Results

### Published Cider 0.1.34: actual native packing

On 2026-11-28 (UTC), the same i7-13800H / RTX 4060 Laptop, Linux x64 and .NET 10.0.15
used **NuGet Cider.NET, Cider.Native and Cider.Native.Runtime.linux-x64 0.1.34**, not local
Cider source references. Model: BF16 EmbeddingGemma-2, SHA-256
`68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216`, mean pooling,
768 dimensions, no prompt prefix, context/batch 2048.

The production `CiderEmbedder.EmbedWithInfo` now consumes exact ordered `RowTokens` in one request;
the old aggregate-only sketch has been removed. The baseline still requests one sequence per native
evaluation. The candidate explicitly requests cap 16 and uses `CoalescingEmbedder`; **existing users'
defaults have not changed**. A shared native model is accessed sequentially by the two services,
with distinct configuration-bound experimental profiles and independently prepared question references.
No cache, model loading, preparation or worker creation is timed. Each worker owns a prebuilt request;
timing includes its start barrier, full `DecisionService.Decide`, native embeddings, metadata and answer
DOMs, and completion. Four fixed overlapping excerpts of ordinary prose are repeated without caching.
Both sides warm once per setting, then four pairs alternate AB/BA; each worker makes 30 decisions/run.
These are shared-host observations, not universal performance or hardware-parity guarantees.

All raw Vulkan rates are decisions/s. Every candidate run beat its corresponding serialized run:

| Words | Workers | Batch / delay ms | Serialized (4 runs) | Packed coalesced (4 runs) | Rows/native |
|---:|---:|---:|---|---|---:|
| 8 | 4 | 4 / 1 | 165.4, 164.8, 162.2, 164.1 | 537.9, 538.8, 523.6, 540.7 | 4.00 |
| 8 | 4 | 8 / 5 | 163.7, 164.7, 164.8, 165.6 | 320.7, 316.5, 320.5, 318.5 | 4.00 |
| 8 | 8 | 4 / 1 | 164.0, 165.3, 165.2, 164.2 | 587.5, 588.2, 586.2, 586.3 | 4.00 |
| 8 | 8 | 8 / 5 | 139.4, 126.0, 128.5, 124.9 | 588.3, 588.4, 564.8, 594.2 | 8.00 |
| 32 | 4 | 4 / 1 | 107.4, 106.5, 106.0, 107.7 | 240.4, 223.4, 234.9, 221.9 | 4.00 |
| 32 | 4 | 8 / 5 | 109.8, 110.9, 107.4, 111.0 | 198.9, 206.8, 193.7, 189.5 | 4.00 |
| 32 | 8 | 4 / 1 | 91.2, 79.2, 74.7, 89.0 | 165.9, 158.7, 186.6, 191.6 | 4.00 |
| 32 | 8 | 8 / 5 | 93.3, 105.2, 106.2, 102.1 | 304.8, 284.2, 301.2, 275.0 | 8.00 |
| 96 | 4 | 4 / 1 | 71.2, 68.8, 72.1, 68.0 | 109.8, 104.3, 109.2, 102.4 | 3.97 |
| 96 | 4 | 8 / 5 | 68.8, 68.5, 71.9, 69.7 | 105.8, 103.1, 106.0, 101.1 | 4.00 |
| 96 | 8 | 4 / 1 | 69.5, 66.6, 70.6, 68.3 | 104.8, 100.8, 100.0, 100.3 | 4.00 |
| 96 | 8 | 8 / 5 | 71.9, 67.9, 63.6, 64.8 | 114.4, 115.0, 109.4, 115.2 | 7.93 |

Serialized rows/native were 1.00 throughout. The 96-word/4-worker batch-4 histogram was
`1:1,3:1,4:119`; the 96-word/8-worker batch-8 histogram was `1:1,7:1,8:119`;
the remaining settings had full groups (4-worker/batch-8 naturally groups only 4).
Rows/call equalled rows/native for these workloads, rather than just assuming native batching.
Token counts for the four excerpts were 10/11/10/12, 36/37/36/38 and 104/107/108/110
for 8/32/96 words. Metadata matched exactly before timing; minimum single-versus-packed cosine
was respectively 0.99999631, 0.99999458 and 0.99999651. Vectors are close, not bit-identical.

Independent eight-pair repeats (30 decisions/worker, 8 workers, batch 8 / 5 ms) retain a material
gain despite shared-host rate changes. These use the final harness, additionally checking every waiter's
answer token count and truncation flag, and a fully specified native batch-size identity:

| Words | Serialized (8 runs) | Packed coalesced (8 runs) | Rows/native |
|---:|---|---|---:|
| 32 | 149.9, 148.0, 147.7, 146.6, 148.7, 101.4, 106.7, 101.7 | 488.9, 489.4, 476.9, 487.5, 492.5, 356.7, 302.9, 280.3 | 8.00 |
| 96 | 67.9, 71.9, 71.8, 71.7, 69.6, 71.1, 68.3, 68.0 | 116.2, 112.7, 118.0, 114.0, 115.9, 119.2, 96.0, 111.9 | 8.00 |

Median rate ratios were 3.28x and 1.63x; the smallest paired ratios were 2.76x and 1.41x.
All native groups were 8 rows (240 evaluations across eight candidate runs). Cosines remained
0.99999458 and 0.99999651.

After adding live reader-validity forwarding through caches/coalescers **and the counting wrapper**,
four further alternating pairs
(30 decisions/worker) confirmed the actual production path remains faster:

| Words / workers / batch / delay ms | Serialized (4 runs) | Packed coalesced (4 runs) | Rows/native |
|---|---|---|---:|
| 32 / 4 / 4 / 1 | 143.6, 144.3, 149.8, 143.2 | 329.7, 333.4, 329.3, 323.3 | 4.00 |
| 96 / 8 / 8 / 5 | 87.3, 87.7, 92.1, 73.4 | 202.7, 199.5, 139.5, 122.1 | 8.00 |

Every paired run won (minimum 2.20x / 1.51x). All groups were full (120 evaluations per setting);
metadata checks and minimum cosines stayed exact / 0.99999458 and 0.99999651 respectively.

CPU is not GPU parity. Four alternating pairs, 20 decisions/worker, 4 workers, batch 4 / 1 ms
gave the following raw rates on the same BF16 model. Later 32-word pairs differ by only 3–6%;
do not interpret these modest margins or shared-host step changes as a universal CPU speedup:

| Words | Serialized (4 runs) | Packed coalesced (4 runs) | Rows/native | Minimum cosine |
|---:|---|---|---:|---:|
| 8 | 33.5, 33.4, 33.7, 33.0 | 45.7, 44.8, 46.7, 47.2 | 3.90 | 1.00000000 |
| 32 | 7.4, 12.2, 12.3, 12.0 | 8.9, 12.8, 12.7, 12.7 | 4.00 | 0.99999458 |
| 96 | 3.6, 3.2, 4.2, 3.9 | 4.4, 4.3, 4.4, 4.1 | 4.00 | 0.99999734 |

No paired loss occurred in this measured CPU matrix, but the narrowest gain was only 1.03x.
The short CPU histogram was `1:1,2:2,3:1,4:78`; other CPU groups were full (80 calls).
Longer inputs can exhaust packing's token budget, and collection delays can erase a small gain.
The text acceptance evidence for #33 is the repeated **Vulkan** full-decision gain, not an
assumption about upstream Cider benchmarks or CPU/hardware generality.

Reproduce the matrix (the harness explicitly restores the matching host native package):

```bash
dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE" 4 30
dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" cpu 4 20 32 4 4:1
dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE" 8 30 32 8 8:5
dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE" 8 30 96 8 8:5
dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE" 4 30 32 4 4:1
dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE" 4 30 96 8 8:5
```

No throughput assertions are placed in unit tests. Native correctness tests cover CPU and Vulkan
BF16 only: exact prefix/special-token counts, mixed truncation, a tokenized context-boundary input,
ordered rows, sync/async cosine >= 0.995, cancellation and recovery. Managed contracts are tested
with fake backends and packed-library JIT/NativeAOT parity; these do not validate native CUDA, Metal,
other operating systems, model architectures or quantizations. Unsupported packing uses Cider's per-row
evaluation; encoder-decoder embeddings remain unsupported. Capability drift fails closed rather than
silently changing a cached/calibrated representation. See [opt-in safety and identity contract](../src/Hyperplane.Cider/README.md#native-packing-experimental-explicitly-opt-in).

### Coalescing real text decisions (historical Cider 0.1.33)

The following pre-0.1.34 investigation explains why #33 was left open after #42. Its old harness
and aggregate-only sketch are available at commit `dbd5d17`; reproduction commands in this historical
section require that revision, not the current production harness. The published 0.1.34 results above
supersede its upstream blocker, without implying parity for untested hardware.

On an i7-13800H and RTX 4060 Laptop GPU, Ubuntu 26.04.1, .NET 10.0.15, Cider.Native 0.1.33
llama.cpp Vulkan (`Vulkan1`), a Release run used a BF16 EmbeddingGemma-2 GGUF, the experimental Cider
profile, mean pooling, no explicit prompt prefix, and a synthetic heuristic head. Four fixed overlapping
excerpts of synthetic ordinary prose were truncated to 8, 32, or 96 words (respectively 10–12, 36–38,
and 104–110 reader tokens). Each dedicated worker repeatedly submitted its own request and waited for its
response; 20 decisions per worker per run. Both modes shared the same instrumented reader, and no embedding
cache was used. Each configuration received one warmup per mode followed by four pairs in alternating AB/BA
order. Timed work includes decision and metadata construction but excludes model loading, registration and
worker creation. These are saturated closed-loop requests, not a production arrival distribution.

| Words | Workers | Batch / delay ms | Serialized decisions/s (4 runs) | Coalesced decisions/s (4 runs) | Coalesced rows/reader call |
|---:|---:|---:|---|---|---:|
| 8 | 4 | 4 / 1 | 162.6, 164.2, 161.5, 162.7 | 160.9, 160.8, 164.6, 162.9 | 4 |
| 8 | 4 | 8 / 5 | 158.7, 152.6, 163.3, 157.9 | 133.9, 135.7, 130.7, 130.4 | 4 |
| 8 | 8 | 4 / 1 | 152.5, 153.7, 137.5, 108.2 | 156.1, 162.1, 114.2, 119.5 | 4 |
| 8 | 8 | 8 / 5 | 128.0, 115.9, 114.8, 122.6 | 113.9, 101.9, 127.1, 121.7 | 8 |
| 32 | 4 | 4 / 1 | 65.6, 89.9, 88.3, 106.1 | 76.1, 81.1, 76.7, 84.3 | 4 |
| 32 | 4 | 8 / 5 | 74.7, 114.1, 109.6, 99.4 | 70.8, 102.7, 88.2, 94.9 | 4 |
| 32 | 8 | 4 / 1 | 83.4, 107.8, 107.9, 108.8 | 92.6, 100.0, 111.7, 110.4 | 4 |
| 32 | 8 | 8 / 5 | 106.3, 106.1, 108.2, 106.0 | 107.9, 106.0, 107.0, 104.5 | 8 |
| 96 | 4 | 4 / 1 | 68.9, 67.7, 68.3, 69.2 | 68.1, 67.8, 67.3, 67.4 | 4 |
| 96 | 4 | 8 / 5 | 67.7, 71.4, 69.5, 69.6 | 65.5, 67.1, 65.0, 67.5 | 4 |
| 96 | 8 | 4 / 1 | 70.2, 68.3, 69.1, 66.4 | 65.5, 67.1, 71.4, 68.8 | 4 |
| 96 | 8 | 8 / 5 | 71.5, 72.7, 71.5, 73.0 | 80.4, 78.0, 82.1, 78.5 | 8 |

The last row showed a gain, but an independent repeat with eight alternating pairs and 30 decisions per
worker did **not** sustain it: serialized 89.3, 66.7, 67.5, 67.2, 68.9, 69.1, 68.5, 61.4; coalesced
90.0, 88.6, 67.3, 67.5, 69.5, 70.0, 67.0, 68.9 decisions/s. A second eight-pair repeat for
32 words, 8 workers, batch 4 and 1 ms gave serialized 144.3, 144.2, 144.9, 142.4, 143.9, 102.7,
103.7, 104.7 versus coalesced 149.6, 149.2, 146.9, 145.9, 107.2, 103.0, 104.9, 103.0.
Variation, particularly the step changes during these runs, prevents attributing small differences to the
wrapper. This does **not** establish a repeatable material speedup for this reader.

Instrumentation counted reader calls and rows: every coalesced call in these runs was full (4 or 8 rows,
except 4 workers with maximum batch 8, which produced 4-row calls); serialized calls averaged 1 row.
The coalescer therefore did combine requests. However `DecisionService` requests row metadata and
`CiderEmbedder.EmbedWithInfo` counts and embeds each row separately to establish exact truncation information
([details](../src/Hyperplane.Cider/README.md#context-limits)). In the installed Cider.Native 0.1.33 binary,
the native embedding runner also evaluates tokenized inputs one at a time even for its vector batch API.
These are reader/backend calls, not GPU kernel counts. Reader time per row and batch histograms are printed
by the harness; full batching at the wrapper does not imply a batched GPU evaluation. Larger batch limits
than available workers can add the collection delay without gaining rows.

These are shared-host observations, not hardware parity or universal performance claims. Exact native
per-row truncation metadata prevents simply replacing the information path with a vector-only batch; no
library change was made without evidence that it is both safe and materially faster. Run the full matrix or
the targeted repeats with:

```bash
dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE" 4 20
dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE" 8 30 96 8 8:5
dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE" 8 30 32 8 4:1
```

#### Cider native investigation and experimental aggregate accounting

The pinned [Cider 0.1.33 result type](https://github.com/DavidObando/Cider/blob/v0.1.33/src/Cider/Embeddings.gs)
provides a single `PromptTokens` count for a batch, not per-row effective counts. The
[native runner](https://github.com/DavidObando/Cider/blob/v0.1.33/src/Cider.Native/LlamaEmbedder.gs)
uses the same literal tokenizer as `CountTokens`, truncates each token sequence to its effective limit,
then sums the effective lengths. That limit depends on the actual context, batch, microbatch and attention
mode. It configures `n_seq_max = 1`, clears memory between inputs, and evaluates each input separately.
Thus coalescing at the Hyperplane interface does not itself produce a multi-sequence GPU operation.

An **experimental benchmark-only sketch** counts every original token sequence, invokes the native backend
once with the batch, and compares its aggregate effective count to the sum of original counts. For this
pinned implementation, equal sums imply no row lost tokens; otherwise the sketch repeats the whole batch
through the existing per-row information path. The default benchmark and the library do not use this sketch.
It relies on implementation details rather than a documented per-row contract; it is **not** a production
reader or API-compatible replacement (including error mapping, disposal, other backend configurations and
upgraded native versions). A real-GGUF 128-token-context smoke check compared one short, one truncated and
another short input against the existing single-row path, including metadata, vectors, identity and a
pre-canceled token. It exercised the fallback. This is not exhaustive cancellation, error or disposal testing.
The fallback performs the embedding twice whenever any row is truncated.

With the same host, model, method and 8 workers as above, each following row contains all eight alternating
pairs, 30 decisions/worker/run. The coalesced side uses the sketch, maximum batch 4 / 1 ms except the
96-word row (batch 8 / 5 ms); the serialized side uses the unchanged Cider information path. Calls were full
and no timed inputs truncated. Values are decisions/s:

| Words / run | Serialized (8 runs) | Experimental coalesced (8 runs) |
|---|---|---|
| 32 / first | 118.4, 117.5, 125.8, 119.4, 118.0, 114.5, 116.2, 133.8 | 146.3, 145.6, 150.7, 153.1, 152.6, 153.9, 119.9, 132.8 |
| 32 / second | 143.5, 104.8, 95.5, 106.9, 107.6, 105.3, 98.5, 90.7 | 116.9, 103.3, 103.8, 109.5, 100.3, 105.5, 107.8, 77.6 |
| 32 / third | 144.5, 144.0, 144.1, 143.9, 142.8, 80.5, 86.0, 97.2 | 146.1, 150.0, 148.9, 144.6, 110.4, 95.6, 90.6, 90.5 |
| 8 | 162.1, 161.1, 163.3, 163.8, 162.9, 121.4, 124.5, 122.1 | 165.9, 168.7, 168.2, 168.4, 159.0, 121.8, 123.3, 123.1 |
| 96 | 90.0, 70.2, 68.9, 72.2, 72.1, 69.9, 71.0, 63.5 | 81.3, 72.0, 71.8, 72.5, 72.8, 71.4, 60.9, 64.9 |

The first 32-word run suggested a gain, but repeats and other lengths did not establish a stable material
gain. The sketch is therefore not promoted into the library. Reproduce the experiment and the limited
mixed-truncation check with:

```bash
HYPERPLANE_BENCH_BULK_INFO=1 dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE" 8 30 32 8 4:1
HYPERPLANE_BENCH_BULK_INFO=1 dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE" 8 30 8 8 4:1
HYPERPLANE_BENCH_BULK_INFO=1 dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE" 8 30 96 8 8:5
HYPERPLANE_BENCH_BULK_INFO=1 HYPERPLANE_BENCH_BULK_TRUNCATION_CHECK=1 dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE"
```

No genuinely multi-sequence embedding reader with suitable model weights was configured locally: the
available real embedding model is GGUF, the checked Python Torch installation is CPU-only without
Transformers/embedding weights, and the local Ollama model is a chat model rather than a validated
embedding reader. No external model or service was introduced.
[DavidObando/Cider#50](https://github.com/DavidObando/Cider/issues/50) tracks an additive capability
returning **per-row effective token counts** and, where supported, isolated multi-sequence native embedding
evaluation. It should specify context/microbatch limits, per-row mixed-truncation and strict errors,
cancellation/disposal and provenance, and test batched versus single-row vectors and metadata on real models
and devices. Performance must be measured, not asserted in timing-sensitive unit tests. That upstream work,
or an independently validated genuinely batch-efficient reader, remains necessary to establish the
text-throughput acceptance criterion.

### Decision path, d=768

**Typed result follow-up (2026-12-24).** One Release run on an Apple M5 Max, macOS 27.3
Arm64 (18 logical cores), .NET 10.0.16, using the command below and the same fitted scorer
in all four paths. The harness checks the typed answer, scorer identity and confidence against
registered JSON before timing. Allocations are on the calling thread. These numbers exclude
embedding, registration and fitting and should not be compared across machines.

| Input and output | Mean | p50 | Bytes/op |
| --- | ---: | ---: | ---: |
| Inline JSON | 399 µs | 411 µs | 12,505 |
| Registered JSON | 51 µs | 53 µs | 12,220 |
| Registered vector input, JSON result | 39 µs | 42 µs | 13,068 |
| Registered vector input, typed `DecideVector` result | 34 µs | 38 µs | 3,636 |

**Earlier comparison.** On the i7-13800H, Ubuntu 26.04.1 x64, .NET 10.0.15 and Gsharp.NET.Sdk 0.5.812, Release,
seed 7, 80 fit rows and 4 classes, these paired runs use the same instrumented harness, 100 warmups and
1,000 calls for both baseline `8a1e33c` and the new implementation. The baseline harness was copied from
the new version with only the unavailable typed row removed. Runs were ordered baseline, new, new, baseline.
This is a microbenchmark, not a controlled latency study; the shared host, JIT and GC can affect timings.

```bash
dotnet run --project bench/Hyperplane.Bench -c Release -- --suite family-decide --dims 768 --fit-rows 80 --fit-classes 4 --folds 3 --seed 7 --iterations 1000 --warmup 100
```

| Path | Baseline mean ms (two runs) | Baseline bytes/op | New mean ms (two runs) | New bytes/op |
|---|---:|---:|---:|---:|
| Inline JSON | 0.979, 0.978 | 918,835; 915,900 | 0.476, 0.489 | 45,852; 45,870 |
| Registered JSON | 0.089, 0.090 | 262,012; 262,012 | 0.075, 0.114 | 12,452; 12,452 |
| Registered typed vector | — | — | 0.058, 0.058 | 13,300; 13,276 |

These are not directly comparable to the issue's approximately 175 µs inline result: that was a different
version comparison and its harness and question configuration are not specified in the issue. Here each
question contains four 768-dimensional option vectors and a 768-dimensional instruction vector, uses a
fitted linear family and reuses a prebuilt JSON DOM. The remaining inline overhead versus registered calls
includes comparing the question contents twice (JSON deep equality and signed-zero/lookup checks), plus
JSON state conversion. The measurements do not isolate those costs as a profiler would.

The warm-cache regression test budgets **<100,000 bytes/inline call** and **<30,000 bytes/typed call**
at d=768 with four options and a heuristic head. These ceilings allow runtime and fixture variation above the observed allocations
while remaining far below the old JSON costs. The test measures calling-thread managed allocation; it does
not budget cold binding, text embedding, wire parsing or other configurations. Content comparison is still
linear in the question size; the small cache deliberately trades hit rate for bounded retention.

### Concurrent warm decisions

The 0.1.34 follow-up reran the same d=768 prepared-question harness twice: 1 versus 4 workers
gave **38.6k/s versus 75.7k/s**, then **39.4k/s versus 75.7k/s** (1.96x and 1.92x).
This meets #33's vector criterion without changing the vector/scorer path. The command below
uses 400 decisions, 3 warmups and 8 timed iterations, and includes worker creation:

```bash
dotnet run --project bench/Hyperplane.Bench -c Release -- --suite concurrency --dims 768 --hidden 1 --options 4 --rows 400 --warmup 3 --iterations 8 --seed 7
```

At issue #33's baseline `03c51b9` and with the coalescing change, the same Release harness below
(d=768, width 1, 400 decisions, 3 warmups, 8 iterations) measured prepared Choice at 37.5k/s versus
78.8k/s on 1 versus 4 workers before, and 38.5k/s versus 81.9k/s after. These are one run per revision,
not a statistical comparison. The vector path does not use the new reader: this documents the existing
snapshot-based parallel path, not a claimed vector optimization. Requests are separate per worker; worker
creation is timed and worker allocations are not measured. Shared-host load and the small synthetic head
limit generalization.

On the same CPU/runtime, Release builds before (`f83d24e`) and after moving content comparison out of
the scorer gate used the same updated harness. Two paired runs in before/after/after/before order used
400 decisions per iteration, d=768, four options, a synthetic generic head of width 1, three warmups and
eight timed iterations. Each worker owns a request; creation and synchronization are included. Shared-host,
GC and scheduling noise are substantial; these are not guarantees for other workloads.

```bash
dotnet run --project bench/Hyperplane.Bench -c Release -- --suite concurrency --dims 768 --hidden 1 --options 4 --rows 400 --warmup 3 --iterations 8 --seed 7
```

| Path | Workers | Before mean ms (two runs) | After mean ms (two runs) |
|---|---:|---:|---:|
| Inline Choice | 1 | 70.508, 90.756 | 88.321, 85.164 |
| Inline Choice | 4 | 68.439, 66.658 | 22.067, 20.660 |
| Prepared Choice | 1 | 11.515, 10.530 | 13.102, 10.426 |
| Prepared Choice | 4 | 5.330, 5.306 | 5.275, 5.456 |

Worker allocations are not included in this suite's calling-thread allocation column. For a single-thread
fitted-family run with the previous section's parameters, the new implementation allocated 45,885 bytes per
inline decision and 13,556 per typed decision; both remain within the regression budgets.

### Fitted-family decisions

Measured independently from the older default run below on the same CPU/runtime: 13th Gen Intel Core i7-13800H
(20 logical CPUs), Ubuntu 26.04.1 LTS x64, .NET runtime 10.0.15, SDK 10.0.404, Gsharp.NET.Sdk 0.5.698;
Release, workstation GC, tiered PGO enabled. Synthetic clustered unit vectors, data seed 7, three CV folds,
100 untimed warmups and 1,000 individually timed calls per row. The fit uses 200 examples for d=48 and 600
for d=768. Each result is one run, not a statistically controlled comparison; wall times can vary with host load,
JIT and GC.

```bash
dotnet run --project bench/Hyperplane.Bench -c Release -- --suite family-decide --dims 48 --fit-rows 200 --fit-classes 2 --folds 3 --warmup 100 --iterations 1000 --seed 7
dotnet run --project bench/Hyperplane.Bench -c Release --no-build -- --suite family-decide --dims 768 --fit-rows 600 --fit-classes 4 --folds 3 --warmup 100 --iterations 1000 --seed 7
```

| Benchmark | Size | Mean ms | p50 ms | Min ms | Throughput |
|---|---|---:|---:|---:|---:|
| inline Choice (Decide) | d=48, 2 classes | 0.073 | 0.071 | 0.058 | 13.8 k decisions/s |
| registered Choice (Decide) | d=48, 2 classes | 0.023 | 0.022 | 0.021 | 43.9 k decisions/s |
| inline Choice (Decide) | d=768, 4 classes | 0.895 | 1.096 | 0.270 | 1.1 k decisions/s |
| registered Choice (Decide) | d=768, 4 classes | 0.085 | 0.080 | 0.075 | 11.8 k decisions/s |

### Earlier default run

One default run (`dotnet run --project bench/Hyperplane.Bench -c Release`, 51 s wall time):

- CPU: 13th Gen Intel(R) Core(TM) i7-13800H (20 logical cores, `model name` from `/proc/cpuinfo`)
- Runtime: .NET 10.0.15 (SDK 10.0.404), Ubuntu 26.04.1 LTS x64, Gsharp.NET.Sdk 0.5.698, Release build
- Data: d = 768, seed 7; warmup 1, iterations 5 (fits 2)

| Suite | Benchmark | Size | Mean ms | p50 ms | Min ms | Throughput |
|---|---|---|---:|---:|---:|---:|
| geometric | register_index (JSON) | 2000×768 | 119.846 | 119.468 | 117.092 | 16.7 k rows/s |
| geometric | nearest_reference (Decide) | 2000 refs | 11.620 | 11.624 | 11.375 | 172.1 k refs/s |
| geometric | set_membership (SpaceOps) | 500 members | 426.670 | 425.637 | 423.673 | 1.2 k members/s |
| geometric | odd_one_out knn5 (SpaceOps) | 256 rows | 323.775 | 323.457 | 322.582 | 790.7 rows/s |
| geometric | population_shift (SpaceOps) | 2×200, 199 perms | 160.886 | 161.061 | 159.463 | 2.5 k rows/s |
| head | prepare question | d=768 h=512 k=8 | 3.761 | 3.773 | 3.519 | — |
| head | logits_batch (PreparedQuestion) | 1024 rows, d=768 h=512 k=8 | 901.374 | 899.981 | 898.489 | 1.1 k rows/s |
| head | index_apply (Decide) | 512 rows, d=768 h=512 k=8 | 458.090 | 456.878 | 455.649 | 1.1 k rows/s |
| head | stream_index NDJSON (StreamIndex) | 1024 rows, d=768 h=512 k=8 | 916.830 | 917.182 | 911.383 | 1.1 k rows/s |
| family | linear choice fit (C=1) | 600×768, 4 classes, 3-fold | 182.594 | 181.991 | 181.991 | 3.3 k rows/s |
| family | linear choice fit (C grid ×5) | 600×768, 4 classes, 3-fold | 398.468 | 369.306 | 369.306 | 1.5 k rows/s |
| family | ridge regression fit | 600×768, 3-fold ×3 | 10852.766 | 9244.973 | 9244.973 | 55.3 rows/s |
| family | kernel ridge regression fit | 600×768, 3-fold ×3 | 3150.886 | 2677.634 | 2677.634 | 190.4 rows/s |

### Reading the numbers

- Head scoring costs about 0.9 ms per row at d = 768, h = 512: the state half of the abstention MLP
  (512 × 768 multiply-adds per row) dominates and runs as scalar loops. `IndexApply` and `StreamIndex` add little
  on top of `LogitsBatch`, so JSON/NDJSON framing is not the bottleneck.
- `SetMembership` and odd-one-out are O(n²·d) in the member count (leave-one-out distances); keep reference sets
  to a few hundred rows for interactive use.
- `ridge` solves a d × d Cholesky system per alpha and CV fold; `kernel_ridge` works in the n × n dual and is
  faster when n < d.
