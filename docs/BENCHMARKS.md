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

### Coalescing real text decisions

On an i7-13800H and RTX 4060 Laptop GPU, Ubuntu 26.04.1, .NET 10.0.15, Cider.Native 0.1.33
llama.cpp Vulkan (`Vulkan1`), the following Release run used a BF16 EmbeddingGemma-2 GGUF with its
experimental Cider profile, mean pooling and no explicit prompt prefix. A synthetic heuristic head scored
four fixed texts (each sentence repeated eight times), with four dedicated workers and 200 decisions per
run. One shared GPU reader was reused in both modes; question registration and model loading were excluded.
Each mode got a 200-decision warmup, then runs were ordered serialized/coalesced/coalesced/serialized.
The coalescer used maximum batch 4, queue 32 and 5 ms collection delay.

| Mode | Decisions/s, two runs |
|---|---:|
| Default serialized reader | 108.62, 109.34 |
| Coalescing reader | 122.24, 119.55 |

After adding the pre-dispatch cancellation check, a second run with the same warmup and order measured
118.02 and 127.40 decisions/s serialized, versus 120.77 and 127.32 coalesced. The variation illustrates
why these short runs cannot establish a stable speedup or a small performance difference.

These are paired observations on a shared host, not a guarantee or a hardware/reader parity claim. Results
depend on text lengths, backend batch behavior, scheduling, GPU clocks and other load. Both modes use the
same reader and include decision/metadata construction, but exclude loading and worker creation.
Shorter texts or other devices can erase the gain. Repeat with:

```bash
dotnet run --project bench/DecisionThroughput -c Release -- "$HYPERPLANE_TEST_GGUF" "$HYPERPLANE_TEST_VULKAN_DEVICE"
```

### Decision path, d=768

On the same i7-13800H, Ubuntu 26.04.1 x64, .NET 10.0.15 and Gsharp.NET.Sdk 0.5.812, Release,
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
