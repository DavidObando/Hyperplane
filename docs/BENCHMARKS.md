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
- **Suites.**
  - `geometric`: `RegisterIndex` from JSON, `NearestReference` through `DecisionService.Decide`, and the
    `SpaceOps` kernels behind `SetMembership` (leave-one-out k-NN cutoff), odd-one-out (`knn5`) and
    `PopulationShift` (permutation-calibrated RBF MMD).
  - `head`: question prewarm (`Prepare`), raw `PreparedQuestion.LogitsBatch`, `IndexApply` through `Decide`
    (≤ 512 rows) and NDJSON `StreamIndex` over a registered index.
  - `family`: `LinearChoiceFamily.Fit` (fixed C = 1 and the default 5-value C grid) and `RegressionFamily.Fit`
    (`ridge`, `kernel_ridge`), each with K-fold CV.

## Running

```bash
dotnet run --project bench/Hyperplane.Bench -c Release                 # full run, about 1 minute
dotnet run --project bench/Hyperplane.Bench -c Release -- --quick      # small sizes, about 20 s
dotnet run --project bench/Hyperplane.Bench -c Release -- --suite head --rows 4096 --iterations 10
dotnet run --project bench/Hyperplane.Bench -c Release -- --help       # all options
```

Progress goes to stderr and the markdown report to stdout, so `> results.md` captures just the report.
Options: `--suite geometric,head,family`, `--dims`, `--clusters`, `--refs`, `--members`, `--population`,
`--permutations`, `--rows`, `--options`, `--hidden`, `--fit-rows`, `--fit-classes`, `--folds`, `--iterations`,
`--fit-iterations`, `--warmup`, `--seed`.

## Results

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
