# Hyperplane

[![build](https://github.com/DavidObando/Hyperplane/actions/workflows/build.yml/badge.svg)](https://github.com/DavidObando/Hyperplane/actions/workflows/build.yml)
[![Hyperplane.NET](https://img.shields.io/nuget/v/Hyperplane.NET.svg?label=Hyperplane.NET)](https://www.nuget.org/packages/Hyperplane.NET/)
[![Hyperplane.Cider](https://img.shields.io/nuget/v/Hyperplane.Cider.svg?label=Hyperplane.Cider)](https://www.nuget.org/packages/Hyperplane.Cider/)
[![Hyperplane.Server](https://img.shields.io/nuget/v/Hyperplane.Server.svg?label=Hyperplane.Server)](https://www.nuget.org/packages/Hyperplane.Server/)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A Vector Decision Model (VDM) library for .NET, written in [G#](https://github.com/DavidObando/gsharp).**

Hyperplane brings the ideas of [Venn](https://github.com/markrussinovich/venn-vdm) to .NET. A frozen
**reader** turns content into reusable vectors once. A small **decision layer** then answers typed
questions over those vectors in microseconds, without calling a language model per decision:

- **Described options** scored by a generic head (the published `venn-1` head, or an uncalibrated cosine fallback).
- **Historical cases** in outcome stores: "which option worked best for states like this one?", with evidence IDs.
- **Fitted families** trained on your own labeled vectors: linear Choice, ridge / kernel-ridge regression,
  compiled bilinear outcome heads and residual Choice over `venn-1`.
- **Space operations** that need no head at all: nearest reference, set membership, population shift and
  counterfactual comparisons.

Answers are typed and honest: explicit `none` abstention, a `calibrated` flag, evidence IDs and "not a
posterior" labels on geometric tests. The core is pure G#, has no native dependencies and is NativeAOT compatible.

## TL;DR

```sh
# 1. Install the server tool
dotnet tool install --global Hyperplane.Server

# 2. Run the outcome-store quickstart (authored vectors, nothing is downloaded)
hyperplane-server quickstart

# 3. Serve the Decisions API with the deterministic test reader and the uncalibrated head
hyperplane-server --reader deterministic --heuristic --port 8000
```

Then ask a typed question:

```sh
curl -s http://127.0.0.1:8000/api/alpha/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "experimental:deterministic",
    "state": "I was charged twice on invoice #912",
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": {"billing": "Invoices and refunds", "support": "Product help", "other": null}
      }
    }
  }' | jq .
```

The deterministic reader hashes text into vectors, so its answers only show the wire format. For real
decisions, embed with the pinned `venn-1` reader (or the [Cider adapter](src/Hyperplane.Cider/README.md)),
send vectors, and load the head with `--download-head`.

## NuGet packages

| Package | Description |
| --- | --- |
| [`Hyperplane.NET`](https://www.nuget.org/packages/Hyperplane.NET/) | Core VDM library: profiles and vector tags, `IEmbedder` seam and embedding cache, safetensors reader, `venn-1` head loader and downloader, `DecisionService`, `DecisionsApi`, space operations, outcome stores and `OutcomeService`, event history, and trainable families. Pure managed code, NativeAOT compatible. |
| [`Hyperplane.Cider`](https://www.nuget.org/packages/Hyperplane.Cider/) | Optional reader adapter over [Cider](https://github.com/DavidObando/Cider) embedding backends (for example GGUF EmbeddingGemma via `Cider.Native`). |
| [`Hyperplane.Server`](https://www.nuget.org/packages/Hyperplane.Server/) | `hyperplane-server` .NET tool: local Decisions API plus Venn-compatible routes (`/decide-batch`, `/families`, `/indexes`, `/questions`, `/index-apply`, `/calibrations`, `/health`). |

```sh
dotnet add package Hyperplane.NET
```

## Library example

```gsharp
import Hyperplane

// Vector-native: no reader and the uncalibrated head; the caller supplies 4-d vectors.
let profile = EmbedderProfile("experimental:demo", "demo-reader", "0123456789abcdef0123456789abcdef01234567", 4, "Classification")
let service = DecisionService(HeadBundle.Heuristic(4), nil, nil, profile)
let request = Js.Parse("{\"state\": [0.9, 0.1, 0.0, 0.1], \"questions\": {\"team\": {\"type\": \"Choice\","
    + " \"instructions_vec\": [0.5, 0.5, 0.5, 0.5],"
    + " \"options\": [{\"label\": \"billing\", \"vector\": [1, 0, 0, 0]}, {\"label\": \"support\", \"vector\": [0, 1, 0, 0]}]}}}")
let answer = service.Decide(request)["answers"]!!["team"]!!
// answer: {"answer": "billing", "probabilities": {...}, "confidence": ..., "calibrated": false}
```

This snippet is compiled and checked by `test/Hyperplane.Tests/ReadmeExampleTests.gs`.

See [`src/Hyperplane/README.md`](src/Hyperplane/README.md) for complete examples covering decisions,
outcome stores, family training, [ranking candidates as rows](src/Hyperplane/README.md#ranking-new-candidates-as-rows)
and [pointwise ranking of unseen candidates](src/Hyperplane/README.md#pointwise-ranking-of-unseen-candidates).

## How it works

1. **Profiles.** Every vector, store, index and family carries a `VectorTag` (profile, revision,
   representation, dimensions). Mixing profiles is an error; vectors are never padded, truncated or relabeled.
2. **Generic head.** `venn-1` centers the question and options on the option centroid, scores options by
   cosine over a temperature, and predicts a `none` logit with a small MLP over `[state; question]`.
3. **Outcome learning.** Write back what happened (`outcome`) for each `(state, option)`; later decisions
   average the outcomes of the nearest cases per option, with `min_support`, a `goal` and epsilon-greedy
   propensities for use by external off-policy evaluators. IPS/SNIPS/ESS estimation itself is not implemented.
4. **Families.** When you have labels or outcomes, fit a family. Hyperplane trains without PyTorch, using
   hand-written gradients, L-BFGS and AdamW in float64, and persists weights with SHA-256 checks.

Read [`docs/DESIGN.md`](docs/DESIGN.md) for the math and [`docs/adr`](docs/adr) for the decisions behind it.
See [CONTRIBUTING.md](CONTRIBUTING.md) for development checks and when changes require an ADR.

### Operational bounds and recovery

- `PopulationShift` and `SetMembership` accept at most **512 rows**, including index-backed states; larger
  states return `413 / space_rows`. Population shift allows 512 rows per population.
- Regression kernel ridge is limited to **512 examples**. Regression CV accepts integer folds **2..20**,
  repeats **1..10**, and grids of **1..32 finite positive values**, subject to combined work/memory budgets.
  See [library limits](src/Hyperplane/README.md#families).
- Inline prepared questions use a **1024-entry bounded cache**; explicitly registered questions are retained.
- Calibration replacement is atomic. Invalid calibrations and family manifests are preserved/quarantined
  rather than blocking startup. File outcome stores durably append before publishing in memory and recover
  the shorter consistent prefix after a torn write.
- Text inputs contain 1..32768 UTF-16 code units; reader outputs must be finite, nonzero and dimensionally valid.
- Reader identity is separate from the asserted embedding profile. Complete identities bind embedding cache keys;
  unknown custom readers use memory-only caching unless legacy profile-only keys are explicitly enabled.
  `CachedEmbedder.PersistsToDisk` reports whether its optional directory is active; a supplied directory is
  ignored when the identity is incomplete. See the [Cider reader documentation](src/Hyperplane.Cider/README.md)
  for family provenance and compatibility details.
- Shared text readers can opt into bounded concurrent batching with
  [`CoalescingEmbedder`](src/Hyperplane/README.md#coalescing-concurrent-text-reads); the default remains serialized.
  Cider 0.1.34 adds exact batch metadata and separately opt-in
  [experimental native packing](src/Hyperplane.Cider/README.md#native-packing-experimental-explicitly-opt-in),
  with configuration-bound profiles and measured CPU/Vulkan limitations.
- Host-built feature vectors are supported through explicit `features` tags. Choice/regression states are
  unit-projected (zero stays zero); callers manage per-feature scaling. Outcome stores use raw squared-L2
  coordinates instead. See [feature input and limitations](src/Hyperplane/README.md#host-built-feature-vectors).
- Long-running decision, embedding, streaming and family-fit APIs accept cancellation tokens. Numerical loops
  cooperate with cancellation; canceled training does not publish a family. See
  [cancellation semantics](src/Hyperplane/README.md#cancellation).

## Venn or Cider?

[Cider](https://github.com/DavidObando/Cider) asks a small language model one question per decision and reads
the next-token logits: it is **stateless** and works from instructions alone. Hyperplane decides over **vectors**:
embed once, then decide many times, learn from outcomes and fit families. They compose: `Hyperplane.Cider` uses a
Cider embedding backend as Hyperplane's reader. Neither depends on the other otherwise.

## Building

```sh
dotnet build Hyperplane.slnx
dotnet test test/Hyperplane.Tests
dotnet run --project src/Hyperplane.Server -- --self-test
```

The SDK and G# compiler versions are pinned in `global.json`. Parity fixtures under
`test/Hyperplane.Tests/Fixtures` were generated from the Venn reference implementation by
`scripts/gen_fixtures.py`; set `HYPERPLANE_VENN1_DIR` to a downloaded `venn-1` head to run the real-head tests.
When unset or empty they are reported as skipped; a configured but invalid head fails the tests.

CI prints individual test names and retains TRX results for 14 days, including after test failures.
To capture equivalent local diagnostics, run:

```sh
dotnet test test/Hyperplane.Tests -c Release --logger "console;verbosity=normal" \
  --logger trx --results-directory out/test-results
```

Keep the console log, TRX file, commit and relevant test environment settings when reporting an
intermittent failure. Seeds are test-specific, not supplied by the xUnit runner; inspect the named test
and its inputs for fixed or runtime-generated seeds.

Package repository metadata and assembly informational versions identify the full Git HEAD commit.
On a dirty checkout this is only the base commit, not a claim that the built files match it; release
CI requires a clean checkout at the tag. A source archive or a build without Git has no verifiable
commit, so no commit is recorded and NBGV uses its no-Git version fallback. SourceLink Git queries
remain disabled for the SHA-256 repository; the commit metadata does not imply SourceLink support.
NBGV's existing non-release package version suffix may still use the SHA-1 mirror's short ID; it is
not the source commit. The full commit in the nuspec and informational version is the provenance ID.

## Attribution

Hyperplane is an independent port of the concepts, algorithms and wire formats of
[Venn](https://github.com/markrussinovich/venn-vdm) by Mark Russinovich (MIT). The `venn-1` head weights are
not redistributed; they are downloaded at runtime from Hugging Face and verified by SHA-256. See [NOTICE](NOTICE).

## License

[MIT](LICENSE)
