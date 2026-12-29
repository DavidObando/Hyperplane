# Hyperplane

[![build](https://github.com/DavidObando/Hyperplane/actions/workflows/build.yml/badge.svg)](https://github.com/DavidObando/Hyperplane/actions/workflows/build.yml)
[![Hyperplane.NET](https://img.shields.io/nuget/v/Hyperplane.NET.svg?label=Hyperplane.NET)](https://www.nuget.org/packages/Hyperplane.NET/)
[![Hyperplane.Cider](https://img.shields.io/nuget/v/Hyperplane.Cider.svg?label=Hyperplane.Cider)](https://www.nuget.org/packages/Hyperplane.Cider/)
[![Hyperplane.Server](https://img.shields.io/nuget/v/Hyperplane.Server.svg?label=Hyperplane.Server)](https://www.nuget.org/packages/Hyperplane.Server/)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Learn from experience. Decide in microseconds.**

**[Documentation and interactive demos](https://davidobando.github.io/Hyperplane/)** for Hyperplane and Cider.

Hyperplane is an embeddable vector decision engine for .NET. Encode content once, then ask many
questions without calling a language model for each answer. A [registered vector decision](docs/BENCHMARKS.md#decision-path-d768)
averaged 34 microseconds in one four-class benchmark. That excludes embedding and is not a latency guarantee.

| | Example | API |
| --- | --- | --- |
| **Decide** | Route a ticket or abstain when uncertain | `DecisionService`, `VectorDecision` |
| **Remember** | Find which action worked in similar cases, with evidence IDs | `OutcomeService`, outcome stores |
| **Learn** | Fit a model from labeled examples or update it as labels arrive | [Families](src/Hyperplane/README.md#families), [online learning](docs/LEARNING.md) |
| **Compare** | Detect changes in incoming data or evaluate a proposed policy | `SpaceOps`, `PopulationDriftMonitor`, `OffPolicy` |

The core is written in [G#](https://github.com/DavidObando/gsharp), is NativeAOT compatible and has
no native dependencies. The [Cider adapter](src/Hyperplane.Cider/README.md) is optional.

## Try Dispatch: Hyperplane + Cider

From a source checkout with the .NET 11 SDK and the .NET 10 runtime:

```sh
dotnet run --project samples/Dispatch -c Release
```

Open **[127.0.0.1:5078](http://127.0.0.1:5078/)**. Route a mixed billing and support ticket,
change the confidence threshold, and record whether the proposed route worked. Send it again
to see how a previous outcome changes the decision. No external tool is executed.

The default demo uses authored features and scripted Cider logits, without model downloads.
For real embeddings, System One decisions and grammar-constrained arguments, see the
[local model setup](samples/Dispatch/README.md). To try the routing without cloning anything, use the
[browser version](https://davidobando.github.io/Hyperplane/docs/together/hybrid-routing).

## Start with vectors

Here two authored coordinates represent billing and support evidence. Register the question once;
the scoring path needs no JSON request or response.

<!-- G# samples use the theme-aware ANSI palette from the gsharp README, because
     GitHub cannot highlight G#. Keywords: ESC[35m. Types: ESC[36m. Strings: ESC[91m.
     Numbers: ESC[32m. Comments: ESC[34m. To edit one, change its fence to gsharp,
     write plain code and run: python3 scripts/highlight_gsharp.py -->

In C#:

```csharp
using Hyperplane;

var profile = new EmbedderProfile("experimental:tickets", "demo",
    "0123456789abcdef0123456789abcdef01234567", 2, "none");
var service = new DecisionService(profile: profile);
var question = service.RegisterVectorQuestion([1, 1], [
    new VectorOption("billing", [1, 0]),
    new VectorOption("support", [0, 1])
]);
var decision = service.DecideVector([0.9f, 0.1f], question, 0.8);
Console.WriteLine(decision.Answer); // billing
```

The same program in G#:

```ansi
[35mimport[0m Hyperplane

[35mlet[0m profile = [36mEmbedderProfile[0m([91m"experimental:tickets"[0m, [91m"demo"[0m,
    [91m"0123456789abcdef0123456789abcdef01234567"[0m, [32m2[0m, [91m"none"[0m)
[35mlet[0m service = [36mDecisionService[0m(profile: profile)
[35mlet[0m question = service.RegisterVectorQuestion([][36mfloat32[0m{[32m1[0m, [32m1[0m}, [][36mVectorOption[0m{
    [36mVectorOption[0m([91m"billing"[0m, [][36mfloat32[0m{[32m1[0m, [32m0[0m}),
    [36mVectorOption[0m([91m"support"[0m, [][36mfloat32[0m{[32m0[0m, [32m1[0m})
})
[35mlet[0m decision = service.DecideVector([][36mfloat32[0m{[32m0.9F[0m, [32m0.1F[0m}, question, [32m0.8[0m)
[36mConsole[0m.WriteLine(decision.Answer) [34m// billing[0m
```

G# collection literals name their element type (`[]float32{1, 1}`) where C# infers it from the parameter.

`none` means the model abstained. `Calibrated` is false for this heuristic example. Check the
scorer and calibration metadata before using confidence as a production threshold.

## Try the HTTP API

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

The deterministic reader hashes text into vectors, so its answers only show the wire format.
For real text, use the [local GGUF reader](src/Hyperplane.Server/README.md#local-gguf-reader).
Use the learned `venn-1` head only with its pinned reader profile.

## NuGet packages

| Package | Description |
| --- | --- |
| [`Hyperplane.NET`](https://www.nuget.org/packages/Hyperplane.NET/) | Core VDM library: profiles and vector tags, `IEmbedder` seam and embedding cache, safetensors reader, `venn-1` head loader and downloader, `DecisionService`, `DecisionsApi`, space operations, outcome stores and `OutcomeService`, event history, and trainable families. Pure managed code, NativeAOT compatible. |
| [`Hyperplane.Cider`](https://www.nuget.org/packages/Hyperplane.Cider/) | `CiderEmbedder` and `HybridRouter` for local embeddings and conditional System One decisions. |
| [`Hyperplane.Server`](https://www.nuget.org/packages/Hyperplane.Server/) | `hyperplane-server` .NET tool: local Decisions API plus Venn-compatible routes (`/decide-batch`, `/families`, `/indexes`, `/questions`, `/index-apply`, `/calibrations`, `/health`). |

```sh
dotnet add package Hyperplane.NET
```

## Native JSON example

```ansi
[35mimport[0m Hyperplane

[34m// Vector-native: no reader and the uncalibrated head; the caller supplies 4-d vectors.[0m
[35mlet[0m profile = [36mEmbedderProfile[0m([91m"experimental:demo"[0m, [91m"demo-reader"[0m, [91m"0123456789abcdef0123456789abcdef01234567"[0m, [32m4[0m, [91m"Classification"[0m)
[35mlet[0m service = [36mDecisionService[0m([36mHeadBundle[0m.Heuristic([32m4[0m), [35mnil[0m, [35mnil[0m, profile)
[35mlet[0m request = [36mJs[0m.Parse([91m"{\"state\": [0.9, 0.1, 0.0, 0.1], \"questions\": {\"team\": {\"type\": \"Choice\","[0m
    + [91m" \"instructions_vec\": [0.5, 0.5, 0.5, 0.5],"[0m
    + [91m" \"options\": [{\"label\": \"billing\", \"vector\": [1, 0, 0, 0]}, {\"label\": \"support\", \"vector\": [0, 1, 0, 0]}]}}}"[0m)
[35mlet[0m answer = service.Decide(request)[[91m"answers"[0m]!![[91m"team"[0m]!!
[34m// answer: {"answer": "billing", "probabilities": {...}, "confidence": ..., "calibrated": false}[0m
```

This snippet is compiled and checked by `test/Hyperplane.Tests/ReadmeExampleTests.gs`.

See [`src/Hyperplane/README.md`](src/Hyperplane/README.md) for complete examples covering decisions,
outcome stores, family training, [ranking candidates as rows](src/Hyperplane/README.md#ranking-new-candidates-as-rows)
and [pointwise ranking of unseen candidates](src/Hyperplane/README.md#pointwise-ranking-of-unseen-candidates).

## How it works

1. **Profiles.** Tags bind vector spaces to a profile, revision, representation, dimensions and field order.
   Raw arrays carry no provenance; supply only vectors from the configured space.
2. **Generic head.** `venn-1` centers the question and options on the option centroid, scores options by
   cosine over a temperature, and predicts a `none` logit with a small MLP over `[state; question]`.
3. **Outcome learning.** Write back what happened (`outcome`) for each `(state, option)`; later decisions
   average the outcomes of the nearest cases per option, with `min_support`, a `goal` and epsilon-greedy
   propensities. [Evaluate a target policy](docs/LEARNING.md) with IPS, SNIPS and effective sample size.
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
  The Cider adapter adds exact batch metadata and separately opt-in
  [experimental native packing](src/Hyperplane.Cider/README.md#native-packing-experimental-explicitly-opt-in),
  with configuration-bound profiles and measured CPU/Vulkan limitations.
- Host-built feature vectors are supported through explicit `features` tags. Choice/regression states are
  unit-projected (zero stays zero); callers manage per-feature scaling. Outcome stores use raw squared-L2
  coordinates instead. See [feature input and limitations](src/Hyperplane/README.md#host-built-feature-vectors).
- Long-running decision, embedding, streaming and family-fit APIs accept cancellation tokens. Numerical loops
  cooperate with cancellation; canceled training does not publish a family. See
  [cancellation semantics](src/Hyperplane/README.md#cancellation).

## Hyperplane and Cider

[Cider](https://github.com/DavidObando/Cider) runs local models: it embeds text, scores bounded questions
from logits and generates constrained text. Hyperplane decides over vectors and learns from experience.
`HybridRouter` scores a catalog in Hyperplane and sends only the shortlisted options to Cider on abstention.
The [Dispatch app](samples/Dispatch) adds outcome recall and generates a proposed call for the host to validate.

Hyperplane uses [Cider 0.1.65](build/CiderVersion.props) with llama.cpp **b13696**. Use the
[matching native runtime](src/Hyperplane.Cider/README.md#native-runtime) for your platform.
The bundled macOS runtime requires Apple silicon.

## Building

```sh
dotnet build Hyperplane.slnx
dotnet test test/Hyperplane.Tests
dotnet run --project src/Hyperplane.Server -- --self-test
```

The SDK and G# compiler versions are pinned in `global.json`. The build uses the .NET 11 SDK; projects and
packages still target `net10.0`, so running tests and samples also needs the .NET 10 runtime. Parity fixtures under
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
