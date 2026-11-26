# Hyperplane.NET

Core library of [Hyperplane](https://github.com/DavidObando/Hyperplane): Vector Decision Models for .NET,
written in G# and ported from the ideas of [Venn](https://github.com/markrussinovich/venn-vdm).

A frozen reader turns content into vectors once; Hyperplane answers typed questions over those vectors.
The library is pure managed code with no native dependencies, and is NativeAOT compatible.

## Main types

| Area | Types |
| --- | --- |
| Profiles | `EmbedderProfile`, `VectorTag`, `Venn1`, `Profiles` |
| Readers | `IEmbedder`, `CachedEmbedder` (content-addressed LRU + optional file cache), `DeterministicEmbedder` (tests) |
| Generic head | `HeadBundle` (`Load`, `Resolve`, `Heuristic`), `HeadDownloader`, `CosineAbstentionHead`, `SafeTensors`, `PreparedQuestion`, `TemperatureCalibration` |
| Decisions | `DecisionService` (native requests, indexes, prepared questions, calibrations, families), `DecisionsApi` (Decisions API translator), `ContractError` |
| Space operations | `SpaceOps` (nearest reference, set membership, population shift, counterfactual choice) |
| Outcomes | `IOutcomeStore`, `InMemoryOutcomeStore`, `FileOutcomeStore`, `OutcomeService`, `OutcomeHeadFamily`, `EventHistory` |
| Families | `LinearChoiceFamily`, `RegressionFamily`, `ResidualChoiceFamily`, `FamilyStore`, `FamilyFormats` |
| Numerics | `VectorMath`, `Prob`, `Linalg`, `Lbfgs`, `AdamW`, `Rng` |

## Getting a head

```gsharp
// Download venn-1 (pinned revision, SHA-256 verified) into the user cache, then load it.
let directory = HeadDownloader.DownloadAsync().Result
let bundle = HeadBundle.Load(directory)

// Or: use HYPERPLANE_HEAD_DIR / the default cache when present, else the uncalibrated heuristic head.
let resolved = HeadBundle.Resolve()
```

The head is tied to the `venn-1` profile (EmbeddingGemma 2, 768 dimensions, `Classification` prompt).
Vectors from any other reader must use an `experimental:` profile and a fitted family or the heuristic head.

## Deciding

`DecisionService.Decide` takes Venn's native request: a `state` (a vector, `{"vectors": [...]}`, an
`index_ref`, or text when a reader is configured) and named `questions` of type `Choice`, `Score`, `Noul`,
`IndexApply`, `NearestReference`, `SetMembership` or `PopulationShift`. Options are labeled vectors and the
question is an `instructions_vec`. `DecisionsApi.Decide(service, request)` accepts the Decisions API wire
format (`model`, `state`, `questions` of `choice`/`score`/`noul` with text `criteria`) and needs a reader.

## Outcome stores

Register an `IOutcomeStore` with `service.Outcomes.RegisterStore(store)`, then call
`service.DecideBatch(states, questions)` with `nearest_outcome` questions to get per-option means, counts,
spreads and evidence IDs from the nearest historical cases, with `min_support`, `goal` (`max`/`min`) and
epsilon-greedy propensities. Write outcomes back with `IWritableOutcomeStore.Add`.

## Families

`service.RegisterFamily(name, body)` trains, persists (when the service has a `home`) and switches in a family:

- Choice: `{"form": "residual" | "linear", "examples": [{"state": [...], "label": "a", "group_id"?: "g"}],
  "options": [{"label": "a", "vector": [...]}], "instructions_vec": [...], "seed"?, "split"?, "cv"?, "class_weight"?}`
- Regression: `{"objective": "regress", "examples": [{"state": [...], "price": 12.5}], "target": "price"}`, or
  `{"objective": "regress", "from_store": "<index or outcome-store handle>", "target"?: "<partition>"}`, with
  optional `"form": "ridge" | "kernel_ridge"`, `"alphas"`, `"cv"`.

Questions then name the family (`"family": "<name>"`). Compiled outcome heads are trained with
`service.Outcomes.RegisterFamily(name, fromStore, options, ...)`.

See the repository's [DESIGN.md](https://github.com/DavidObando/Hyperplane/blob/main/docs/DESIGN.md) for the math.
