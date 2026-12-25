# Hyperplane design

Hyperplane is a .NET port of the Vector Decision Model (VDM) ideas in
[Venn](https://github.com/markrussinovich/venn-vdm). This document describes the concepts, the math of each
primitive, and the boundaries of the library. Decisions and trade-offs are recorded in [`adr/`](adr).

The December 4–6 refinements cover [boundary validation](adr/0008-fail-closed-boundary-validation.md),
[custom field scorers](adr/0009-explicit-field-choice-scorers.md),
[stable ridge solves](adr/0010-stable-ridge-solves.md),
[centered Platt persistence](adr/0011-centered-platt-calibration.md),
[cancellation and server lifetime](adr/0012-compositional-cancellation-and-server-lifetime.md),
[snapshot reads and request batching](adr/0013-snapshot-reads-and-request-batching.md),
[native packing capacity](adr/0014-native-packing-capacity-and-metadata.md) and
[loaded native runtime identity](adr/0015-loaded-native-runtime-identity.md).

For numerical edge cases, see [centered training losses](adr/0004-training-without-torch.md),
[statistical input validation](adr/0008-fail-closed-boundary-validation.md) and
[signed outcome accumulation](adr/0018-online-learning.md).

## 1. Concepts

- **Reader.** A frozen embedding model that maps content (text, for the published profile) to a vector.
  Hyperplane does not ship a reader; it defines the `IEmbedder` seam and accepts vectors directly
  ([ADR-0001](adr/0001-vector-native-core-and-reader-seam.md)).
- **Profile.** The identity of a reader configuration: `EmbedderProfile(Id, Reader, Revision, Dimensions, Prompt)`.
  The built-in `venn-1` profile is EmbeddingGemma 2 at revision `f9972ac2…`, 768 dimensions, `Classification` prompt.
- **Vector tag.** `VectorTag(Profile, Revision, Representation, Dimensions, Fields)` travels with every store,
  index and family. Tags must match exactly; Hyperplane never pads, truncates or relabels vectors.
  Profiles named `experimental:*` must pin a 40-hex revision ([ADR-0003](adr/0003-profiles-tags-and-reader-honesty.md)).
- **Decision layer.** Small models over vectors: the generic head, outcome stores and fitted families.
- **Answers.** Typed (`answer`, `probabilities`, `confidence`, `calibrated`) with an explicit `none` outcome.
  Geometric tests say what they are ("not a posterior").

There are three ways to decide:

| Source of knowledge | Mechanism | Needs |
| --- | --- | --- |
| A description of the options | Generic head over option and question vectors | Nothing but vectors |
| What happened before | Outcome store: nearest historical cases per option | Logged outcomes |
| Labels for this task | A fitted family | 10+ labeled examples |

The managed `DecisionService` keeps a single registry snapshot per operation. Its source is split by
responsibility under `src/Hyperplane/Decisions`. The [typed API](adr/0019-typed-decisions-and-ownership.md)
shares registration, calibration and scorer selection with JSON. The optional Cider adapter can
escalate an abstention to a bounded model decision. The [HTTP server](adr/0017-server-admission-and-reader.md)
applies separate admission limits for general work, fits and streams. [Online learning](adr/0018-online-learning.md)
keeps incremental updates separate from publication.

## 2. Generic head (`CosineAbstentionHead`)

Inputs: a state `s`, a question vector `q` and option vectors `o₁…o_K`, all of dimension `d`.

1. **Prewarm.** Center on the option centroid `c = mean(oᵢ)`: `ôᵢ = unit(oᵢ − c)`, `q̂ = unit(q − c)`.
   The state is unit-normalized. Prewarmed questions are cached (`PreparedQuestion`).
2. **Option logits.** `ℓᵢ = cos(s, ôᵢ) / T`, with the head temperature `T`.
3. **None logit.** `ℓ_none = W₂ · GELU(W₁ [s; q̂] + b₁) + b₂ + none_intercept`, a 2d→512→1 MLP with the exact
   (erf) GELU. The question half of the first layer is precomputed per question.
4. **Probabilities** (as Venn's `server.py::decide`), with the calibration temperature `τ`
   (per family and kind, default `choice_temperature`):
   - `Choice` / `Score`: `p = softmax([ℓ₁…ℓ_K, ℓ_none] / τ)`. A `threshold` turns low-confidence answers into `none`.
   - `Noul`: `p_none = σ((ℓ_none − LSE(ℓ)) / τ)`, options `softmax(ℓ / τ) · (1 − p_none)`.
   - `Score` also reports `expected_score`, conditioned on not-none.

`HeadBundle.Heuristic` uses the same formulas with venn-1's published baseline temperature and a constant
none logit (a zero MLP). Its answers are uncalibrated unless a matching scoped calibration passes the report criteria.

The published head is loaded from `universal.safetensors` + `config.json`, verified against `manifest.json`
SHA-256 values, and pinned to the reader revision ([ADR-0002](adr/0002-venn1-head-parity-download-and-integrity.md)).
Prefer explicit `HeadBundle.Load(directory)`; `DecisionService` exposes the loaded generic snapshot's
directory and config/weights SHA-256 values, not a trusted artifact pin or per-answer family provenance.
See the [library guide](../src/Hyperplane/README.md#getting-a-head) for null and persistence semantics.

`TemperatureCalibration.Fit` fits `τ` by L-BFGS on `log τ` (clamped to [−5, 5]) to minimize the cross-entropy
of held-out logits. Calibrations use a version 2 envelope (`{"version":2,"records":{...},"scoped":{...}}`)
under `home`; unversioned and version 1 files migrate on the next write.
Replacement uses a same-directory pending file and atomic rename. Invalid startup calibrations are ignored
and preserved as a unique `*.invalid` file (or left in place if quarantine is not permitted).

## 3. Space operations (`SpaceOps`)

No head and no training; all answers carry "not a posterior" notes.

- **Nearest reference.** Per label, the best cosine score among its references; the margin between the top two
  labels; `σ(margin / T)` as a confidence and the top-k evidence IDs.
- **Set membership.** `centroid`: each row's squared distance to the centroid of the other rows (leave-one-out),
  turned into an outlier ranking. `knn5`: mean distance to the 5 nearest neighbours. Candidate vs members: a
  candidate is a member when its k-NN distance is at most the 95th percentile of the members' own distances.
- **Population shift.** RBF-kernel MMD between two batches with bandwidth `h`
  (`k(x, y) = exp(−‖x − y‖² / 2h²)`), a seeded permutation test (≥ 19, default 199 permutations),
  `p = (1 + #{MMD_perm ≥ MMD_obs}) / (permutations + 1)`, and effect size `√MMD`. The p-value is not P(shifted).
- **Counterfactual choice.** Compare choice logits for two option sets by option identity (added, removed, kept).
- **Index apply.** Run one prepared question over every row of a registered index. Inline responses are capped
  at 512 rows; larger runs stream NDJSON in batches.

Population shift and set membership accept at most 512 state rows, whether inline or from an index
(`413 / space_rows`); population shift permits 512 per population and checks kernel sizes in int64 before
allocation. Bandwidth and alpha must be finite, with bandwidth positive and alpha in (0,1).
Nearest reference scores each reference once and sorts evidence, so it is not subject to the quadratic-operation cap.
Inline regression row limits are checked before scoring.

Inline scorer preparation is bounded to 1024 cache entries with capacity eviction; explicitly registered
questions retain their own scorer references. `PrewarmCount` counts constructions, not current occupancy.

## 4. Outcome learning

`IOutcomeStore` is the adapter contract (Venn's `adapters.py`): a tag, a distance (built-in stores use squared L2
over supplied vectors, without normalization), `Search(vectors, options, k, filters, exactMatch)` returning `(id, outcome, distance)` per option,
and `Export()` for compiling. `InMemoryOutcomeStore` is brute-force and exact; `FileOutcomeStore` persists JSON
metadata plus binary vectors.
Appends flush both files durably before updating memory. Recovery trims unmatched vector bytes/rows and
incomplete case lines to the shorter consistent prefix, then repairs disk state before further writes.
If rollback or stream disposal fails, the instance refuses further writes; combined errors preserve the
original append failure first, every rollback failure next, and disposal failures last (cases then vectors).
Both streams are offered cleanup independently, and memory is published only after both close successfully.
Single failures retain their original exception and stack. Reopening repairs the consistent prefix; a complete
durable case can survive a failed close even though the failed append was not acknowledged in memory.
Healthy legacy stores with only `store.json` remain logically empty without creating missing data files.
Directories are single-writer (one store instance/process), not a multi-process transaction protocol.

`OutcomeService.DecideBatch` answers `nearest_outcome` questions for 1..128 states: for each option it reports
`mean`, `count`, `spread`, `mean_distance` and `evidence_ids` over the `k` nearest cases. Options below
`min_support` are unsupported (optionally valued by `unsupported_value`). The `goal` (`maximize` or `minimize`) picks the
answer; ties keep option order. With `epsilon`, the service samples an `action` epsilon-greedily and reports the
full `action_probability` propensity so that logged outcomes support off-policy evaluation.

`EventHistory` is an append-only, content-addressed event log: each event is canonical JSON hashed with SHA-256
and linked to its parents, so outcome lineage can be audited.

## 5. Families

Families are task-specific models fitted on vectors from one profile. All share split handling
(`train`/`selection`/`report` index lists, or seeded random splits), grouped cross-validation by `group_id`,
minimums (5 examples per label, 10 overall), a fitting report, and persistence with SHA-256 checks
([ADR-0005](adr/0005-persistence-format.md)). Training uses hand-written gradients in float64
([ADR-0004](adr/0004-training-without-torch.md)).

1. **Linear Choice** (`form: linear`). Multinomial logistic regression on unit states; serving states are
   normalized at scoring, including index rows. Objective
   `½‖W‖² + C · Σᵢ wᵢ · CEᵢ` with an unpenalized intercept, solved by L-BFGS. `C ∈ {0.01, 0.1, 1, 10, 100}`
   is chosen by 5-fold CV log loss; the temperature is fitted on out-of-fold logits. It never abstains (p_none = 0).
   Explicit `features` tags also admit zero states, which remain zero rather than unit length. The service
   does not learn per-feature scaling; see the [host feature guide](../src/Hyperplane/README.md#host-built-feature-vectors)
   for representation, provenance and input-path limits.
2. **Regression** (`objective: regress`). Ridge or RBF kernel ridge (Cholesky solves), with the penalty and kernel
   width chosen by repeated K-fold CV. An 80% prediction interval comes from residual quantiles. Trains from
   labeled examples, an index's outcomes, or an outcome-store partition. Optional text features
   (`log_words`, `log_chars`).
   Kernel ridge is capped at 512 examples, versus 1,000,000 for ridge. CV requires integer folds 2..20 and
   repeats 1..10; alpha/gamma/scale grids each contain 1..32 finite positive values, at most 256 settings
   combined. Work is bounded to 1024 CV fits and 32,000,000 out-of-fold prediction cells per registration.
3. **Compiled outcome head.** A rank-r (default 16) bilinear scorer `(s·Wᵤ) · (o·Wᵥ)` trained by AdamW on a
   store's export, either imitating the store's greedy policy (`bc`) or advantage-weighted (`awr`). It answers
   `nearest_outcome` questions with `family` set, without a nearest-neighbour lookup.
4. **Residual Choice** (`form: residual`, default). The frozen venn-1 head plus a learned residual: a rank-16
   bilinear scorer below 1000 examples, else a hidden-64 MLP, plus a hidden-64 abstention residual. Training
   samples episodes with variable K and about 30% none targets; AdamW with weight decay chosen from
   {0.001, 0.01, 0.1}, batch 128, up to 24 epochs with patience 4, by 5-fold CV. It is marked `calibrated` only
   with at least 500 report examples and a bootstrap ECE upper bound ≤ 0.05 by default.
   Family registration accepts `calibration_minimum_report_rows` (1..1000000) and
   `calibration_error_bar` (finite, 0..1); both are reported. Regression uses the same
   settings for the minimum report rows and the permitted distance of the coverage interval
   from its nominal level. Changing these criteria changes the meaning of `calibrated`.

### Scoped calibration

`DecisionService.RegisterScopedCalibration(family, body)` and `PUT /calibrations/{family}` accept a
native Choice `question` (or `{"question_ref":"..."}`), 200..10000 `states`, and `targets` indexing
the ordered options followed by `none`. `states` is a plural vector/text input or a tagged
`{"vectors":[...],"tag":...}`. `method` is `temperature` (default), `platt`, or `none` (threshold
only). Unknown body fields are rejected; scoped calibration does not support per-state weights. At least
200 distinct states are required after vector normalization and signed-zero canonicalization, so repeated,
scale-equivalent, or signed-zero variants cannot inflate the minimum. The report's `fit_rows` counts supplied
rows and `distinct_fit_states` records the normalized distinct count. Scoring is performed by the service, not
by accepting unverified logits.
Platt requires exactly two options and fits sigmoid(slope × (logit[1] − logit[0]) + intercept);
target 1 names the second option. None targets are excluded from fitting, and the original none
probability is preserved while the remaining mass is split between the two labels. Both classes and
overlapping, varying finite scores are required; separated data has no finite unregularized optimum.
Fits retain a centered representation to avoid large-offset cancellation. Scoped records persist optional
`center` and `centered_intercept` together, verify their consistency with slope/intercept on load, and include
them in calibrated scorer identity. Old uncentered records retain their original evaluation
([ADR-0011](adr/0011-centered-platt-calibration.md)).

Optional `target_accuracy` searches the fitting rows for the highest coverage at or above the requested
empirical answered accuracy. Argmax ties favor the first column and equal-confidence rows are included
together; serving abstains only when confidence is strictly below the threshold. Natural `none` answers
never count as answered, and coverage divides by all rows. The report returns threshold, coverage,
answered accuracy and count. If no nonempty representable selection meets the target, `attainable` and
`installed` are false, threshold is null, and no existing artifact is changed. These are sample estimates,
not guarantees of future accuracy. Explicit question thresholds override the learned threshold.

An optional separate `report_states` / `report_targets` evaluates the fitted distribution by bootstrap
ECE. Report rows must use the same tag and be distinct from fit rows after normalization; callers must
also ensure independent sampling and prevent other data leakage. The default calibrated bar is 500 report
rows and ECE upper 95% bound ≤ 0.05; `calibration_minimum_report_rows` and `calibration_error_bar`
override it and are always reported. Without a report slice, the fitted artifact is never marked calibrated.
Choice and IndexApply, including streamed and prepared questions, use the same artifact. Score, Noul,
geometry, regression, custom/field scorers and Decisions API score/noul translations do not use it.
`PlattCalibration.Fit` and `ThresholdCalibration.Search` remain available as standalone numerical helpers.

`DecisionService.RegisterFamily` validates a JSON body, fits, persists (when `home` is set) and atomically swaps
the family in, rebinding prepared questions that name it.
Embedding (including inline question text), fitting and scoring occur outside the registry lock. Each
question/stream captures a consistent family/scorer snapshot; a concurrent commit/delete affects subsequent
snapshots, not work already in flight. Reader calls use a separate lock for non-thread-safe embedders.
The opt-in `CoalescingEmbedder` instead owns one serial reader worker and admits concurrent service reads;
its bounded queue, cancellation and ownership rules are documented in the library README.
Writers serialize with each other, but weight staging, question rebinding and calibration serialization are
outside the registry lock. A question-version check retries rebinding after concurrent registration; only
the manifest switch and registry publication hold the lock. Deletion uses the same publication discipline.

### Family identity and lineage

The built-in registered linear, residual, ridge and kernel-ridge families expose `IFamily.Identity`.
Identity is lowercase SHA-256 of UTF-8 compact `CanonicalJson` (ordinal object keys, Python-style finite
number representation). Version 1 uses `identity_format: "hyperplane-family-identity-v1"`; newly service-fitted
families use v2, which also binds the full embedding profile (ID, reader, revision, dimensions and prompt).
Families with a reader identity use v3. `reader_identity` is canonical `ReaderIdentity` JSON; service-fitted
text data records the reader observed while embedding, while vector-only choice registration may accept this
object from the caller. Caller-supplied values are marked `reader_identity_source: "caller_asserted"` and that
source marker is included in the v3 family identity. It is an assertion, not an attestation of the vectors'
origin. Existing v1, v2 and v3 identities without that marker remain unchanged.
The canonical object contains the inference manifest fields, including tag, ordered labels/options, model and head parameters, weight
digests and shapes, temperature and flags, plus seed, `training_sha256` and `split_hashes`. It excludes the
family name, report metrics, wall time, generation UUID, paths and redundant legacy checksums. Thus renaming
or re-publishing the same model does not change its identity. Float weight digests use little-endian bytes.
Exact residual scorer float64 parameters are also persisted in a companion `.residual.f64` file; the
safetensors file remains available for compatibility. Residual universal-head scalar precision is persisted
separately so reload uses the same inference parameters.

`training_sha256` hashes a domain string and each ordered training row as framed canonical JSON: UTF-8 byte
count in ASCII decimal, `:`, then the UTF-8 JSON bytes. The domain is
`"hyperplane-family-training-v1"`. Choice rows contain vector, numeric label, effective row weight and optional
group and original text when supplied; regression rows contain vector, target and optional extra features and
original text. When choice option vectors or instructions are supplied as text, a framed context object
also records those texts in the digest. Service registration coalesces identical choice observations in
first-occurrence order, hashes their original vectors and effective weights, and fits normalized vectors.
Explicit split indices refer to input rows but split hashes refer to coalesced rows. Direct
`Fit` calls hash the supplied vectors. No raw rows or text are stored. Each split hash is SHA-256 of the UTF-8
canonical JSON array of ordered row indices for `train`, `selection` or `report`. The identity and digests are
stored in the manifest and checked on load. The digest is not a signature or proof that training occurred:
data owners need the original inputs to recompute it, and low-entropy inputs may be guessable.

Older manifests without identity/training digests remain usable. They get a model identity with unknown training
provenance (`family_provenance: "legacy"`), not a fabricated training digest or lineage. Custom `IFamily`
implementations default to a null identity and are labeled `custom`; caller-provided identities are not verified
by the built-in loaders. Public built-in family constructors copy their supplied reports and do not accept
training/split digests or embedding profiles from them as verified provenance; they are labeled `caller` until reloaded,
when their unverified provenance is labeled `legacy`. Existing v1 identities and direct `Fit` results lack a
verified reader/prompt binding: they remain usable based on their vector tag, and their identity is not silently
upgraded. V2 manifests require a matching reader and prompt; incompatible files remain in place for a compatible
service. Older software that does not understand v2 cannot validate those identities. The separately managed
`OutcomeHeadFamily` is not part of this registry or identity protocol.
The profile binding records the service's declared configuration, not a cryptographic attestation of its
weights or behavior. The service cannot verify the origin of caller-supplied or stored vectors; custom families
and unbound v1 families remain caller-supplied.

`DecisionService` snapshots the generic head at construction and built-in families at registration or load.
Inference, identity and calibration bindings use those private snapshots; changing `Bundle.Head` afterwards
does not change that service. Construct another service to use an edited head. `Family(name)` returns a
detached built-in family: edit it and call `CommitFamily` to publish a replacement. A modified fitted or
legacy model loses its unverified training/split claims and is published as `caller`, with no training lineage.
`RegressionAnswers` also snapshots caller-owned built-in regression families before scoring, so scores and
metadata describe the same model. Editing a fitted or legacy family strips its unverified training/split
claims and its embedding-profile binding from that snapshot without changing the caller's object; unchanged
verified claims remain intact.
`IFamily.Identity` on a caller-owned built-in remains computed from its current mutable contents. Generic and
residual scorers returned by `Question` are opaque views rather than exposing registry-owned mutable weights.
Do not mutate inputs concurrently with snapshotting or publication. Snapshot copies and identity hashes are
paid at construction/registration rather than on every registered decision; `Family` and caller-owned built-in
regression scoring also make copies. Custom families remain caller-owned, are not snapshotted, and their identity
and scorer mutability remain their responsibility.
Direct built-in `Save` and `FamilyStore.Commit` reject provenance claims if the current identity differs
from the fitted/loaded identity, or if those claims were caller-supplied. Refit, or remove
`training_sha256`, `split_hashes` and `embedding_profile` before saving without verified provenance.
Numerical training can differ across runtime/platform implementations, so the format is portable but does not
promise bit-identical trained weights across different numerical environments.
Refitting the same inputs after an upgrade can also change numerical parameters and family identity.
Identity names the fitted artifact, not just the training inputs; compatible loading does not refit it.

Native family answers and index-stream rows include `family_identity`, `family_provenance`, `scorer_type` and
`scorer_identity`; Decisions API answers put these in both `hyperplane` and `venn` metadata. For a two-option
generic fallback, family identity still names the fitted family while scorer identity names the actual generic
head and effective temperature. Optional question-level `require_family_scorer: true` checks the selected
option scorer before inference and returns `422 / scorer_unavailable` rather than using a generic scorer.
It is permitted as a `question_ref` override, does not alter scorer or calibration identity, and is not
a calibration guarantee. Family publication rebinds stored questions without enforcing the requirement;
the retained requirement is checked on subsequent requests against the newly selected scorer. Streaming
validates this before returning rows. Optional question-level `require_reader_match: true` additionally checks
text-derived states against the selected family's reader identity; it fails closed if either identity is
unavailable, is permitted on a `question_ref` override, and leaves vector-state behavior and scoring identity
unchanged. For a native family-backed `Noul` question, scorer identity hashes the
`hyperplane-family-noul-scorer-v1` domain, family identity, family temperature and generic choice temperature:
both temperatures affect its probabilities. Custom families without an identity still report a null scorer
identity. The Decisions API's `noul` maps to Choice scoring and retains the Choice scorer identity.
`DecisionService.FamilyHistory` exposes content-addressed `training_data`
and `fitted_family` events; `FamilyLineageHead(name)` points to the latter, whose parent is a real training
event containing the digest (not the digest misrepresented as an event ID). Events are appended only after
successful publication. `EventHistory` is in-memory: startup reconstructs lineage for currently persisted
verified families, not a durable history of superseded generations.

Scoped records bind the private family/model and actual generic-or-family scorer, full embedding profile,
baseline temperature, exact ordered labels and option vectors, instruction vector, original option and
instruction text when supplied, input kind (text versus vector) and input tag. Prewarmed streaming question
references permit only threshold, row cap and batch size overrides; changed question semantics require
registration of a new question. Indexes retain their input kind.
When an option includes both `vector` and descriptive `text`, the vector is scored and the text is retained
for semantic binding; the text is not re-embedded. Normalized questions retain instruction text as well.
Untagged vectors are an explicit caller assertion
that they use the service profile; their external provenance cannot be verified. Incompatible
records are ignored, including on K=2 fallback or family/head replacement, and fitting refuses publication if
the scorer changes during fitting. Family calibration flags are reused only for the full registered options
and, for residual families, the fitted instruction, with matching training input kind and report evidence.
Older family reports without input-kind provenance do not claim calibration. Scoped artifacts replace one another per family; deletion
removes the Choice artifact. Each in-flight request captures its scorer and artifact snapshot.

The old logits-only registration and numeric `SetCalibration` lack question/input provenance. They remain
readable and are migrated, but are **not applied by default**. Hosts needing legacy parity may explicitly
construct `DecisionService(..., allowUnboundCalibration: true)`; affected answers carry
`calibration_warning: "unbound legacy temperature"` and still do not claim calibration. The server defaults
to safe behavior and reports legacy registrations as inactive. Refit with scoped states to migrate safely.

Confirmed invalid family manifests or failed weight validation quarantine only that family instead of
blocking startup. Transient I/O/permission failures skip the family without renaming its manifest, so the
next startup can retry after access is restored. Runtime reader/profile/revision/dimension mismatches,
unavailable registered profiles or custom family loaders, and missing/incompatible legacy residual fallback
heads also skip without renaming. `FamilyCompatibilityException` makes that distinction explicit; builtin
loaders translate intrinsic stored-contract errors to `InvalidDataException`, while generic custom-loader
contract errors are preserved conservatively. Embedded residual heads are checked against the stored scorer,
not the current fallback head: inconsistent stored dimensions remain corruption, not configuration mismatch.

Long-running entry points accept optional cancellation tokens. An execution-context scope carries the token
through nested numerical helpers and parallel CV workers, which also use `ParallelOptions.CancellationToken`.
Rows, folds, permutations, optimizer/line-search iterations, epochs and batches check cooperatively.
Outcome-store distance sorting checks inside comparisons and unwraps the sorting framework's exception
wrapper to preserve `OperationCanceledException`. Memory-policy generation checks each option/evidence
aggregation and every 256 entries of the pooled-neighbor selection scan, including after adapter search
returns, so a large single search batch cannot mask cancellation until fitting begins.
Streaming restores the caller's context before yielding each chunk. Cancellation before publication cleans up
staged weights; after the manifest switch, the matching registry publication completes without interruption.
Custom regression/store adapters have backward-compatible cancellation hooks; noncooperative external calls
cannot be forcibly interrupted. HTTP tokens cover shutdown and detected I/O failures, but HttpListener cannot
signal a silent disconnect during CPU work. An optional HTTP `--request-timeout-ms` deadline covers body reads,
cooperative operations, writer waits and streams; default zero preserves unlimited duration. Expiry returns
`504 / deadline_exceeded` before output, or a best-effort terminal error and abort after stream output begins.

## 6. Wire compatibility

`DecisionsApi` implements the Decisions API (`model`, `state`, up to 32 named `questions` of
`choice`/`score`/`noul` with 1..256 `criteria`; one `null` criterion on Choice means none). Criteria are mapped to
internal `option-i` labels and probabilities are renormalized over client labels. Responses carry a `hyperplane`
metadata block and the same block under `venn` for client compatibility
([ADR-0006](adr/0006-server-wire-compatibility.md)). Venn extensions (`nearest_outcome`, `nearest_reference`,
`set_membership`, `population_shift`, `index_apply`) pass through.

## 7. Parity

Golden fixtures in `test/Hyperplane.Tests/Fixtures` were generated by running Venn's Python reference on
synthetic data (`scripts/gen_fixtures.py`). They cover numerics, the head (with a tiny synthetic head),
outcome-head logits/losses/digests, and real-head native/Decisions API cases gated by `HYPERPLANE_VENN1_DIR`.
The outcome digest follows PyTorch state-dict order (bias before child-module weights); unmarked 0.1.3 assets
also verify their legacy digest, while new saves use the canonical Venn algorithm marker.
Ridge chooses primal or dual storage by the smaller dimension, including CV preprocessing; the dual path
does not construct a discarded d×d Gram matrix. When the penalty is small relative to the centered data's
squared Frobenius norm (at most `sqrt(machine epsilon)` times that norm), wide ridge fitting and CV use
a one-sided Jacobi SVD of the centered rows instead of inverting a nearly singular dual Gram matrix.
The requested alpha is unchanged: resolved singular directions use `sigma/(sigma² + alpha)`.
Only numerically unresolved directions below `machine epsilon * max(rows, columns) * FrobeniusNorm`
are discarded, rather than flooring alpha or adding diagonal jitter.
Nonfinite dual Cholesky results also use this fallback, including zero-rank data with subnormal alpha.
Training/report values remain float64; persisted outcome/residual weights are float32, so reload/report drift
and universal training/inference drift at float32 tolerances are expected, not parity failures.

[Online learning](LEARNING.md) includes `OffPolicy.Estimate` (IPS/SNIPS/ESS) over logged action
propensities, `OnlineChoiceTrainer` and a bounded two-sample drift monitor. The caller must check
policy overlap; a finite estimate does not establish that unobserved actions have support.

Existing fixtures also cover
decide responses, event history hashes, and each family's forward pass, gradients and fitted weights. Where
Hyperplane uses its own seeded `Rng` (splits, folds, permutations, initial weights), results are deterministic
but not bit-identical to numpy's streams.
Numerical cancellation stress probes use execution-context-local internal observers and controller/worker
barriers inside permutation, CV projection, kernel, objective/gradient, training-batch and neighbor loops.
The controller cancels only after a real numerical phase reports progress; observer waits never use the
request token or throw cancellation themselves. A negative probe rejects cancellation during preprocessing.
Probes run in isolated child processes with bounded worker waits and a parent
watchdog. A deliberately noncooperative probe verifies that timeout exits also reap runaway worker threads.

## 8. Limitations

- Not calibrated across tasks: the generic head's probabilities are a starting point. Calibrate per task, or
  fit a family, before acting on confidence.
- Not a guardrail or a safety classifier.
- The venn-1 head is only meaningful with vectors from the pinned PyTorch reader. GGUF / llama.cpp vectors are
  close but not identical, so `Hyperplane.Cider` defaults to an `experimental:` profile.
- Indexes are in-memory. Outcome stores can also use a read-only memory map or approximate projection
  candidates with exact reranking ([ADR-0016](adr/0016-outcome-storage.md)); the latter trades recall
  for fewer distance evaluations.
- Built-in multi-vector "field" training is not implemented. Custom field families must bind an
  `IFieldChoiceScorer`; scoring passes every field, rejects invalid K+1 logits and refuses single-vector
  index rows rather than silently scoring only the first field
  ([ADR-0009](adr/0009-explicit-field-choice-scorers.md)).
- Training is single-machine CPU; residual fits on thousands of 768-d examples take minutes.

## 9. Packages and AOT

`Hyperplane.NET` has no reflection-based serialization (`System.Text.Json.Nodes` only) and no native code, and
is marked `IsAotCompatible` ([ADR-0007](adr/0007-native-aot-compatibility.md)). `test/Hyperplane.AotSmoke`
checks JIT vs NativeAOT output parity in CI.
