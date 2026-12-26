package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.IO
import System.Linq
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks
import Xunit

public class PointwiseTests {
    private func Profile() EmbedderProfile -> EmbedderProfile(
        "experimental:demo",
        "demo-reader",
        "0123456789abcdef0123456789abcdef01234567",
        4,
        "Classification"
    )

    private func Context(group int32)[]float32 -> []float32{1, float32(group) * 0.003f, 0.3f, 0.4f}

    private func Candidate(group int32, positive bool)[]float32 -> []float32{
        1,
        if positive {
            1.0f
        } else {
            -1.0f
        },
        float32(group) * 0.003f,
        0.25f
    }

    private func Examples() JsonArray {
        let rows = JsonArray()
        for g in 0 ... 160 {
            for label in 0 ... 2 {
                let row = JsonObject()
                row["context"] = Js.FromVector(Context(g))
                row["candidate"] = Js.FromVector(Candidate(g, label == 1))
                row["group_id"] = "group-$g"
                row["outcome"] = label
                Js.Add(rows, row)
            }
        }
        return rows
    }

    private func Body() JsonObject {
        let body = JsonObject()
        body["objective"] = "pointwise"
        body["examples"] = Examples()
        body["calibration_minimum_report_rows"] = 20
        body["calibration_error_bar"] = 1.0
        return body
    }

    private func Request() JsonObject {
        let state = Js.FromMatrix([][]float32{Candidate(161, false), Candidate(162, true), Candidate(163, true)})
        let question = JsonObject()
        question["type"] = "Rank"
        question["family"] = "quality"
        question["context"] = Js.FromVector(Context(161))
        question["ids"] = Js.FromStrings([]string{"bad", "good-a", "good-b"})
        let questions = JsonObject()
        questions["ranking"] = question
        let request = JsonObject()
        request["state"] = state
        request["questions"] = questions
        return request
    }

    @Fact
    public func MixedOutcomeGroupsRemainDisjointAndReproducible() {
        let contexts = List[[]float32]()
        let candidates = List[[]float32]()
        let labels = List[int32]()
        let groups = List[string]()
        for g in 0 ... 30 {
            for label in 0 ... 2 {
                contexts.Add(Context(g))
                candidates.Add(Candidate(g, label == 1))
                labels.Add(label)
                groups.Add("g-$g")
            }
        }
        let split = PointwiseSplit.Create(
            contexts.ToArray(),
            candidates.ToArray(),
            labels.ToArray(),
            groups.ToArray(),
            7
        )
        let again = PointwiseSplit.Create(
            contexts.ToArray(),
            candidates.ToArray(),
            labels.ToArray(),
            groups.ToArray(),
            7
        )
        Assert.Equal(split.Train, again.Train)
        Assert.Equal(split.Selection, again.Selection)
        Assert.Equal(split.Report, again.Report)
        let partitions = []([]int32){split.Train, split.Selection, split.Report}
        let owners = Dictionary[string, int32]()
        for p in 0 ... partitions.Length {
            let outcomes = HashSet[int32]()
            for i in partitions[p] {
                outcomes.Add(labels[i])
                if owners.TryGetValue(groups[i], out let previous) {
                    Assert.Equal(p, previous)
                } else {
                    owners[groups[i]] = p
                }
            }
            Assert.Equal(2, outcomes.Count)
        }
        let components = PointwiseSplit.Components(
            contexts.ToArray(),
            candidates.ToArray(),
            labels.ToArray(),
            groups.ToArray()
        )
        let folds = PointwiseSplit.Folds(components, labels.ToArray(), split.Train, 7)
        Assert.Equal(3, folds.Length)
        let foldOwners = Dictionary[string, int32]()
        for f in 0 ... folds.Length {
            let outcomes = HashSet[int32]()
            for i in folds[f] {
                outcomes.Add(labels[i])
                if foldOwners.TryGetValue(groups[i], out let previous) {
                    Assert.Equal(f, previous)
                } else {
                    foldOwners[groups[i]] = f
                }
            }
            Assert.Equal(2, outcomes.Count)
        }
        let originalContext = contexts[2]
        contexts[2] = contexts[0]
        let sameContext = PointwiseSplit.Create(
            contexts.ToArray(),
            candidates.ToArray(),
            labels.ToArray(),
            groups.ToArray(),
            7
        )
        Assert.True(
            []([]int32){sameContext.Train, sameContext.Selection, sameContext.Report}.Any(
                part -> part.Contains(0) && part.Contains(2)
            )
        )
        contexts[2] = originalContext
        candidates[0][3] = 0.0f
        candidates[2] = candidates[0].ToArray()
        candidates[2][3] = -0.0f
        let connected = PointwiseSplit.Create(
            contexts.ToArray(),
            candidates.ToArray(),
            labels.ToArray(),
            groups.ToArray(),
            7
        )
        Assert.True(
            []([]int32){connected.Train, connected.Selection, connected.Report}.Any(
                part -> part.Contains(0) && part.Contains(2)
            )
        )
        using let cancel = CancellationTokenSource()
        cancel.Cancel()
        Assert.Throws[OperationCanceledException](
            () -> PointwiseSplit.Create(
                contexts.ToArray(),
                candidates.ToArray(),
                labels.ToArray(),
                groups.ToArray(),
                cancellationToken: cancel.Token
            )
        )
    }

    @Fact
    public func RankUnseenCandidatesIsStableAndSurvivesReload() {
        let home = Path.Combine(Environment.CurrentDirectory, "pointwise-test-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(home)
        try {
            let profile = Profile()
            let service = DecisionService(HeadBundle.Heuristic(4), nil, home, profile)
            let report = service.RegisterFamily("quality", Body())
            Assert.True(Js.Bool(report["calibrated"])!!, Js.Write(report))
            let insufficient = Body()
            insufficient["calibration_minimum_report_rows"] = 1000
            Assert.False(Js.Bool(service.RegisterFamily("insufficient", insufficient)["calibrated"])!!)
            let scarce = Body()
            let scarceRows = scarce["examples"]!!.AsArray()
            for i in 12 ... scarceRows.Count {
                scarceRows[i]!!["outcome"] = 0
            }

            let scarceReport = service.RegisterFamily("scarce", scarce)
            Assert.False(Js.Bool(scarceReport["calibrated"])!!)
            Assert.False(Js.Bool(scarceReport["temperature_fitted"])!!)
            let request = Request()
            let result = service.Decide(request)["answers"]!!["ranking"]!!
            let rows = result["rows"]!!.AsArray()
            Assert.Equal("bad", Js.Str(rows[2]!!["id"]))
            Assert.True(Js.Num(rows[0]!!["probability"])!!> Js.Num(rows[2]!!["probability"])!!)
            Assert.True(Js.Bool(result["calibrated"])!!)
            Assert.Equal(1.0, rows.Sum(row -> Js.Num(row!!["rank_weight"])!!), 10)
            let index = service.RegisterIndex(request["state"], request["questions"]!!["ranking"]!!["ids"])
            let indexRequest = Request()
            indexRequest["state"] = Js.Parse("{\"index_ref\":\"$index\"}")
            indexRequest["questions"]!!["ranking"]!!.AsObject().Remove("ids")
            let indexed = service.Decide(indexRequest)["answers"]!!["ranking"]!!["rows"]!!.AsArray()
            for i in 0 ... rows.Count {
                Assert.Equal(Js.Str(rows[i]!!["id"]), Js.Str(indexed[i]!!["id"]))
                Assert.Equal(Js.Num(rows[i]!!["probability"])!!, Js.Num(indexed[i]!!["probability"])!!)
            }
            let shuffled = Request()
            shuffled["state"] = Js.FromMatrix(
                [][]float32{Candidate(163, true), Candidate(161, false), Candidate(162, true)}
            )
            shuffled["questions"]!!["ranking"]!!["ids"] = Js.FromStrings([]string{"good-b", "bad", "good-a"})
            let permutation = service.Decide(shuffled)["answers"]!!["ranking"]!!["rows"]!!.AsArray()
            Assert.Equal(Js.Write(rows), Js.Write(permutation))
            let ties = Request()
            ties["state"] = Js.FromMatrix([][]float32{Candidate(161, true), Candidate(161, true)})
            ties["questions"]!!["ranking"]!!["ids"] = Js.FromStrings([]string{"z", "a"})
            let tiedRows = service.Decide(ties)["answers"]!!["ranking"]!!["rows"]!!.AsArray()
            Assert.Equal("a", Js.Str(tiedRows[0]!!["id"]))
            Assert.Equal("z", Js.Str(tiedRows[1]!!["id"]))
            let reopened = DecisionService(HeadBundle.Heuristic(4), nil, home, profile)
            Assert.Equal(Js.Write(result), Js.Write(reopened.Decide(request)["answers"]!!["ranking"]))
            let apiRequest = Request()
            let apiState = JsonObject()
            apiState["vectors"] = Js.Clone(apiRequest["state"])
            apiRequest["state"] = apiState
            apiRequest["model"] = profile.Id
            apiRequest["questions"]!!["ranking"]!!["type"] = "rank"
            let apiRows = DecisionsApi.Decide(service, apiRequest)["answers"]!!["ranking"]!!["rows"]
            Assert.Equal(Js.Write(rows), Js.Write(apiRows))
            let expected = Js.Write(result)
            Parallel.For(
                0,
                20,
                _ -> {
                    Assert.Equal(expected, Js.Write(service.Decide(Request())["answers"]!!["ranking"]))
                }
            )
            using let cancelled = CancellationTokenSource()
            cancelled.Cancel()
            Assert.Throws[OperationCanceledException](() -> service.Decide(Request(), cancelled.Token))
            let snapshot = (service.Family("quality") as PointwiseFamily)!!
            let before = snapshot.Identity
            snapshot.Report["calibration_error_bar"] = 0.001
            Assert.NotEqual(before, snapshot.Identity)
            Assert.False(snapshot.Calibrated)
            Assert.Throws[InvalidOperationException](() -> snapshot.Save(Path.Combine(home, "tampered")))
            let unverified = PointwiseFamily("manual", service.TextTag, [12]float64, 0.0, 1.0, true, JsonObject())
            Assert.False(unverified.Calibrated)
            Assert.Throws[InvalidOperationException](() -> unverified.Save(Path.Combine(home, "unverified")))
            Assert.Equal(expected, Js.Write(service.Decide(Request())["answers"]!!["ranking"]))
            let underflow = PointwiseFamily(
                "underflow",
                service.TextTag,
                [12]float64,
                -10000.0,
                1.0,
                false,
                JsonObject()
            )
            service.CommitFamily(underflow)
            let underflowRequest = Request()
            underflowRequest["questions"]!!["ranking"]!!["family"] = "underflow"
            let zeroRows = service.Decide(underflowRequest)["answers"]!!["ranking"]!!["rows"]!!.AsArray()
            Assert.Equal("bad", Js.Str(zeroRows[0]!!["id"]))
            for row in zeroRows {
                Assert.Equal(0.0, Js.Num(row["probability"])!!)
                Assert.Equal(1.0 / 3.0, Js.Num(row["rank_weight"])!!, 12)
            }

            request["questions"]!!["ranking"]!!["ids"] = Js.FromStrings([]string{"a", "a", "b"})
            Assert.Equal("rank_candidates", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
            request["questions"]!!["ranking"]!!["family"] = "missing"
            Assert.Equal("family_kind", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
            let malformed = Request()
            malformed["questions"]!!["ranking"]!!["context"] = Js.Parse("[1,2]")
            Assert.Equal("invalid_vector", Assert.Throws[ContractError](() -> service.Decide(malformed)).Code)
            var invalid = Body()
            invalid["examples"]!![0]!!["outcome"] = 2
            Assert.Throws[ContractError](() -> service.RegisterFamily("invalid", invalid))
            invalid = Body()
            for row in invalid["examples"]!!.AsArray() {
                row["outcome"] = 1
            }

            Assert.Throws[ContractError](() -> service.RegisterFamily("one-class", invalid))
            let q = Js.Parse(
                "{\"type\":\"IndexApply\",\"family\":\"quality\",\"instructions_vec\":[1,0,0,0],\"options\":[{\"label\":\"yes\",\"vector\":[1,0,0,0]}]}"
            )!!.AsObject()
            Assert.Equal("family_kind", Assert.Throws[ContractError](() -> service.StreamIndex(index, q)).Code)
            let stored = FamilyStore(Path.Combine(home, "registry", "families"))
            let metadataPath = Path.Combine(stored.Directory, stored.Key("quality") + ".json")
            let metadata = Js.Parse(File.ReadAllText(metadataPath))!!
            let generation = Js.Str(metadata["generation"])!!
            let file = Path.Combine(stored.Directory, generation + ".pointwise.f64")
            let bytes = File.ReadAllBytes(file)
            bytes[0] = bytes[0] ^ 1
            File.WriteAllBytes(file, bytes)
            let corrupted = DecisionService(HeadBundle.Heuristic(4), nil, home, profile)
            Assert.Null(corrupted.Family("quality"))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func RankAcceptsReaderMatchFlagForVectorStates() {
        let service = DecisionService(HeadBundle.Heuristic(4), nil, nil, Profile())
        service.RegisterFamily("quality", Body())
        let request = Request()
        request["questions"]!!["ranking"]!!["require_reader_match"] = true
        Assert.NotNull(service.Decide(request)["answers"]!!["ranking"])
    }

    @Fact
    public func FeaturesRequireMatchingTags() {
        let profile = Profile()
        let service = DecisionService(HeadBundle.Heuristic(4), nil, nil, profile)
        let tag = VectorTag(profile.Id, profile.Revision, "features", 4, []string{"a", "b", "c", "d"})
        let body = Body()
        body["tag"] = tag.ToJson()
        service.RegisterFamily("quality", body)
        let request = Request()
        let state = JsonObject()
        state["vectors"] = Js.Clone(request["state"])
        state["tag"] = tag.ToJson()
        request["state"] = state
        let result = service.Decide(request)["answers"]!!["ranking"]!!
        Assert.Equal(3, result["rows"]!!.AsArray().Count)
        let other = VectorTag(profile.Id, profile.Revision, "features", 4, []string{"b", "a", "c", "d"})
        state["tag"] = other.ToJson()
        Assert.Equal("vector_tag_mismatch", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
        state.Remove("tag")
        Assert.Equal("vector_tag", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
    }

    @Fact
    public func InvalidStoredParametersAreQuarantinedButConstructorStillRejectsThem() {
        let home = Path.Combine(Environment.CurrentDirectory, "pointwise-corruption-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(home)
        try {
            let tag = VectorTag(Profile().Id, Profile().Revision, "features", 4, []string{"a", "b", "c", "d"})
            let family = PointwiseFamily("model", tag, [12]float64, 0.0, 1.0, false, JsonObject())
            for temperature in[]float64{0.0, -1.0, Double.NaN, Double.PositiveInfinity, Double.NegativeInfinity} {
                Assert.Throws[ArgumentException](
                    () -> PointwiseFamily("model", tag, [12]float64, 0.0, temperature, false, JsonObject())
                )
            }
            let badWeights = [12]float64
            badWeights[0] = Double.NaN
            Assert.Throws[ArgumentException](
                () -> PointwiseFamily("model", tag, badWeights, 0.0, 1.0, false, JsonObject())
            )
            Assert.Throws[ArgumentException](
                () -> PointwiseFamily("model", tag, [12]float64, Double.PositiveInfinity, 1.0, false, JsonObject())
            )
            for value in[]string{"0", "-1", "1e999", "-1e999", "weight-nan", "weight-inf", "intercept-nan"} {
                let directory = Path.Combine(home, value)
                let store = FamilyStore(directory)
                let manifest = store.Commit(family)
                let path = Path.Combine(directory, store.Key("model") + ".json")
                let basePath = Path.Combine(directory, Js.Str(manifest["generation"])!!)
                if value.StartsWith("weight") || value == "intercept-nan" {
                    let flat = [13]float64
                    if value == "weight-nan" {
                        flat[0] = Double.NaN
                    }
                    if value == "weight-inf" {
                        flat[1] = Double.PositiveInfinity
                    }
                    if value == "intercept-nan" {
                        flat[12] = Double.NaN
                    }
                    manifest["weights"]!!["sha256"] = FamilyArrays.WriteFloat64(basePath + ".pointwise.f64", flat)
                } else {
                    manifest["temperature"] = Js.Parse(value)
                }
                File.WriteAllText(path, manifest.ToJsonString())
                Assert.Throws[InvalidDataException](() -> PointwiseFamily.Load(manifest, basePath))
                let events = List[DecisionDiagnostic]()
                let loader = FamilyFormats.Loader(HeadBundle.Heuristic(4).Head)
                Assert.Empty(store.LoadAllWithStatus(loader, events))
                Assert.Equal("quarantined", Assert.Single(events).Status)
                Assert.False(File.Exists(path))
                Assert.Single(Directory.GetFiles(directory, "*.invalid"))
                events.Clear()
                Assert.Empty(store.LoadAllWithStatus(loader, events))
                Assert.Empty(events)
            }
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func FeatureIndexRankMatchesInlineForNonUnitAndZeroVectors() {
        let profile = Profile()
        let service = DecisionService(HeadBundle.Heuristic(4), nil, nil, profile)
        let tag = VectorTag(profile.Id, profile.Revision, "features", 4, []string{"a", "b", "c", "d"})
        let weights = [12]float64
        weights[4] = 2.0
        weights[5] = -3.0
        weights[8] = 1.5
        let family = PointwiseFamily("features", tag, weights, 0.2, 1.0, false, JsonObject())
        service.CommitFamily(family)
        let candidates = [][]float32{[]float32{2, 3, 4, 5}, []float32{0, 0, 0, 0}, []float32{-8, 2, 1, 3}}
        let context = []float32{3, 0, 4, 0}
        let ids = Js.FromStrings([]string{"first", "zero", "last"})
        let state = JsonObject()
        state["vectors"] = Js.FromMatrix(candidates)
        state["tag"] = tag.ToJson()
        let question = JsonObject()
        question["type"] = "Rank"
        question["family"] = "features"
        question["context"] = Js.FromVector(context)
        question["ids"] = Js.Clone(ids)
        let request = JsonObject()
        request["state"] = state
        let questions = JsonObject()
        questions["ranking"] = question
        request["questions"] = questions
        let inline = service.Decide(request)["answers"]!!["ranking"]!!["rows"]!!.AsArray()
        let handle = service.RegisterIndex(state, ids)
        let stored = service.Index(handle)
        for i in 0 ... candidates.Length {
            Assert.Equal(VectorMath.Normalize(candidates[i]), stored.Vectors[i])
            let row = inline.Single(item -> Js.Str(item!!["id"]) == Js.Str(ids[i]))!!
            Assert.Equal(family.Probability(context, candidates[i]), Js.Num(row["probability"])!!)
        }
        request["state"] = Js.Parse("{\"index_ref\":\"$handle\"}")
        question.Remove("ids")
        let indexed = service.Decide(request)["answers"]!!["ranking"]!!["rows"]!!.AsArray()
        Assert.Equal(Js.Write(inline), Js.Write(indexed))
    }

    @Fact
    public func ProbabilitiesMatchOutcomesOnUnseenContextsAndCandidates() {
        let rng = Random(341)
        let contexts = List[[]float32]()
        let candidates = List[[]float32]()
        let labels = List[int32]()
        let groups = List[string]()
        let heldContext = List[[]float32]()
        let heldCandidates = List[[]float32]()
        let heldLabels = List[int32]()
        for g in 0 ... 800 {
            let context = Context(g)
            for outcomeType in 0 ... 2 {
                let expected = if outcomeType == 1 {
                    0.8
                } else {
                    0.2
                }
                let label = if rng.NextDouble() < expected {
                    1
                } else {
                    0
                }
                let candidate = Candidate(g, outcomeType == 1)
                if g < 600 {
                    contexts.Add(context)
                    candidates.Add(candidate)
                    labels.Add(label)
                    groups.Add("g-$g")
                } else {
                    heldContext.Add(context)
                    heldCandidates.Add(candidate)
                    heldLabels.Add(label)
                }
            }
        }
        let service = DecisionService(HeadBundle.Heuristic(4), nil, nil, Profile())
        let family = PointwiseFamily.Fit(
            "quality",
            service.TextTag,
            contexts.ToArray(),
            candidates.ToArray(),
            labels.ToArray(),
            groups.ToArray(),
            minimumReportRows: 100,
            errorBar: 0.2
        )
        Assert.True(family.Calibrated, Js.Write(family.Report))
        var lowPrediction = 0.0
        var lowObserved = 0.0
        var highPrediction = 0.0
        var highObserved = 0.0
        for i in 0 ... heldLabels.Count {
            let p = family.Probability(heldContext[i], heldCandidates[i])
            Assert.InRange(p, 0.0, 1.0)
            if i % 2 == 0 {
                lowPrediction += p
                lowObserved += float64(heldLabels[i])
            } else {
                highPrediction += p
                highObserved += float64(heldLabels[i])
            }
        }
        Assert.True(Math.Abs(lowPrediction / 200.0 - lowObserved / 200.0) < 0.1)
        Assert.True(Math.Abs(highPrediction / 200.0 - highObserved / 200.0) < 0.1)
        Assert.True(highPrediction > lowPrediction)
    }

    @Fact
    public func FamilySnapshotPreservesRawPointwiseCalibrationAndCopiesTagWithoutRevalidation() {
        let home = Fixture.TempDir()
        try {
            let profile = Profile()
            let service = DecisionService(HeadBundle.Heuristic(4), nil, home, profile)
            let weights = [12]float64
            weights[0] = 1.0
            let unverified = PointwiseFamily("unverified", service.TextTag, weights, 0.0, 1.0, true, JsonObject())
            Assert.False(unverified.Calibrated)
            Assert.True(unverified.RawCalibrated)
            // CommitFamily snapshots via FamilySnapshot.CopyFamily and persists under home; must not bypass Save's guard.
            Assert.Throws[InvalidOperationException](() -> service.CommitFamily(unverified))
            Assert.Null(service.Family("unverified"))

            // Legacy pointwise snapshot with raw calibrated=true must keep identity and legacy provenance across CopyFamily.
            let legacy = PointwiseFamily("legacy", service.TextTag, weights, 0.0, 1.0, true, JsonObject())
            legacy.MarkLoaded()
            Assert.Equal("legacy", legacy.Provenance)
            let copied = (FamilySnapshot.CopyFamily(legacy) as PointwiseFamily)!!
            Assert.Equal(legacy.Identity, copied.Identity)
            Assert.Equal("legacy", copied.Provenance)
            Assert.True(copied.RawCalibrated)
            Assert.False(copied.Calibrated)

            // CopyFamily detaches VectorTag.Fields via tag.Copy() without re-validating against mutable Profiles registry.
            let profileId = "snapshot-copy-" + Guid.NewGuid().ToString("N")
            Profiles.Register(EmbedderProfile(profileId, "test/reader", "rev-1", 4, "p"))
            let featureTag = VectorTag(profileId, "rev-1", "features", 4, []string{"f0", "f1", "f2", "f3"})
            let featuresFamily = PointwiseFamily("feat", featureTag, weights, 0.0, 1.0, false, JsonObject())
            Profiles.Register(EmbedderProfile(profileId, "test/reader", "rev-2", 4, "p"))
            let copiedFeatures = (FamilySnapshot.CopyFamily(featuresFamily) as PointwiseFamily)!!
            Assert.Equal("rev-1", copiedFeatures.Tag.Revision)
            featuresFamily.Tag.Fields[0] = "mutated"
            Assert.Equal("f0", copiedFeatures.Tag.Fields[0])
        } finally {
            Directory.Delete(home, true)
        }
    }
}
