package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.IO
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks
import Xunit

// Embeds texts from a fixed table (the fixture's), so decisions over text match the reference exactly.
public class TableEmbedder : IEmbedder {
    private let table JsonObject
    private let profile EmbedderProfile

    public init(table JsonObject, dimensions int32) {
        this.table = table
        profile = EmbedderProfile(Venn1.ProfileId, Venn1.ReaderId, Venn1.ReaderRevision, dimensions, Venn1.Prompt)
    }

    public prop Profile EmbedderProfile -> profile

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        let rows = [texts.Length][]float32
        for i in 0 ... texts.Length {
            guard let v = Js.Vector(Js.Get(table, texts[i])) else {
                throw InvalidOperationException("No table vector for '${texts[i]}'")
            }
            rows[i] = v
        }
        return rows
    }
}

public class DecisionTests {
    @Fact
    public func NonStringReferencesDoNotCacheReaderDependentPlans() {
        for value in[]string{"null", "0", "false", "{}", "[]"} {
            for key in[]string{"question_ref", "QUESTION_REF"} {
                for tail in[]string{
                    "\"instructions\":\"prompt\",\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]",
                    "\"instructions_vec\":[1,1],\"options\":[\"a\",\"b\"]"
                } {
                    let reader = CountingReader()
                    let service = DecisionService(HeadBundle.Heuristic(2), reader)
                    let body = "{\"state\":[1,0],\"questions\":{\"q\":{\"$key\":$value,$tail}}}"
                    let request = JsonNode.Parse(body, JsonNodeOptions{PropertyNameCaseInsensitive: true})
                    reader.Row = []float32{1, 0}
                    service.Decide(request)
                    let calls = reader.SyncCalls
                    Assert.True(calls > 0)
                    reader.Row = []float32{0, 1}
                    let actual = Js.Write(service.Decide(request))
                    Assert.Equal(calls * 2, reader.SyncCalls)
                    let coldReader = CountingReader()
                    coldReader.Row = []float32{0, 1}
                    let cold = DecisionService(HeadBundle.Heuristic(2), coldReader)
                    Assert.Equal(Js.Write(cold.Decide(request)), actual)
                    Assert.Equal(calls, coldReader.SyncCalls)
                }
            }
        }
    }

    @Fact
    public func ReferenceOverrideCaseIsValidatedOnColdAndWarmRequests() {
        let warm = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let cold = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let definition = Js.Parse(
            "{\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}"
        )!!.AsObject()
        let reference = warm.RegisterQuestion(definition)
        Assert.Equal(reference, cold.RegisterQuestion(definition))
        let valid = "{\"state\":[1,0],\"questions\":{\"q\":{\"question_ref\":\"$reference\",\"threshold\":0.5,\"row_cap\":1,\"batch_size\":1,\"require_family_scorer\":false}}}"
        let normal = JsonNode.Parse(valid, JsonNodeOptions{PropertyNameCaseInsensitive: true})
        warm.Decide(normal)
        for key in[]string{"question_ref", "threshold", "row_cap", "batch_size", "require_family_scorer"} {
            let modified = valid.Replace("\"$key\"", "\"${key.ToUpperInvariant()}\"")
            let invalid = JsonNode.Parse(modified, JsonNodeOptions{PropertyNameCaseInsensitive: true})
            Assert.Equal("prewarm_override", Assert.Throws[ContractError](() -> cold.Decide(invalid)).Code)
            Assert.Equal("prewarm_override", Assert.Throws[ContractError](() -> warm.Decide(invalid)).Code)
        }
        Assert.Equal(Js.Write(cold.Decide(normal)), Js.Write(warm.Decide(normal)))
        using let cancel = CancellationTokenSource()
        cancel.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> warm.Decide(normal, cancel.Token))
    }

    @Fact
    public func SignedZeroChangesAreNotReusedAsIdenticalBindings() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let request = Js.Parse(
            "{\"state\":[1,0],\"questions\":{\"q\":{\"instructions_vec\":[-0.0,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        )!!
        service.Decide(request)
        let previous = service.PrewarmCount
        request["questions"]!!["q"]!!["instructions_vec"]!![0] = Js.Parse("0.0")
        service.Decide(request)
        Assert.True(service.PrewarmCount > previous)

        // Typed float32/float64 signed zeros and 64-bit integer precision boundaries must remain distinct.
        let typedService = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let typed = JsonObject()
        typed["state"] = Js.FromVector([]float32{1, 0})
        let q = JsonObject()
        q["instructions_vec"] = Js.FromVector([]float32{-0.0f, 1.0f})
        let optA = JsonObject()
        optA["label"] = "a"
        optA["vector"] = Js.FromVector([]float32{1, 0})
        let optB = JsonObject()
        optB["label"] = "b"
        optB["vector"] = Js.FromVector([]float32{0, 1})
        let opts = JsonArray()
        Js.Add(opts, optA)
        Js.Add(opts, optB)
        q["options"] = opts
        let qs = JsonObject()
        qs["q"] = q
        typed["questions"] = qs
        typedService.Decide(typed)
        let afterNegZeroF = typedService.PrewarmCount
        typedService.Decide(typed)
        Assert.Equal(afterNegZeroF, typedService.PrewarmCount)
        q["instructions_vec"]!![0] = JsonValue.Create(0.0f)
        typedService.Decide(typed)
        Assert.True(typedService.PrewarmCount > afterNegZeroF)

        let doubleService = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        q["instructions_vec"]!![0] = JsonValue.Create(-0.0)
        doubleService.Decide(typed)
        let afterNegZeroD = doubleService.PrewarmCount
        q["instructions_vec"]!![0] = JsonValue.Create(0.0)
        doubleService.Decide(typed)
        Assert.True(doubleService.PrewarmCount > afterNegZeroD)

        optA["label"] = JsonValue.Create(9007199254740992L)
        let r1 = doubleService.Decide(typed)
        Assert.NotNull(r1["answers"]!!["q"]!!["probabilities"]!!["9007199254740992"])
        optA["label"] = JsonValue.Create(9007199254740993L)
        let r2 = doubleService.Decide(typed)
        Assert.NotNull(r2["answers"]!!["q"]!!["probabilities"]!!["9007199254740993"])
        Assert.Null(r2["answers"]!!["q"]!!["probabilities"]!!["9007199254740992"])

        // Parsed JsonElement numbers must not round to float32 during inline-plan cache comparisons.
        let parsedService = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let validThreshold = Js.Parse(
            "{\"state\":[1,0],\"questions\":{\"q\":{\"threshold\":1.0,\"instructions_vec\":[1.0000000596046448,0.0],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        )!!
        parsedService.Decide(validThreshold)
        let beforeVectorChange = parsedService.PrewarmCount
        let invalidThreshold = Js.Parse(
            "{\"state\":[1,0],\"questions\":{\"q\":{\"threshold\":1.000000001,\"instructions_vec\":[1.0000000596046448,0.0],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        )!!
        Assert.Equal("threshold", Assert.Throws[ContractError](() -> parsedService.Decide(invalidThreshold)).Code)
        let subtleVector = Js.Parse(
            "{\"state\":[1,0],\"questions\":{\"q\":{\"threshold\":1.0,\"instructions_vec\":[1.0000000596046449,0.0],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        )!!
        parsedService.Decide(subtleVector)
        Assert.True(parsedService.PrewarmCount > beforeVectorChange)

        // Subnormal positive head temperature must not turn orthogonal zero option dots into NaN via reciprocal overflow.
        let tinyTempHead = CosineAbstentionHead(1e-309, 0.0, 2, 1)
        let tinyPrepared = tinyTempHead.Prepare([]float32{1, 0}, []([]float32){[]float32{1, 0}, []float32{0, 1}})
        let tinyLogits = tinyPrepared.Logits([]float32{1, 1})
        Assert.Equal(0.0, tinyLogits[0])
        Assert.Equal(0.0, tinyLogits[1])
    }

    @Fact
    public func CachedJsonOptionsDoNotChangePropertyLookup() {
        let body = "{\"state\":[1,0],\"questions\":{\"q\":{\"FAMILY\":\"cache\",\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), allowUnboundCalibration: true)
        let fresh = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), allowUnboundCalibration: true)
        service.SetCalibration("cache", "Choice", 2.0)
        fresh.SetCalibration("cache", "Choice", 2.0)
        let insensitive = JsonNode.Parse(body, JsonNodeOptions{PropertyNameCaseInsensitive: true})
        let sensitive = JsonNode.Parse(body)
        let insensitiveResult = Js.Write(service.Decide(insensitive))
        let expected = Js.Write(fresh.Decide(sensitive))
        Assert.NotEqual(expected, insensitiveResult)
        Assert.Equal(expected, Js.Write(service.Decide(sensitive)))
    }

    @Fact
    public func TextQuestionsRemainReaderDependentAndNumericLabelsRemainDistinct() {
        let reader = CountingReader()
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        let text = Js.Parse(
            "{\"state\":[1,0],\"questions\":{\"q\":{\"instructions\":\"prompt\",\"options\":[\"a\",\"b\"]}}}"
        )
        service.Decide(text)
        let calls = reader.SyncCalls
        service.Decide(text)
        Assert.True(reader.SyncCalls > calls)
        let numeric = Js.Parse(
            "{\"state\":[1,0],\"questions\":{\"q\":{\"instructions_vec\":[1,1],\"options\":[{\"label\":1,\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        )!!
        Assert.NotNull(service.Decide(numeric)["answers"]!!["q"]!!["probabilities"]!!["1"])
        numeric["questions"]!!["q"]!!["options"]!![0]!!["label"] = Js.Parse("1.0")
        Assert.NotNull(service.Decide(numeric)["answers"]!!["q"]!!["probabilities"]!!["1.0"])
    }

    @Fact
    public func TextQuestionsAndTrainingExamplesBatchEmbeddingCalls() {
        // ReadQuestion batches instructions + all option texts into a single Embed call.
        let reader = CountingReader()
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        let textQuestion = Js.Parse(
            "{\"state\":[1,0],\"questions\":{\"q\":{\"instructions\":\"pick one\",\"options\":[\"alpha\",\"beta\",\"gamma\",\"delta\"]}}}"
        )
        service.Decide(textQuestion)
        Assert.Equal(1, reader.SyncCalls)

        // Descriptive option text must not allow a non-array vector field to be interpreted as text.
        let badVectorOpt = Js.Parse(
            "{\"state\":[1,0],\"questions\":{\"q\":{\"instructions_vec\":[1,0],\"options\":[{\"label\":\"a\",\"vector\":\"alpha\",\"text\":\"desc\"},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        )
        Assert.Equal("invalid_vector", Assert.Throws[ContractError](() -> service.Decide(badVectorOpt)).Code)

        // DecisionsApi.Decide batches all option texts across questions into one Embed call
        // instead of one Embed call per option.
        let apiReader = CountingReader()
        let apiService = DecisionService(HeadBundle.Heuristic(2), apiReader)
        let apiReq = Js.Parse(
            "{\"model\":\"${apiService.Profile.Id}\",\"state\":\"hello\",\"questions\":{\"q1\":{\"type\":\"choice\",\"instructions\":\"i1\",\"criteria\":{\"a\":\"opt a\",\"b\":\"opt b\",\"c\":\"opt c\"}},\"q2\":{\"type\":\"choice\",\"instructions\":\"i2\",\"criteria\":{\"x\":\"opt x\",\"y\":\"opt y\"}}}}"
        )
        DecisionsApi.Decide(apiService, apiReq)
        // 1 call for all 5 option texts + 1 for state + 1 per question instruction = 4 calls (previously 8).
        Assert.Equal(4, apiReader.SyncCalls)

        // RegisterFamily batches all text training examples into one Embed call.
        let famReader = CountingReader()
        let famService = DecisionService(HeadBundle.Heuristic(2), famReader)
        let famExamples = JsonArray()
        for i in 0 ... 16 {
            let ex = JsonObject()
            ex["state"] = "example $i"
            ex["label"] = if i % 2 == 0 {
                "a"
            } else {
                "b"
            }
            Js.Add(famExamples, ex)
        }
        let famBody = JsonObject()
        famBody["instructions_vec"] = Js.FromVector([]float32{1, 0})
        let optA = JsonObject()
        optA["label"] = "a"
        optA["vector"] = Js.FromVector([]float32{1, 0})
        let optB = JsonObject()
        optB["label"] = "b"
        optB["vector"] = Js.FromVector([]float32{0, 1})
        let famOpts = JsonArray()
        Js.Add(famOpts, optA)
        Js.Add(famOpts, optB)
        famBody["options"] = famOpts
        famBody["examples"] = famExamples
        famService.RegisterFamily("batched_fam", famBody)
        Assert.Equal(1, famReader.SyncCalls)

        // RegisterRegression (non-textOnly) batches all text training examples into one Embed call.
        let regReader = CountingReader()
        let regService = DecisionService(HeadBundle.Heuristic(2), regReader)
        let regExamples = JsonArray()
        for i in 0 ... 16 {
            let ex = JsonObject()
            ex["state"] = "reg $i"
            ex["y"] = float64(i)
            Js.Add(regExamples, ex)
        }
        let regBody = JsonObject()
        regBody["objective"] = "regress"
        regBody["target"] = "y"
        regBody["examples"] = regExamples
        regService.RegisterFamily("batched_reg", regBody)
        Assert.Equal(1, regReader.SyncCalls)
    }

    @Fact
    public func CachedPlansFollowFamilyReplacementAndReferenceOverrides() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let vectors = [][]float32{[]float32{1, 0}, []float32{0, 1}}
        let labels = []string{"a", "b"}
        let first = LinearChoiceFamily(
            "cached",
            service.TextTag,
            labels,
            vectors,
            [][]float64{[]float64{3, 0}, []float64{0, 1}},
            []float64{0, 0},
            1,
            false,
            JsonObject()
        )
        let second = LinearChoiceFamily(
            "cached",
            service.TextTag,
            labels,
            vectors,
            [][]float64{[]float64{0, 1}, []float64{3, 0}},
            []float64{0, 0},
            1,
            false,
            JsonObject()
        )
        service.CommitFamily(first)
        let question = Js.Parse(
            "{\"family\":\"cached\",\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}"
        )!!.AsObject()
        let reference = service.RegisterQuestion(question)
        let request = JsonObject()
        request["state"] = Js.Parse("[1,0]")
        let named = JsonObject()
        named["q"] = question
        request["questions"] = named
        let before = Js.Write(service.Decide(request)["answers"]!!["q"]!!)
        let typedBefore = Js.Write(service.Decide([]float32{1, 0}, reference)["answers"]!!["q"]!!)
        service.CommitFamily(second)
        let after = Js.Write(service.Decide(request)["answers"]!!["q"]!!)
        let typedAfter = Js.Write(service.Decide([]float32{1, 0}, reference)["answers"]!!["q"]!!)
        Assert.NotEqual(before, after)
        Assert.NotEqual(typedBefore, typedAfter)
        Assert.Equal(after, typedAfter)
        named["q"] = Js.Parse("{\"question_ref\":\"$reference\",\"options\":[]}")
        Assert.Equal("prewarm_override", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
    }

    @Fact
    public func ConcurrentEquivalentInlineRequestsRemainIndependent() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let body = "{\"state\":[1,0],\"questions\":{\"q\":{\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        let expected = Js.Write(service.Decide(Js.Parse(body)))
        let workers = [16]Task
        for i in 0 ... workers.Length {
            workers[i] = Task.Run(
                () -> {
                    for _ in 0 ... 20 {
                        Assert.Equal(expected, Js.Write(service.Decide(Js.Parse(body))))
                    }
                }
            )
        }
        Task.WaitAll(workers)
    }

    @Fact
    public func CachedInlineContentTracksMutationAndCalibration() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), allowUnboundCalibration: true)
        let request = Js.Parse(
            "{\"state\":[1,0],\"questions\":{\"q\":{\"family\":\"cache\",\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        )!!
        let original = Js.Write(service.Decide(request))
        Assert.Equal(original, Js.Write(service.Decide(Js.Clone(request))))
        request["questions"]!!["q"]!!["options"]!![0]!!["label"] = "changed"
        let changed = service.Decide(request)
        Assert.NotNull(changed["answers"]!!["q"]!!["probabilities"]!!["changed"])
        request["questions"]!!["q"]!!["options"]!![0]!!["vector"] = Js.Parse("[0,1]")
        let changedVector = Js.Write(service.Decide(request))
        Assert.NotEqual(Js.Write(changed), changedVector)
        service.SetCalibration("cache", "Choice", 2.0)
        Assert.NotEqual(changedVector, Js.Write(service.Decide(request)))
    }

    @Fact
    public func TypedDecideMatchesJsonAndValidatesStateAndCancellation() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let question = Js.Parse(
            "{\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}"
        )!!.AsObject()
        let reference = service.RegisterQuestion(question)
        let json = JsonObject()
        json["state"] = Js.Parse("[1,0]")
        json["questions"] = JsonObject()
        json["questions"]!!["q"] = JsonObject()
        json["questions"]!!["q"]!!["question_ref"] = reference
        let expected = Js.Write(service.Decide(json))
        Assert.Equal(expected, Js.Write(service.Decide([]float32{1, 0}, reference)))
        Assert.Equal("invalid_vector", Assert.Throws[ContractError](() -> service.Decide([]float32{1}, reference)).Code)
        Assert.Equal(
            "invalid_vector",
            Assert.Throws[ContractError](() -> service.Decide([]float32{Single.NaN, 0}, reference)).Code
        )
        Assert.Equal("zero_vector", Assert.Throws[ContractError](() -> service.Decide([]float32{0, 0}, reference)).Code)
        Assert.Equal(
            "question_handle",
            Assert.Throws[ContractError](() -> service.Decide([]float32{1, 0}, "missing")).Code
        )
        using let cancel = CancellationTokenSource()
        cancel.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> service.Decide([]float32{1, 0}, reference, cancel.Token))
    }

    @Fact
    public func DecisionAllocationBudgetAt768Dimensions() {
        let service = DecisionService(HeadBundle.Heuristic(768), DeterministicEmbedder(768))
        let vector = [768]float32
        vector[0] = 1
        let question = JsonObject()
        question["instructions_vec"] = Js.FromVector(vector)
        let options = JsonArray()
        for i in 0 ... 4 {
            let option = JsonObject()
            option["label"] = "c$i"
            option["vector"] = Js.FromVector(vector)
            Js.Add(options, option)
        }
        question["options"] = options
        let reference = service.RegisterQuestion(question)
        let request = JsonObject()
        request["state"] = Js.FromVector(vector)
        let named = JsonObject()
        named["q"] = question
        request["questions"] = named
        for _ in 0 ... 5 {
            service.Decide(request)
            service.Decide(vector, reference)
        }
        let inlineStart = GC.GetAllocatedBytesForCurrentThread()
        for _ in 0 ... 10 {
            service.Decide(request)
        }
        let inlineBytes = (GC.GetAllocatedBytesForCurrentThread() - inlineStart) / 10
        let typedStart = GC.GetAllocatedBytesForCurrentThread()
        for _ in 0 ... 10 {
            service.Decide(vector, reference)
        }
        let typedBytes = (GC.GetAllocatedBytesForCurrentThread() - typedStart) / 10
        Assert.True(inlineBytes < 100000, "inline allocated $inlineBytes bytes")
        Assert.True(typedBytes < 30000, "typed allocated $typedBytes bytes")
    }

    @Fact
    public func QuestionEmbeddingDoesNotHoldTheRegistryGate() {
        let embedder = BlockingEmbedder()
        let service = DecisionService(HeadBundle.Heuristic(2), embedder)
        let request = Js.Parse(
            "{\"state\":[1,0],\"questions\":{\"q\":{\"instructions\":\"block\",\"options\":[[1,0],[0,1]]}}}"
        )
        let deciding = TestWorker.Run(() -> service.Decide(request))
        try {
            Assert.True(embedder.Started.Wait(TimeSpan.FromSeconds(5)))
            let calibration = TestWorker.Run(() -> service.SetCalibration("parallel", "Choice", 2.0))
            Assert.True(calibration.Wait(TimeSpan.FromSeconds(2)), "Embedding held the registry gate")
        } finally {
            embedder.Resume.Set()
            deciding.GetAwaiter().GetResult()
        }
        Assert.Equal(2.0, service.Calibration("parallel")!!)
    }

    @Fact
    public func InFlightScoringUsesItsFamilySnapshotWithoutHoldingTheGate() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let family = ProbeRegressionFamily(service.TextTag)
        family.Resume.Reset()
        service.CommitFamily(family)
        let request = Js.Parse("{\"state\":[1,0],\"questions\":{\"q\":{\"type\":\"Score\",\"family\":\"probe\"}}}")
        let deciding = TestWorker.Run(() -> service.Decide(request))
        try {
            Assert.True(family.Started.Wait(TimeSpan.FromSeconds(5)))
            let deleting = TestWorker.Run(() -> service.DeleteFamily("probe"))
            Assert.True(deleting.Wait(TimeSpan.FromSeconds(2)), "Scoring held the registry gate")
        } finally {
            family.Resume.Set()
            deciding.GetAwaiter().GetResult()
        }
        Assert.Null(service.Family("probe"))
        Assert.Equal(1.0, Js.Num(deciding.Result["answers"]!!["q"]!!["score"])!!)
    }

    @Fact
    public func ExpensiveOperationsRejectLargeIndexStatesBeforeScoring() {
        let service = Service(Fixture.Load("decisions.json"))
        let rows = [513][]float32
        let ids = JsonArray()
        for i in 0 ... rows.Length {
            rows[i] = []float32{1, 0, 0, 0, 0, 0, 0, 0}
            Js.Add(ids, "$i")
        }
        let handle = service.RegisterIndex(Js.FromMatrix(rows), ids)
        let state = JsonObject()
        state["index_ref"] = handle
        let request = JsonObject()
        request["state"] = state
        let named = JsonObject()
        request["questions"] = named
        for kind in[]string{"PopulationShift", "SetMembership"} {
            let q = JsonObject()
            q["type"] = kind
            q["batch_b"] = Js.FromMatrix(rows[.. 2])
            named["q"] = q
            let error = Assert.Throws[ContractError](() -> service.Decide(request))
            Assert.Equal(413, error.Status)
            Assert.Equal("space_rows", error.Code)
        }
        let family = ProbeRegressionFamily(service.TextTag)
        service.CommitFamily(family)
        named["q"] = Js.Parse("{\"type\":\"Score\",\"family\":\"probe\"}")
        let error = Assert.Throws[ContractError](() -> service.Decide(request))
        Assert.Equal(413, error.Status)
        Assert.Equal("stream_required", error.Code)
        Assert.Equal(0, family.Calls)
    }

    @Fact
    public func PopulationShiftRejectsOversizeKernelAndNonfiniteBandwidth() {
        let huge = [50000][]float32
        let small = [][]float32{[]float32{1, 0}, []float32{0, 1}}
        let error = Assert.Throws[ContractError](() -> SpaceOps.PopulationShift(huge, small))
        Assert.Equal("space_rows", error.Code)
        Assert.Equal(413, error.Status)
        Assert.Throws[ArgumentException](() -> SpaceOps.PopulationShift(small, small, Double.PositiveInfinity))
        Assert.Throws[ArgumentException](() -> SpaceOps.PopulationShift(small, small, 1.0, 19, 42, Double.NaN))
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let request = Js.Parse(
            "{\"state\":[[1,0],[0,1]],\"questions\":{\"q\":{\"type\":\"PopulationShift\",\"batch_b\":[[1,0],[0,1]],\"bandwidth\":1e400}}}"
        )
        Assert.Equal("population_input", Assert.Throws[ContractError](() -> service.Decide(request)).Code)

        // PopulationShift rejects NaN/Inf/mismatched/empty vectors instead of falsely reporting Shifted = true.
        let badNan = [][]float32{[]float32{Single.NaN, 0}, []float32{0, 1}}
        let badWidth = [][]float32{[]float32{1, 0, 0}, []float32{0, 1, 0}}
        Assert.Throws[ArgumentException](() -> SpaceOps.PopulationShift(badNan, small))
        Assert.Throws[ArgumentException](() -> SpaceOps.PopulationShift(small, badWidth))
        Assert.Throws[ArgumentException](() -> SpaceOps.PopulationShift([][]float32{[0]float32, [0]float32}, small))

        // Membership clamps float32 rounding so Distance >= 0, accepts finite zero feature vectors, and rejects NaN/mismatched vectors.
        let ones = []float32{1, 1, 1, 1, 1, 1}
        let unitOnes = VectorMath.Normalize(ones)
        Assert.True(VectorMath.Dot(unitOnes, unitOnes) > 1.0)
        let membership = SpaceOps.Membership(ones, [][]float32{ones, ones, ones})
        Assert.True(membership.Distance >= 0.0)
        Assert.True(membership.IsMember)
        let zeroCandidate = SpaceOps.Membership([]float32{0, 0, 0, 0, 0, 0}, [][]float32{ones, ones})
        Assert.Equal(1.0, zeroCandidate.Distance, 12)
        Assert.Throws[ContractError](
            () -> SpaceOps.Membership([]float32{Single.NaN, 1, 1, 1, 1, 1}, [][]float32{ones, ones})
        )
        Assert.Throws[ContractError](() -> SpaceOps.Membership([]float32{1, 1}, [][]float32{ones, ones}))

        // LeaveOneOutDistances and KnnOutlierScores reject degenerate, nonfinite, and mismatched inputs.
        Assert.Throws[ContractError](() -> SpaceOps.LeaveOneOutDistances([0][]float32))
        Assert.Throws[ContractError](() -> SpaceOps.LeaveOneOutDistances([][]float32{[]float32{1, 0}}))
        Assert.Throws[ContractError](
            () -> SpaceOps.LeaveOneOutDistances([][]float32{[]float32{1, Single.NaN}, []float32{0, 1}})
        )
        Assert.Throws[ContractError](
            () -> SpaceOps.LeaveOneOutDistances([][]float32{[]float32{1, 0}, []float32{0, 1, 0}})
        )
        Assert.Throws[ContractError](
            () -> SpaceOps.KnnOutlierScores([][]float32{[]float32{1, 0}, []float32{0, 1, 0}}, 1)
        )

        // Nearest rejects empty scores, single-scored labels, NaN scores, length mismatch, and out-of-range indices.
        Assert.Throws[ContractError](() -> SpaceOps.Nearest([0]float64, [0]int32, []string{"a", "b"}))
        Assert.Throws[ContractError](() -> SpaceOps.Nearest([]float64{0.5}, []int32{0}, []string{"a", "b"}))
        Assert.Throws[ContractError](
            () -> SpaceOps.Nearest([]float64{Double.NaN, 0.5}, []int32{0, 1}, []string{"a", "b"})
        )
        Assert.Throws[ContractError](() -> SpaceOps.Nearest([]float64{0.5, 0.4}, []int32{0}, []string{"a", "b"}))
        Assert.Throws[ContractError](() -> SpaceOps.Nearest([]float64{0.5, 0.4}, []int32{0, 2}, []string{"a", "b"}))
    }

    @Fact
    public func InlinePreparationIsBoundedWithoutEvictingRegisteredQuestions() {
        let service = Service(Fixture.Load("decisions.json"))
        let q = Js.Parse(
            "{\"instructions_vec\":[1,0,0,0,0,0,0,0],\"options\":[{\"label\":\"a\",\"vector\":[1,0,0,0,0,0,0,0]},{\"label\":\"b\",\"vector\":[0,1,0,0,0,0,0,0]}]}"
        )!!.AsObject()
        let handle = service.RegisterQuestion(q)
        let request = JsonObject()
        request["state"] = Js.Parse("[1,0,0,0,0,0,0,0]")
        let named = JsonObject()
        named["q"] = q
        request["questions"] = named
        for i in 0 ... 1030 {
            q["options"]!![0]!!["label"] = "label-$i"
            service.Decide(request)
        }
        Assert.True(service.PreparedCount <= 1024)
        Assert.True(service.PrewarmCount > 1024)
        let count = service.PrewarmCount
        let reference = JsonObject()
        reference["question_ref"] = handle
        named["q"] = reference
        let answer = service.Decide(request)["answers"]!!["q"]!!
        Assert.NotNull(answer["probabilities"]!!["a"])
        Assert.Equal(count, service.PrewarmCount)
        Assert.NotNull(service.Question(handle))
    }

    @Fact
    public func NonfiniteStoredCalibrationsArePreservedAndIgnored() {
        let home = Fixture.TempDir()
        let registry = Path.Combine(home, "registry")
        Directory.CreateDirectory(registry)
        let bad = "{\"valid/Choice\":2,\"invalid/Choice\":1e400}"
        File.WriteAllText(Path.Combine(registry, "calibrations.json"), bad)
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), home)
        Assert.Null(service.Calibration("valid"))
        Assert.Null(service.Calibration("invalid"))
        let preserved = Directory.GetFiles(registry, "*.invalid")
        Assert.Single(preserved)
        Assert.Equal(bad, File.ReadAllText(preserved[0]))
    }

    @Fact
    public func CalibrationsRecoverCorruptStartupAndReplaceAtomically() {
        let home = Fixture.TempDir()
        let registry = Path.Combine(home, "registry")
        Directory.CreateDirectory(registry)
        let path = Path.Combine(registry, "calibrations.json")
        File.WriteAllText(path, "{\"broken\":")
        let service = Service(Fixture.Load("decisions.json"), home)
        Assert.Null(service.Calibration("broken"))
        let invalid = Directory.GetFiles(registry, "*.invalid")
        Assert.Single(invalid)
        Assert.Equal("{\"broken\":", File.ReadAllText(invalid[0]))
        service.SetCalibration("replacement", "Choice", 2.5)
        let reopened = Service(Fixture.Load("decisions.json"), home)
        Assert.Equal(2.5, reopened.Calibration("replacement")!!)
        Assert.Empty(Directory.GetFiles(registry, "*.pending"))
        // A failed replacement leaves the previous generation untouched.
        File.Move(path, path + ".saved")
        Directory.CreateDirectory(path)
        Assert.ThrowsAny[IOException](() -> service.SetCalibration("replacement", "Choice", 3.5))
        Assert.Equal(2.5, service.Calibration("replacement")!!)
        Assert.Equal(
            2.5,
            Js.Num(Js.Parse(File.ReadAllText(path + ".saved"))!!["records"]!!["replacement/Choice"]!!["temperature"])!!
        )
        Assert.Empty(Directory.GetFiles(registry, "*.pending"))
    }

    @Fact
    public func CalibrationVersionMigrationAndUnknownVersion() {
        let home = Fixture.TempDir()
        try {
            let registry = Path.Combine(home, "registry")
            Directory.CreateDirectory(registry)
            let path = Path.Combine(registry, "calibrations.json")
            File.WriteAllText(path, "{\"old/Choice\":2.0}")
            let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), home)
            Assert.Equal(2.0, service.Calibration("old")!!)
            service.SetCalibration("new", "Choice", 3.0)
            let saved = Js.Parse(File.ReadAllText(path))!!
            Assert.Equal(2, Js.Int(saved["version"])!!)
            Assert.Equal(2.0, Js.Num(saved["records"]!!["old/Choice"])!!)
            Assert.Equal(
                3.0,
                DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), home).Calibration("new")!!
            )
            let future = "{\"version\":3,\"records\":{}}"
            File.WriteAllText(path, future)
            Assert.Null(DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), home).Calibration("new"))
            let invalid = Directory.GetFiles(registry, "*.invalid")
            Assert.Single(invalid)
            Assert.Equal(future, File.ReadAllText(invalid[0]))
        } finally {
            Directory.Delete(home, true)
        }
    }

    private func Service(f JsonObject, home string? = nil) DecisionService {
        let head = CosineAbstentionHead.FromTensors(SafeTensors.Read(Fixture.Path("tiny_head.safetensors")))
        let bundle = HeadBundle(
            nil,
            head,
            Js.Num(f["generic_temperature"])!!,
            head.Temperature,
            head.NoneIntercept,
            false
        )
        let service = DecisionService(
            bundle,
            TableEmbedder(f["table"]!!.AsObject(), Js.Int(f["dimensions"])!!),
            home,
            allowUnboundCalibration: true
        )
        for kv in f["calibrations"]!!.AsObject() {
            let parts = kv.Key.Split('/')
            SetCalibration(service, parts[0], parts[1], Js.Num(kv.Value)!!)
        }
        return service
    }

    // Calibrations are normally fitted; the fixture pins them, so store them through a fitted-equivalent route.
    private func SetCalibration(service DecisionService, family string, kind string, temperature float64) {
        service.SetCalibration(family, kind, temperature)
    }

    private func Index(service DecisionService, f JsonObject) string {
        let index = f["index"]!!.AsObject()
        return service.RegisterIndex(Js.Clone(index["vectors"]), Js.Clone(index["ids"]), Js.Clone(index["outcomes"]))
    }

    private func Substitute(node JsonNode?, handle string) JsonNode? -> Js.Parse(
        Js.Write(node).Replace(char(36).ToString() + "INDEX", handle)
    )

    @Fact
    public func DecideMatchesReference() {
        let f = Fixture.Load("decisions.json")
        let service = Service(f)
        let handle = Index(service, f)
        for item in Js.Arr(f["cases"])!! {
            let request = Substitute(item["request"], handle)
            let response = service.Decide(request)
            let expected = Substitute(item["response"], handle)
            // The reference permutes with numpy, so permutation p-values differ; its text tag pins 768 dimensions.
            Fixture.JsonClose(
                expected,
                Js.Parse(Js.Write(response)),
                []string{
                    "p_value",
                    "vector_tag",
                    "family_identity",
                    "family_provenance",
                    "scorer_type",
                    "scorer_identity",
                    "calibration_warning"
                }
            )
        }
    }

    @Fact
    public func DecisionsApiMatchesReference() {
        let f = Fixture.Load("decisions.json")
        let service = Service(f)
        for item in Js.Arr(f["api_cases"])!! {
            let response = DecisionsApi.Decide(service, Js.Clone(item["request"]))
            Assert.StartsWith("hyperplane-", Js.Str(response["id"])!!)
            Assert.Equal("Hyperplane", Js.Str(response["provider"]))
            let expected = Js.Clone(item["response"])!!.AsObject()
            expected.Remove("provider")
            response.Remove("id")
            response.Remove("provider")
            Fixture.JsonClose(
                expected,
                Js.Parse(Js.Write(response)),
                []string{
                    "vector_tag",
                    "hyperplane",
                    "family_identity",
                    "family_provenance",
                    "scorer_type",
                    "scorer_identity",
                    "calibration_warning"
                }
            )
            Fixture.JsonClose(response["hyperplane"], response["venn"], [0]string)
        }
    }

    @Fact
    public func RegisteredQuestionsAndStreamingMatchInline() {
        let f = Fixture.Load("decisions.json")
        let service = Service(f)
        let handle = Index(service, f)
        let inline = Substitute(Js.Arr(f["cases"])!![2]!!["request"], handle)!!.AsObject()
        let question = inline["questions"]!!["apply"]!!.AsObject()
        let reference = service.RegisterQuestion(Js.Clone(question)!!.AsObject())
        Assert.Equal(reference, service.RegisterQuestion(Js.Clone(question)!!.AsObject()))
        let byRef = JsonObject()
        byRef["question_ref"] = reference
        byRef["threshold"] = 0.6
        let request = JsonObject()
        request["state"] = Js.Clone(inline["state"])
        let named = JsonObject()
        named["apply"] = byRef
        request["questions"] = named
        let expected = service.Decide(inline)
        Fixture.JsonClose(Js.Parse(Js.Write(expected)), Js.Parse(Js.Write(service.Decide(request))), [0]string)
        let streamQuestion = JsonObject()
        streamQuestion["question_ref"] = reference
        streamQuestion["threshold"] = 0.6
        streamQuestion["batch_size"] = 5
        let lines = List[string](service.StreamIndex(handle, streamQuestion))
        Assert.Equal(3, lines.Count)
        let rows = JsonArray()
        for line in lines {
            for row in Js.Arr(Js.Obj(Js.Parse(line))!!["rows"])!! {
                rows.Add(Js.Clone(row))
            }
        }
        Fixture.JsonClose(Js.Parse(Js.Write(expected["answers"]!!["apply"]!!["rows"])), rows, [0]string)
        let changed = JsonObject()
        changed["question_ref"] = reference
        changed["options"] = JsonArray()
        named["apply"] = changed
        let error = Assert.Throws[ContractError](() -> service.Decide(request))
        Assert.Equal("prewarm_override", error.Code)
    }

    @Fact
    public func ValidationErrorsAreTyped() {
        let f = Fixture.Load("decisions.json")
        let service = Service(f)
        let check = (code string, json string) -> {
            let e = Assert.Throws[ContractError](() -> service.Decide(Js.Parse(json)))
            Assert.Equal(code, e.Code)
        }
        check("request_shape", "{}")
        check("question_limit", "{\"state\": \"x\", \"questions\": {}}")
        check("embedder_revision", "{\"state\": [1,2,3,4,5,6,7,8], \"model\": \"other\", \"questions\": {\"a\": {}}}")
        check(
            "embedder_revision",
            "{\"state\": {\"vector\": [1,2,3,4,5,6,7,8], \"revision\": \"old\"}, \"questions\": {\"a\": {}}}"
        )
        check("invalid_vector", "{\"state\": [1,2,3], \"questions\": {\"a\": {}}}")
        check("zero_vector", "{\"state\": [0,0,0,0,0,0,0,0], \"questions\": {\"a\": {}}}")
        check(
            "threshold",
            "{\"state\": [1,2,3,4,5,6,7,8], \"questions\": {\"a\": {\"options\": [[1,0,0,0,0,0,0,0]], \"threshold\": 2}}}"
        )
        check(
            "option_labels",
            "{\"state\": [1,2,3,4,5,6,7,8], \"questions\": {\"a\": {\"instructions_vec\": [1,1,1,1,1,1,1,1], \"options\": [{\"label\": \"none\", \"vector\": [1,0,0,0,0,0,0,0]}]}}}"
        )
        check("question_type", "{\"state\": [1,2,3,4,5,6,7,8], \"questions\": {\"a\": {\"type\": \"Bogus\"}}}")
        check(
            "unsupported_input",
            "{\"state\": [[1,2,3,4,5,6,7,8],[1,1,1,1,1,1,1,1]], \"questions\": {\"a\": {\"instructions_vec\": [1,1,1,1,1,1,1,1], \"options\": [[1,0,0,0,0,0,0,0]]}}}"
        )
        check("index_handle", "{\"state\": {\"index_ref\": \"missing\"}, \"questions\": {\"a\": {}}}")
        let e = Assert.Throws[ContractError](
            () -> DecisionsApi.Decide(
                service,
                Js.Parse("{\"model\": \"gpt\", \"state\": \"x\", \"questions\": {\"a\": {}}}")
            )
        )
        Assert.Equal("decision_model", e.Code)
        Assert.Equal(400, e.Status)
        let nulls = Assert.Throws[ContractError](
            () -> DecisionsApi.TranslateQuestion(
                Js.Parse("{\"type\": \"score\", \"instructions\": \"x\", \"criteria\": [\"a\", null]}")
            )
        )
        Assert.Equal("criteria", nulls.Code)
    }

    @Fact
    public func DecideRejectsMixedStateKeys() {
        let f = Fixture.Load("decisions.json")
        let service = Service(f)
        let handle = service.RegisterIndex(Js.Parse("[[1,0,0,0,0,0,0,0]]"), Js.Parse("[\"a\"]"))
        let question = "\"questions\": {\"a\": {\"type\": \"IndexApply\", \"instructions_vec\": [1,1,1,1,1,1,1,1], \"options\": [[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0]]}}"
        for stateJson in[]string{
            "{\"index_ref\": \"$handle\", \"text\": \"a\", \"texts\": [1]}",
            "{\"index_ref\": \"$handle\", \"texts\": [\"fake\"]}",
            "{\"index_ref\": \"$handle\", \"vector\": [1,0,0,0,0,0,0,0]}",
            "{\"text\": \"a\", \"vector\": [1,0,0,0,0,0,0,0]}",
            "{\"text\": \"a\", \"vectors\": [[1,0,0,0,0,0,0,0]]}",
            "{\"vector\": [1,0,0,0,0,0,0,0], \"vectors\": [[1,0,0,0,0,0,0,0]]}"
        } {
            let e = Assert.Throws[ContractError](() -> service.Decide(Js.Parse("{\"state\": $stateJson, $question}")))
            Assert.Equal("state_shape", e.Code)
        }
        let media = Assert.Throws[ContractError](
            () -> service.Decide(Js.Parse("{\"state\": {\"index_ref\": \"$handle\", \"image\": \"x\"}, $question}"))
        )
        Assert.Equal("media_unsupported", media.Code)
        let direct = Assert.Throws[ContractError](
            () -> service.Vector(Js.Parse("{\"text\": \"a\", \"vector\": [1,0,0,0,0,0,0,0]}"))
        )
        Assert.Equal("state_shape", direct.Code)

        // nearest_outcome dispatch must also reject mixed state keys and media keys.
        let store = InMemoryOutcomeStore(service.TextTag)
        store.Add("c1", "a", []float32{1, 0, 0, 0, 0, 0, 0, 0}, 1.0)
        store.Add("c2", "b", []float32{0, 1, 0, 0, 0, 0, 0, 0}, 0.5)
        let storeHandle = service.Outcomes.RegisterStore(store)
        let outcomeQuestion = "\"questions\": {\"team\": {\"type\": \"nearest_outcome\", \"store\": \"$storeHandle\", \"options\": [\"a\", \"b\"], \"k\": 1, \"min_support\": 1}}"
        let tagJson = Js.Write(service.TextTag.ToJson())
        for stateJson in[]string{
            "{\"vector\": [1,0,0,0,0,0,0,0], \"tag\": $tagJson, \"text\": \"extra\"}",
            "{\"vector\": [1,0,0,0,0,0,0,0], \"tag\": $tagJson, \"index_ref\": \"$handle\"}"
        } {
            let err = Assert.Throws[ContractError](
                () -> service.Decide(Js.Parse("{\"state\": $stateJson, $outcomeQuestion}"))
            )
            Assert.Equal("state_shape", err.Code)
        }
        let outcomeMedia = Assert.Throws[ContractError](
            () -> service.Decide(
                Js.Parse(
                    "{\"state\": {\"vector\": [1,0,0,0,0,0,0,0], \"tag\": $tagJson, \"image\": \"x\"}, $outcomeQuestion}"
                )
            )
        )
        Assert.Equal("media_unsupported", outcomeMedia.Code)
    }

    @Fact
    public func CalibrationsPersistUnderHome() {
        let f = Fixture.Load("decisions.json")
        let home = Fixture.TempDir()
        try {
            let service = Service(f, home)
            let logits = JsonArray()
            let targets = JsonArray()
            let rng = Rng(3)
            for i in 0 ... 300 {
                let row = JsonArray()
                let target = rng.NextInt(3)
                for j in 0 ... 3 {
                    row.Add(
                        rng.NextNormal() + if j == target {
                            2.0
                        } else {
                            0.0
                        }
                    )
                }
                logits.Add(row)
                targets.Add(target)
            }
            let t = service.RegisterCalibration("topics", logits, targets)
            Assert.True(t > 0)
            let reloaded = Service(f, home)
            Assert.Equal(t, reloaded.Calibration("topics")!!)
            reloaded.DeleteCalibration("topics")
            Assert.Null(Service(f, home).Calibration("topics"))
            let small = Assert.Throws[ContractError](() -> service.RegisterCalibration("x", JsonArray(), JsonArray()))
            Assert.Equal("calibration_size", small.Code)
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func MultiFieldChoiceFamilyReceivesAllFieldVectorsAndRejectsIncompatibleScorers() {
        let f = Fixture.Load("decisions.json")
        let service = Service(f)
        let fieldFamily = TestFieldChoiceFamily(service.TextTag, true)
        service.CommitFamily(fieldFamily)
        let question = "{\"family\": \"fields\", \"instructions_vec\": [1,1,1,1,1,1,1,1], \"options\": [{\"label\": \"a\", \"vector\": [1,0,0,0,0,0,0,0]}, {\"label\": \"b\", \"vector\": [0,1,0,0,0,0,0,0]}]}"
        let state = "[[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0]]"
        let response = service.Decide(Js.Parse("{\"state\": $state, \"questions\": {\"q\": $question}}"))
        Assert.Equal("b", Js.Str(response["answers"]!!["q"]!!["answer"]))
        Assert.Equal(2, fieldFamily.LastFieldCount)

        // Single-vector state is rejected.
        let single = Assert.Throws[ContractError](
            () -> service.Decide(Js.Parse("{\"state\": [1,0,0,0,0,0,0,0], \"questions\": {\"q\": $question}}"))
        )
        Assert.Equal("family_state", single.Code)

        // Single-vector index_ref is rejected for multi-field families.
        let handle = service.RegisterIndex(Js.Parse(state), Js.Parse("[\"r1\",\"r2\"]"))
        let fromIndex = Assert.Throws[ContractError](
            () -> service.Decide(
                Js.Parse("{\"state\": {\"index_ref\": \"$handle\"}, \"questions\": {\"q\": $question}}")
            )
        )
        Assert.Equal("family_state", fromIndex.Code)

        // A Fields == true family whose scorer does not implement IFieldChoiceScorer fails closed instead of dropping Rows[1..].
        let broken = TestFieldChoiceFamily(service.TextTag, false, "fields_plain")
        service.CommitFamily(broken)
        let plainQuestion = "{\"family\": \"fields_plain\", \"instructions_vec\": [1,1,1,1,1,1,1,1], \"options\": [{\"label\": \"a\", \"vector\": [1,0,0,0,0,0,0,0]}, {\"label\": \"b\", \"vector\": [0,1,0,0,0,0,0,0]}]}"
        let missing = Assert.Throws[ContractError](
            () -> service.Decide(Js.Parse("{\"state\": $state, \"questions\": {\"q\": $plainQuestion}}"))
        )
        Assert.Equal("family_scorer", missing.Code)

        // When K2Fallback routes a 2-option question to the generic PreparedQuestion, multi-field states also fail closed.
        let k2Fallback = TestFieldChoiceFamily(service.TextTag, true, "fields_k2", true)
        service.CommitFamily(k2Fallback)
        let k2Question = "{\"family\": \"fields_k2\", \"instructions_vec\": [1,1,1,1,1,1,1,1], \"options\": [{\"label\": \"a\", \"vector\": [1,0,0,0,0,0,0,0]}, {\"label\": \"b\", \"vector\": [0,1,0,0,0,0,0,0]}]}"
        let fallbackError = Assert.Throws[ContractError](
            () -> service.Decide(Js.Parse("{\"state\": $state, \"questions\": {\"q\": $k2Question}}"))
        )
        Assert.Equal("family_scorer", fallbackError.Code)
    }

    @Fact
    public func ContractHygieneEnforcesThresholdNoneLabelHexRevisionAndCustomScorerLogits() {
        let f = Fixture.Load("decisions.json")
        let service = Service(f)

        // VectorTag rejects 40-hex revision with trailing newline.
        let validHex = "0123456789abcdef0123456789abcdef01234567"
        Assert.Equal(
            "vector_tag",
            Assert.Throws[ContractError](() -> VectorTag("experimental:test", validHex + "\n", "unit", 4)).Code
        )

        // SetMembership centroid applies threshold abstention.
        let centroidHigh = service
            .Decide(
            Js.Parse(
                "{\"state\": [[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0],[0,0,1,0,0,0,0,0]], \"questions\": {\"q\": {\"type\": \"SetMembership\", \"method\": \"centroid\", \"threshold\": 0.99}}}"
            )
        )["answers"]!!["q"]!!
        Assert.Equal("none", Js.Str(centroidHigh["answer"]))
        let centroidLow = service
            .Decide(
            Js.Parse(
                "{\"state\": [[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0],[0,0,1,0,0,0,0,0]], \"questions\": {\"q\": {\"type\": \"SetMembership\", \"method\": \"centroid\", \"threshold\": 0.1}}}"
            )
        )["answers"]!!["q"]!!
        Assert.NotEqual("none", Js.Str(centroidLow["answer"]))

        // NearestReference rejects outcome label "none" so it cannot collide with abstention probabilities.
        let noneIndex = service.RegisterIndex(
            Js.Parse("[[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0]]"),
            Js.Parse("[\"r1\",\"r2\"]"),
            Js.Parse("[\"none\",\"other\"]")
        )
        Assert.Equal(
            "nearest_labels",
            Assert.Throws[ContractError](
                () -> service.Decide(
                    Js.Parse(
                        "{\"state\": [1,0,0,0,0,0,0,0], \"questions\": {\"q\": {\"type\": \"NearestReference\", \"index_ref\": \"$noneIndex\"}}}"
                    )
                )
            )
                .Code
        )

        // Custom IChoiceScorer and IFieldChoiceScorer returning wrong logit count or non-finite logits fail with family_scorer.
        for badLogits in[][]float64{
            []float64{1.0},
            []float64{Double.NaN, 0.0, -1.0},
            []float64{Double.PositiveInfinity, 0.0, -1.0}
        } {
            let badFamily = TestBadLogitFamily(service.TextTag, badLogits, false)
            service.CommitFamily(badFamily)
            let q = "{\"family\": \"bad_logits\", \"instructions_vec\": [1,1,1,1,1,1,1,1], \"options\": [{\"label\": \"a\", \"vector\": [1,0,0,0,0,0,0,0]}, {\"label\": \"b\", \"vector\": [0,1,0,0,0,0,0,0]}]}"
            let err = Assert.Throws[ContractError](
                () -> service.Decide(Js.Parse("{\"state\": [1,0,0,0,0,0,0,0], \"questions\": {\"q\": $q}}"))
            )
            Assert.Equal("family_scorer", err.Code)

            let badFieldFamily = TestBadLogitFamily(service.TextTag, badLogits, true)
            service.CommitFamily(badFieldFamily)
            let fieldErr = Assert.Throws[ContractError](
                () -> service.Decide(
                    Js.Parse("{\"state\": [[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0]], \"questions\": {\"q\": $q}}")
                )
            )
            Assert.Equal("family_scorer", fieldErr.Code)
        }
    }
}

internal class TestBadLogitFamily : IChoiceFamily, IFieldChoiceScorer {
    private let tag VectorTag
    private let returned[]float64
    private let fields bool

    public init(tag VectorTag, returned[]float64, fields bool = false) {
        this.tag = tag
        this.returned = returned
        this.fields = fields
    }

    public prop Name string -> "bad_logits"
    public prop Objective string -> "choice"
    public prop Form string -> "linear"
    public prop Tag VectorTag -> tag
    public prop Report JsonObject -> JsonObject()
    public prop Labels[]string -> []string{"a", "b"}
    public prop OptionVectors[][]float32 -> [][]float32{
        []float32{1, 0, 0, 0, 0, 0, 0, 0},
        []float32{0, 1, 0, 0, 0, 0, 0, 0}
    }
    public prop Temperature float64 -> 1.0
    public prop Calibrated bool -> false
    public prop K2Fallback bool -> false
    public prop Fields bool -> fields

    public func Save(basePath string) JsonObject -> JsonObject()

    public func Bind(question[]float32, labels[]string, options[][]float32) IChoiceScorer -> this

    public func Logits(state[]float32)[]float64 -> returned

    public func FieldLogits(fieldRows[][]float32)[]float64 -> returned
}

internal class TestFieldChoiceFamily : IChoiceFamily {
    private let name string
    private let tag VectorTag
    private let supportsFieldScorer bool
    private let k2Fallback bool
    public var LastFieldCount int32 = 0

    public init(tag VectorTag, supportsFieldScorer bool, name string = "fields", k2Fallback bool = false) {
        this.name = name
        this.tag = tag
        this.supportsFieldScorer = supportsFieldScorer
        this.k2Fallback = k2Fallback
    }

    public prop Name string -> name
    public prop Objective string -> "choice"
    public prop Form string -> "linear"
    public prop Tag VectorTag -> tag
    public prop Report JsonObject -> JsonObject()
    public prop Labels[]string -> []string{"a", "b"}
    public prop OptionVectors[][]float32 -> [][]float32{
        []float32{1, 0, 0, 0, 0, 0, 0, 0},
        []float32{0, 1, 0, 0, 0, 0, 0, 0}
    }
    public prop Temperature float64 -> 1.0
    public prop Calibrated bool -> false
    public prop K2Fallback bool -> k2Fallback
    public prop Fields bool -> true

    public func Save(basePath string) JsonObject -> JsonObject()

    public func Bind(question[]float32, labels[]string, options[][]float32) IChoiceScorer {
        if supportsFieldScorer {
            return TestFieldScorer(this)
        }
        return TestPlainScorer()
    }
}

internal class TestFieldScorer : IFieldChoiceScorer {
    private let owner TestFieldChoiceFamily
    public init(owner TestFieldChoiceFamily) {
        this.owner = owner
    }

    public func Logits(state[]float32)[]float64 -> throw InvalidOperationException("FieldLogits should be called")

    public func FieldLogits(fields[][]float32)[]float64 {
        owner.LastFieldCount = fields.Length
        // Pick "b" based on the second field vector so dropping Rows[1..] would fail the assertion.
        let second = fields[1]
        return []float64{float64(second[0]) * 5.0, float64(second[1]) * 5.0, -5.0}
    }
}

internal class TestPlainScorer : IChoiceScorer {
    public func Logits(state[]float32)[]float64 -> []float64{1.0, 0.0, -5.0}
}
