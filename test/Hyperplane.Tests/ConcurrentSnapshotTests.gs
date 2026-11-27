package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.IO
import System.Text.Json.Nodes
import System.Threading
import Xunit

public class SnapshotProbe : IChoiceFamily, IChoiceScorer {
    private let tag VectorTag
    private let identity string
    private let value float64
    public let Entered CountdownEvent
    public let Resume ManualResetEventSlim = ManualResetEventSlim(true)
    public var Block bool = false
    public var MutateInput bool = false
    public var MutateBinding bool = false
    public var Fallback bool = false

    public init(tag VectorTag, identity string, value float64, entries int32 = 1) {
        this.tag = tag
        this.identity = identity
        this.value = value
        Entered = CountdownEvent(entries)
    }

    public prop Name string -> "snapshot"
    public prop Objective string -> "choice"
    public prop Form string -> "custom"
    public prop Tag VectorTag -> tag
    public prop Report JsonObject -> JsonObject()
    public prop Identity string? -> identity
    public prop Labels[]string -> []string{"a", "b"}
    public prop OptionVectors[][]float32 -> [][]float32{[]float32{1, 0}, []float32{0, 1}}
    public prop Temperature float64 -> 1.0
    public prop Calibrated bool -> false
    public prop K2Fallback bool -> Fallback
    public prop Fields bool -> false

    public func Save(basePath string) JsonObject {
        throw NotSupportedException()
    }

    public func Bind(question[]float32, labels[]string, options[][]float32) IChoiceScorer {
        if MutateBinding {
            question[0] = 999.0f
            labels[0] = "changed"
            options[0][0] = 999.0f
        }
        return this
    }

    public func Logits(state[]float32)[]float64 {
        if Block {
            if Entered.CurrentCount > 0 {
                Entered.Signal()
            }
            if !Resume.Wait(TimeSpan.FromSeconds(15)) {
                throw TimeoutException()
            }
        }
        if MutateInput {
            state[0] = 999.0f
        }
        return []float64{value, -value, -10.0}
    }
}

public class ConcurrentSnapshotTests {
    @Fact
    public func DiagnosticsFilterCustomIdentitiesWithoutChangingAnswers() {
        let events = List[DecisionDiagnostic]()
        let service = DecisionService(
            HeadBundle.Heuristic(2),
            DeterministicEmbedder(2),
            diagnostics: e -> events.Add(e)
        )
        let sensitive = "/private/customer/secret"
        let identities = []string{sensitive, "one", String('g', 64), String('a', 63), String('a', 64), String('A', 64)}
        for identity in identities {
            events.Clear()
            let family = SnapshotProbe(service.TextTag, identity, 2.0)
            service.CommitFamily(family)
            let request = Js.Parse("{\"state\":[1,0],\"questions\":{}}")!!.AsObject()
            request["questions"]!!["q"] = Question()
            let answer = service.Decide(request)["answers"]!!["q"]!!
            Assert.Equal(identity, Js.Str(answer["family_identity"]))
            Assert.Equal(identity, Js.Str(answer["scorer_identity"]))
            let changed = events.FindLast(e -> e.Kind == "family_change")!!
            Assert.Null(changed.FamilyIdentity)
            let served = events.FindLast(e -> e.Kind == "calibration")!!
            let expected = if identity == String('A', 64) || identity == String('a', 64) {
                String('a', 64)
            } else {
                nil
            }
            Assert.Equal(expected, served.FamilyIdentity)
            Assert.Equal(expected, served.ScorerIdentity)
            for item in events {
                if let key = item.FamilyKey {
                    Assert.Matches("^[0-9a-f]{64}$", key)
                }
                if let id = item.FamilyIdentity {
                    Assert.Matches("^[0-9a-f]{64}$", id)
                }
                if let id = item.ScorerIdentity {
                    Assert.Matches("^[0-9a-f]{64}$", id)
                }
            }
        }
        let fallback = SnapshotProbe(service.TextTag, sensitive, 2.0)
        fallback.Fallback = true
        service.CommitFamily(fallback)
        events.Clear()
        let index = service.RegisterIndex(Js.Parse("[[1,0],[0,1]]"), Js.Parse("[\"x\",\"y\"]"))
        let lines = List[string](service.StreamIndex(index, Question()))
        let row = Js.Parse(lines[0])!!["rows"]!![0]!!
        Assert.Equal(sensitive, Js.Str(row["family_identity"]))
        let emitted = events.FindLast(e -> e.Kind == "scorer_fallback")!!
        Assert.Equal("k2", emitted.Status)
        Assert.Null(emitted.FamilyIdentity)
        Assert.Equal(Js.Str(row["scorer_identity"]), emitted.ScorerIdentity)
        service.CommitFamily(SnapshotProbe(service.TextTag, sensitive, 2.0))
        let request = Js.Parse("{\"state\":[1,0],\"questions\":{}}")!!.AsObject()
        let noul = Question()
        noul["type"] = "Noul"
        request["questions"]!!["q"] = noul
        events.Clear()
        let answer = service.Decide(request)["answers"]!!["q"]!!
        let calibration = events.FindLast(e -> e.Kind == "calibration")!!
        Assert.Null(calibration.FamilyIdentity)
        Assert.Equal(sensitive, Js.Str(answer["family_identity"]))
        Assert.Equal("family", Js.Str(answer["scorer_type"]))
        Assert.Equal(Js.Str(answer["scorer_identity"]), calibration.ScorerIdentity)
        Assert.Matches("^[0-9a-f]{64}$", calibration.ScorerIdentity!!)
    }

    @Fact
    public func DiagnosticsFilterCustomFamilyAtStartup() {
        let home = Path.Combine(Directory.GetCurrentDirectory(), "diagnostics-" + Guid.NewGuid().ToString("N"))
        let directory = Path.Combine(home, "registry", "families")
        Directory.CreateDirectory(directory)
        try {
            File.WriteAllText(Path.Combine(directory, "custom.json"), "{}")
            let events = List[DecisionDiagnostic]()
            let tag = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2)).TextTag
            let service = DecisionService(
                HeadBundle.Heuristic(2),
                DeterministicEmbedder(2),
                home,
                familyLoader: (_, _) -> SnapshotProbe(tag, "/private/customer/secret", 2.0),
                diagnostics: e -> events.Add(e)
            )
            Assert.NotNull(service.Family("snapshot"))
            let loaded = events.FindLast(e -> e.Kind == "family_load")!!
            Assert.Equal("loaded", loaded.Status)
            Assert.Null(loaded.FamilyIdentity)
            Assert.Null(loaded.ScorerIdentity)
            Assert.Equal(Hashing.Sha256Hex("snapshot"), loaded.FamilyKey)
        } finally {
            Directory.Delete(home, true)
        }
    }

    private func Service() DecisionService {
        return DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), allowUnboundCalibration: true)
    }

    private func Question() JsonObject {
        return Js.Parse(
            "{\"type\":\"Choice\",\"family\":\"snapshot\",\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}"
        )!!.AsObject()
    }

    private func Request(reference string) JsonObject {
        let body = Js.Parse("{\"state\":[1,0],\"questions\":{\"first\":{},\"second\":{}}}")!!.AsObject()
        body["questions"]!!["first"]!!["question_ref"] = reference
        body["questions"]!!["second"]!!["question_ref"] = reference
        return body
    }

    @Fact
    public func TwoDecisionsOverlapWithoutRegistryLock() {
        let service = Service()
        let family = SnapshotProbe(service.TextTag, "one", 2.0, 2)
        service.CommitFamily(family)
        let reference = service.RegisterQuestion(Question())
        family.Block = true
        family.Resume.Reset()
        let first = TestWorker.Run(() -> service.Decide(Request(reference)))
        let second = TestWorker.Run(() -> service.Decide(Request(reference)))
        try {
            Assert.True(family.Entered.Wait(TimeSpan.FromSeconds(5)), "Both decisions must enter scoring together")
        } finally {
            family.Resume.Set()
        }
        Assert.Equal("one", Js.Str(first.GetAwaiter().GetResult()["answers"]!!["first"]!!["family_identity"]))
        Assert.Equal("one", Js.Str(second.GetAwaiter().GetResult()["answers"]!!["first"]!!["family_identity"]))
    }

    @Fact
    public func InFlightDecisionsAndStreamsKeepOneRegistryGeneration() {
        let service = Service()
        let old = SnapshotProbe(service.TextTag, "old", 2.0)
        service.CommitFamily(old)
        let reference = service.RegisterQuestion(Question())
        let index = service.RegisterIndex(
            Js.Parse("[[1,0],[0,1]]"),
            Js.Parse("[\"x\",\"y\"]"),
            Js.Parse("[\"red\",\"blue\"]")
        )
        service.SetCalibration("snapshot", "NearestReference", 2.0)
        let body = Request(reference)
        body["questions"]!!["nearest"] = Js.Parse("{\"type\":\"NearestReference\",\"family\":\"snapshot\"}")
        body["questions"]!!["nearest"]!!["index_ref"] = index
        let expected = service.Decide(body)
        let streamQuestion = JsonObject()
        streamQuestion["question_ref"] = reference
        streamQuestion["batch_size"] = 1
        let stream = service.StreamIndex(index, streamQuestion)
        old.Block = true
        old.Resume.Reset()
        let pending = TestWorker.Run(() -> service.Decide(body))
        try {
            Assert.True(old.Entered.Wait(TimeSpan.FromSeconds(5)))
            service.CommitFamily(SnapshotProbe(service.TextTag, "new", -2.0))
            service.SetCalibration("snapshot", "NearestReference", 0.1)
            Assert.True(service.DeleteIndex(index))
        } finally {
            old.Resume.Set()
        }
        let result = pending.GetAwaiter().GetResult()
        Assert.Equal(Js.Write(expected["answers"]), Js.Write(result["answers"]))
        let lines = System.Linq.Enumerable.ToArray(stream)
        Assert.Equal(2, lines.Length)
        Assert.Equal("old", Js.Str(Js.Parse(lines[0])!!["rows"]!![0]!!["family_identity"]))
        Assert.Equal("new", Js.Str(service.Decide(Request(reference))["answers"]!!["first"]!!["family_identity"]))
        Assert.Equal(
            "index_handle",
            Assert.Throws[ContractError](() -> service.StreamIndex(index, streamQuestion)).Code
        )
    }

    @Fact
    public func QuestionRegistrationRetriesIfFamilyChangesDuringBind() {
        let service = Service()
        let old = BlockingFamily(service.TextTag)
        old.ResumeBind.Reset()
        service.CommitFamily(old)
        let question = Js.Parse(
            "{\"type\":\"Choice\",\"family\":\"blocking\",\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}"
        )!!.AsObject()
        let pending = TestWorker.Run(() -> service.RegisterQuestion(question))
        let replacement = BlockingFamily(service.TextTag)
        try {
            Assert.True(old.BindStarted.Wait(TimeSpan.FromSeconds(5)))
            let writer = TestWorker.Run(() -> service.CommitFamily(replacement))
            Assert.True(writer.Wait(TimeSpan.FromSeconds(5)), "Binding must not hold the registry lock")
        } finally {
            old.ResumeBind.Set()
        }
        Assert.Same(replacement, service.Question(pending.GetAwaiter().GetResult())!!.Scorer)
    }

    @Fact
    public func UnrelatedPublicationsRetainPreparedCache() {
        let service = Service()
        service.CommitFamily(SnapshotProbe(service.TextTag, "cache", 2.0))
        let body = Request("unused")
        body["questions"]!!["first"] = Question()
        body["questions"]!!["second"] = Question()
        service.Decide(body)
        let prewarms = service.PrewarmCount
        let count = service.PreparedCount
        let index = service.RegisterIndex(Js.Parse("[[1,0]]"), Js.Parse("[\"x\"]"))
        service.SetCalibration("snapshot", "NearestReference", 2.0)
        Assert.True(service.DeleteIndex(index))
        service.Decide(body)
        Assert.Equal(prewarms, service.PrewarmCount)
        Assert.Equal(count, service.PreparedCount)
    }

    @Fact
    public func CanceledQuestionBindingDoesNotPublishCacheOrHandle() {
        let service = Service()
        let family = BlockingFamily(service.TextTag)
        service.CommitFamily(family)
        using let cancel = CancellationTokenSource()
        family.Bound = () -> cancel.Cancel()
        let question = Js.Parse(
            "{\"type\":\"Choice\",\"family\":\"blocking\",\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}"
        )!!.AsObject()
        Assert.ThrowsAny[OperationCanceledException](() -> service.RegisterQuestion(question, cancel.Token))
        Assert.Equal(0, service.PreparedCount)
        family.Bound = nil
        let reference = service.RegisterQuestion(question)
        Assert.NotNull(service.Question(reference))
    }

    @Fact
    public func CancellationAndCustomScorersCannotMutateIndexRows() {
        let service = Service()
        let family = SnapshotProbe(service.TextTag, "custom", 2.0)
        family.MutateInput = true
        family.MutateBinding = true
        service.CommitFamily(family)
        let index = service.RegisterIndex(
            Js.Parse("[[1,0],[0,1]]"),
            Js.Parse("[\"x\",\"y\"]"),
            Js.Parse("[{\"nested\":1},\"b\"]")
        )
        let reference = service.RegisterQuestion(Question())
        Assert.Equal("a", service.Question(reference)!!.Labels[0])
        let indexQuestion = Question()
        indexQuestion["type"] = "IndexApply"
        let indexReference = service.RegisterQuestion(indexQuestion)
        let body = Request(indexReference)
        body["state"] = JsonObject()
        body["state"]!!["index_ref"] = index
        service.Decide(body)
        let streamQuestion = JsonObject()
        streamQuestion["question_ref"] = reference
        let lines = service.StreamIndex(index, streamQuestion)
        System.Linq.Enumerable.ToArray(lines)
        let exposed = service.Index(index)
        exposed.Outcomes!![0]!!["nested"] = 2
        Assert.Equal(1, Js.Int(service.Index(index).Outcomes!![0]!!["nested"]))
        Assert.Equal(1.0f, service.Index(index).Vectors[0][0])
        using let cancel = CancellationTokenSource()
        family.Block = true
        family.Resume.Reset()
        let pending = TestWorker.Run(() -> service.Decide(Request(reference), cancel.Token))
        try {
            Assert.True(family.Entered.Wait(TimeSpan.FromSeconds(5)))
            cancel.Cancel()
        } finally {
            family.Resume.Set()
        }
        Assert.ThrowsAny[OperationCanceledException](() -> pending.GetAwaiter().GetResult())
    }
}
