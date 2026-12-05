package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Concurrent
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Linq
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks
import Xunit

// Family registration through DecisionService: JSON bodies, decide with `family`, persistence and deletion.
public class FamilyServiceTests {
    @Fact
    public func ChoiceFamilyBindsReaderOnlyWhenServiceEmbedsText() {
        let reader = IdentifiedReader(
            ReaderIdentity("digest", "last", 8, "cpu", "cpu", 2048, 2048, "truncate", "", true)
        )
        let service = DecisionService(HeadBundle.Heuristic(8), reader)
        let body = ChoiceBody("linear")
        let vectors = service.RegisterFamily("vectors", body)
        Assert.True(Js.IsNull(vectors["reader_identity"]))
        let prepared = JsonObject()
        prepared["type"] = "Choice"
        prepared["family"] = "vectors"
        prepared["instructions"] = "instructions"
        prepared["options"] = Js.Clone(body["options"])
        let handle = service.RegisterQuestion(prepared)
        service.RegisterFamily("vectors", body)
        let named = JsonObject()
        named["q"] = Js.Parse("{\"question_ref\":\"$handle\"}")
        let request = JsonObject()
        request["state"] = Js.FromVector(Option(0))
        request["questions"] = named
        let rebound = service.Decide(request)["answers"]!!["q"]!!
        Assert.Equal("cpu", Js.Str(rebound["reader_identity"]!!["backend"]))
        body["examples"]!![0]!!["state"] = "text"
        let text = service.RegisterFamily("text", body)
        Assert.Equal("cpu", Js.Str(text["reader_identity"]!!["backend"]))
        body["examples"]!![0]!!["state"] = Js.FromVector(Option(0))
        body["instructions_vec"] = "instructions"
        let questionText = service.RegisterFamily("question-text", body)
        Assert.Equal("cpu", Js.Str(questionText["reader_identity"]!!["backend"]))
        body["instructions_vec"] = Js.FromVector(Option(0))
        body["options"]!![0]!!["vector"] = "option text"
        let optionText = service.RegisterFamily("option-text", body)
        Assert.Equal("cpu", Js.Str(optionText["reader_identity"]!!["backend"]))
    }

    @Fact
    public func ChoiceFamilyTracksTheReaderUsedForEveryTextInput() {
        let first = Identity()
        let second = ReaderIdentity("other-digest", "last", 8, "cpu", "cpu", 2048, 2048, "truncate", "", true)
        let reader = ChangingIdentifiedReader(first)
        let service = DecisionService(HeadBundle.Heuristic(8), reader)
        let body = ChoiceBody("linear")
        body["reader_identity"] = first.ToJson()
        body["examples"]!![0]!!["state"] = "embedded by first reader"
        reader.SwitchOnCall = 1
        reader.NextIdentity = second
        let report = service.RegisterFamily("asserted", body)
        Assert.Equal("digest", Js.Str(report["reader_identity"]!!["model_digest"]))

        let inferredReader = ChangingIdentifiedReader(first)
        let inferredService = DecisionService(HeadBundle.Heuristic(8), inferredReader)
        let inferred = ChoiceBody("linear")
        inferred["examples"]!![0]!!["state"] = "embedded by first reader"
        inferredReader.SwitchOnCall = 1
        inferredReader.NextIdentity = second
        let inferredReport = inferredService.RegisterFamily("inferred", inferred)
        Assert.Equal("digest", Js.Str(inferredReport["reader_identity"]!!["model_digest"]))

        let mixedReader = ChangingIdentifiedReader(first)
        let mixedService = DecisionService(HeadBundle.Heuristic(8), mixedReader)
        let mixed = ChoiceBody("linear")
        mixed["reader_identity"] = first.ToJson()
        mixed["examples"]!![0]!!["state"] = "embedded by first reader"
        mixed["instructions_vec"] = "embedded by second reader"
        mixedReader.SwitchOnCall = 1
        mixedReader.NextIdentity = second
        Assert.Equal(
            "reader_identity_mismatch",
            Assert.Throws[ContractError](() -> mixedService.RegisterFamily("mixed", mixed)).Code
        )
    }

    @Fact
    public func CallerAssertedReaderIdentityChangesVectorFamilyIdentity() {
        let service = Service()
        let first = ChoiceBody("linear")
        first["reader_identity"] = ReaderIdentity(
            "first-digest",
            "last",
            8,
            "cpu",
            "cpu",
            2048,
            2048,
            "truncate",
            "",
            true
        ).ToJson()
        let second = ChoiceBody("linear")
        second["reader_identity"] = ReaderIdentity(
            "second-digest",
            "last",
            8,
            "cpu",
            "cpu",
            2048,
            2048,
            "truncate",
            "",
            true
        ).ToJson()
        let firstReport = service.RegisterFamily("first", first)
        let secondReport = service.RegisterFamily("second", second)
        Assert.NotEqual(Js.Str(firstReport["identity"]), Js.Str(secondReport["identity"]))
        Assert.Equal(Js.Str(firstReport["training_sha256"]), Js.Str(secondReport["training_sha256"]))
        Assert.Equal("caller_asserted", Js.Str(firstReport["reader_identity_source"]))
        Assert.Equal("first-digest", Js.Str(firstReport["reader_identity"]!!["model_digest"]))

        let boundService = Service()
        let bound = ChoiceBody("linear")
        bound["reader_identity"] = first["reader_identity"]!!.DeepClone()
        boundService.RegisterFamily("bound", bound)
        boundService.SetCalibration("bound", "Choice", 2.0)
        let changedReader = ChoiceBody("linear")
        changedReader["reader_identity"] = second["reader_identity"]!!.DeepClone()
        boundService.RegisterFamily("bound", changedReader)
        Assert.Null(boundService.Calibration("bound"))
    }

    @Fact
    public func CallerAssertedReaderIdentityPersistsAndReloadsWithProvenance() {
        let home = Home()
        try {
            let service = Service(home)
            let body = ChoiceBody("linear")
            body["reader_identity"] = Identity().ToJson()
            let report = service.RegisterFamily("asserted-persisted", body)
            let storedPath = Path.Combine(
                home,
                "registry",
                "families",
                Hashing.Sha256Hex("asserted-persisted") + ".json"
            )
            let stored = Js.Parse(File.ReadAllText(storedPath))!!
            Assert.Equal("caller_asserted", Js.Str(stored["reader_identity_source"]))

            let reopened = Service(home)
            let family = reopened.Family("asserted-persisted")!!
            Assert.Equal(Js.Str(report["identity"]), family.Identity)
            Assert.Equal("caller_asserted", Js.Str(family.Report["reader_identity_source"]))
            Assert.Equal("digest", Js.Str(family.Report["reader_identity"]!!["model_digest"]))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func CallerReaderIdentityRejectsMalformedAndUnknownFields() {
        let service = Service()
        let incomplete = ChoiceBody("linear")
        incomplete["reader_identity"] = Js.Parse("{\"model_digest\":\"digest\"}")
        Assert.Equal(
            "reader_identity",
            Assert.Throws[ContractError](() -> service.RegisterFamily("incomplete", incomplete)).Code
        )
        let unknown = ChoiceBody("linear")
        unknown["reader_identity"] = Identity().ToJson()
        unknown["reader_identity"]!!["unexpected"] = "value"
        Assert.Equal(
            "reader_identity",
            Assert.Throws[ContractError](() -> service.RegisterFamily("unknown", unknown)).Code
        )
        let unverifiedText = ChoiceBody("linear")
        unverifiedText["reader_identity"] = Identity().ToJson()
        unverifiedText["examples"]!![0]!!["state"] = "embedded by unknown reader"
        let unverifiedService = DecisionService(HeadBundle.Heuristic(8), DeterministicEmbedder(8))
        Assert.Equal(
            "reader_identity_unverifiable",
            Assert.Throws[ContractError](() -> unverifiedService.RegisterFamily("unverified", unverifiedText)).Code
        )
        let mismatchedText = ChoiceBody("linear")
        mismatchedText["reader_identity"] = Identity().ToJson()
        mismatchedText["examples"]!![0]!!["state"] = "embedded by another reader"
        let otherReader = ReaderIdentity("other-digest", "last", 8, "cpu", "cpu", 2048, 2048, "truncate", "", true)
        let mismatchService = DecisionService(HeadBundle.Heuristic(8), IdentifiedReader(otherReader))
        Assert.Equal(
            "reader_identity_mismatch",
            Assert.Throws[ContractError](() -> mismatchService.RegisterFamily("mismatch", mismatchedText)).Code
        )
    }

    @Fact
    public func RequireReaderMatchRejectsTextStatesFromAnotherReaderOnlyWhenEnabled() {
        let expected = Identity()
        let other = ReaderIdentity("other-digest", "last", 8, "cpu", "cpu", 2048, 2048, "truncate", "", true)
        let body = ChoiceBody("linear")
        body["reader_identity"] = expected.ToJson()
        let matchingService = DecisionService(HeadBundle.Heuristic(8), IdentifiedReader(expected))
        matchingService.RegisterFamily("vectors", body)
        let mismatchedService = DecisionService(HeadBundle.Heuristic(8), IdentifiedReader(other))
        mismatchedService.RegisterFamily("vectors", body)

        let question = JsonObject()
        question["type"] = "Choice"
        question["family"] = "vectors"
        question["instructions_vec"] = Js.FromVector(Option(0))
        question["options"] = Options()
        let questions = JsonObject()
        questions["q"] = question
        let request = JsonObject()
        request["state"] = "state text"
        request["questions"] = questions

        Assert.NotNull(mismatchedService.Decide(request))
        question["require_reader_match"] = true
        Assert.Equal(
            "reader_identity_mismatch",
            Assert.Throws[ContractError](() -> mismatchedService.Decide(request)).Code
        )
        question["require_reader_match"] = "true"
        Assert.Equal("reader_match", Assert.Throws[ContractError](() -> mismatchedService.Decide(request)).Code)
        question["require_reader_match"] = true
        Assert.NotNull(matchingService.Decide(request))

        let nullFamilyQuestion = JsonObject()
        nullFamilyQuestion["type"] = "Choice"
        nullFamilyQuestion["family"] = Js.Parse("null")
        nullFamilyQuestion["instructions_vec"] = Js.FromVector(Option(0))
        nullFamilyQuestion["options"] = Options()
        nullFamilyQuestion["require_reader_match"] = true
        let fallbackQuestions = JsonObject()
        fallbackQuestions["q"] = nullFamilyQuestion
        let fallbackRequest = JsonObject()
        fallbackRequest["family"] = "vectors"
        fallbackRequest["state"] = "state text"
        fallbackRequest["questions"] = fallbackQuestions
        Assert.NotNull(matchingService.Decide(fallbackRequest))
        Assert.Equal(
            "reader_identity_mismatch",
            Assert.Throws[ContractError](() -> mismatchedService.Decide(fallbackRequest)).Code
        )

        let apiQuestion = JsonObject()
        apiQuestion["type"] = "choice"
        apiQuestion["family"] = "vectors"
        apiQuestion["instructions"] = "topic"
        apiQuestion["criteria"] = Js.Parse("{\"a\":\"first\",\"b\":\"second\"}")
        apiQuestion["require_reader_match"] = true
        let apiQuestions = JsonObject()
        apiQuestions["q"] = apiQuestion
        let apiRequest = JsonObject()
        apiRequest["model"] = mismatchedService.Profile.Id
        apiRequest["state"] = "state text"
        apiRequest["questions"] = apiQuestions
        Assert.Equal(
            "reader_identity_mismatch",
            Assert.Throws[ContractError](() -> DecisionsApi.Decide(mismatchedService, apiRequest)).Code
        )

        let textIndex = mismatchedService.RegisterIndex(
            Js.Parse("{\"texts\":[\"indexed state\"]}"),
            Js.Parse("[\"row\"]")
        )
        Assert.Equal(
            "reader_identity_mismatch",
            Assert.Throws[ContractError](() -> List[string](mismatchedService.StreamIndex(textIndex, question))).Code
        )
        let prepared = JsonObject()
        prepared["type"] = "Choice"
        prepared["family"] = "vectors"
        prepared["instructions_vec"] = Js.FromVector(Option(0))
        prepared["options"] = Options()
        prepared["require_reader_match"] = true
        let preparedHandle = mismatchedService.RegisterQuestion(prepared)
        let streamReference = JsonObject()
        streamReference["question_ref"] = preparedHandle
        streamReference["type"] = "IndexApply"
        Assert.Equal(
            "reader_identity_mismatch",
            Assert.Throws[ContractError](() -> List[string](mismatchedService.StreamIndex(textIndex, streamReference)))
                .Code
        )
        streamReference["require_reader_match"] = "true"
        Assert.Equal(
            "reader_match",
            Assert.Throws[ContractError](() -> List[string](mismatchedService.StreamIndex(textIndex, streamReference)))
                .Code
        )

        let incomplete = ReaderIdentity("digest", "last", 8, nil, "cpu", 2048, 2048, "truncate", "", true)
        let incompleteService = DecisionService(HeadBundle.Heuristic(8), IdentifiedReader(incomplete))
        let incompleteBody = ChoiceBody("linear")
        incompleteBody["examples"]!![0]!!["state"] = "embedded by incomplete reader"
        incompleteService.RegisterFamily("incomplete", incompleteBody)
        question["family"] = "incomplete"
        let incompleteRequest = JsonObject()
        incompleteRequest["state"] = "state text"
        let incompleteQuestions = JsonObject()
        incompleteQuestions["q"] = question.DeepClone()
        incompleteRequest["questions"] = incompleteQuestions
        Assert.Equal(
            "reader_identity_incomplete",
            Assert.Throws[ContractError](() -> incompleteService.Decide(incompleteRequest)).Code
        )
    }

    @Fact
    public func ReaderMatchUsesIdentityCapturedWithStateEmbedding() {
        let first = Identity()
        let second = ReaderIdentity("other-digest", "last", 8, "cpu", "cpu", 2048, 2048, "truncate", "", true)
        let reader = ChangingIdentifiedReader(first)
        let service = DecisionService(HeadBundle.Heuristic(8), reader)
        let firstFamily = ChoiceBody("linear")
        firstFamily["reader_identity"] = first.ToJson()
        service.RegisterFamily("first", firstFamily)
        let secondFamily = ChoiceBody("linear")
        secondFamily["reader_identity"] = second.ToJson()
        service.RegisterFamily("second", secondFamily)

        let question = JsonObject()
        question["type"] = "Choice"
        question["family"] = "first"
        question["instructions"] = "question text"
        question["options"] = Options()
        question["require_reader_match"] = true
        let questions = JsonObject()
        questions["q"] = question
        let request = JsonObject()
        request["state"] = "state text"
        request["questions"] = questions

        reader.SwitchOnCall = reader.Calls + 2
        reader.NextIdentity = second
        Assert.NotNull(service.Decide(request)["answers"]!!["q"])

        reader.Identity = first
        reader.SwitchOnCall = reader.Calls + 2
        question["family"] = "second"
        Assert.Equal("reader_identity_mismatch", Assert.Throws[ContractError](() -> service.Decide(request)).Code)

        reader.Identity = first
        reader.SwitchOnCall = reader.Calls + 1
        let index = service.RegisterIndex(
            Js.Parse("{\"texts\":[\"indexed first\",\"indexed second\"]}"),
            Js.Parse("[\"first\",\"second\"]")
        )
        let indexQuestion = JsonObject()
        indexQuestion["type"] = "IndexApply"
        indexQuestion["family"] = "first"
        indexQuestion["instructions_vec"] = Js.FromVector(Option(0))
        indexQuestion["options"] = Options()
        indexQuestion["require_reader_match"] = true
        let streamed = List[string](service.StreamIndex(index, indexQuestion))
        Assert.Equal(2, Js.Parse(streamed[0])!!["rows"]!!.AsArray().Count)
    }

    @Fact
    public func PreparedQuestionRegistrationRejectsMalformedReaderMatchFlags() {
        let service = Service()
        let question = JsonObject()
        question["type"] = "Choice"
        question["family"] = "vectors"
        question["instructions_vec"] = Js.FromVector(Option(0))
        question["options"] = Options()
        question["require_reader_match"] = true
        let handle = service.RegisterQuestion(question)

        let malformed = question.DeepClone().AsObject()
        malformed["require_reader_match"] = "true"
        Assert.Equal("reader_match", Assert.Throws[ContractError](() -> service.RegisterQuestion(malformed)).Code)
        let referenceOverride = JsonObject()
        referenceOverride["question_ref"] = handle
        referenceOverride["require_reader_match"] = "true"
        Assert.Equal(
            "reader_match",
            Assert.Throws[ContractError](() -> service.RegisterQuestion(referenceOverride)).Code
        )
    }

    private func Identity() ReaderIdentity ->
    ReaderIdentity("digest", "last", 8, "cpu", "cpu", 2048, 2048, "truncate", "", true)

    @Fact
    public func DiagnosticsDescribeCommittedFallbackAndStreamSnapshots() {
        let home = Path.Combine(Directory.GetCurrentDirectory(), "diagnostics-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(home)
        try {
            let events = ConcurrentQueue[DecisionDiagnostic]()
            let head = HeadBundle.Heuristic(8)
            let reader = DeterministicEmbedder(8)
            let service = DecisionService(head, reader, home, diagnostics: e -> events.Enqueue(e))
            let scorer = ResidualChoiceScorer.Create(60, 8)
            let family = ResidualChoiceFamily(
                "switch",
                service.TextTag,
                scorer,
                head.Head,
                Option(0),
                labels,
                [][]float32{Option(0), Option(1), Option(2)},
                1.0,
                false,
                true,
                JsonObject()
            )
            service.CommitFamily(family)
            let q = JsonObject()
            q["family"] = "switch"
            q["instructions_vec"] = Js.FromVector(Option(0))
            q["options"] = Options()
            q["options"]!!.AsArray().RemoveAt(2)
            let reference = service.RegisterQuestion(q)
            Assert.Empty(events.Where(e -> e.Kind == "scorer_fallback"))
            let index = service.RegisterIndex(
                Js.FromMatrix([][]float32{Option(0), Option(1), Option(0)}),
                Js.Parse("[\"a\",\"b\",\"c\"]")
            )
            let stream = service.StreamIndex(
                index,
                Js.Parse("{\"question_ref\":\"$reference\",\"batch_size\":1}")!!.AsObject()
            )
            Assert.Empty(events.Where(e -> e.Kind == "scorer_fallback"))
            let lines = List[string](stream)
            Assert.Equal(3, lines.Count)
            let row = Js.Parse(lines[0])!!["rows"]!![0]!!
            let fallback = events.Where(e -> e.Kind == "scorer_fallback").Single()
            Assert.Equal("k2", fallback.Status)
            Assert.Equal(Hashing.Sha256Hex("switch"), fallback.FamilyKey)
            Assert.Equal(family.Identity, fallback.FamilyIdentity)
            Assert.Equal(Js.Str(row["scorer_identity"]), fallback.ScorerIdentity)
            Assert.Equal("inactive", events.Where(e -> e.Kind == "calibration").Single().Status)
            Assert.Equal("heuristic", events.Where(e -> e.Kind == "head").Single().Status)
            let loaded = List[DecisionDiagnostic]()
            let reopened = DecisionService(head, reader, home, diagnostics: e -> loaded.Add(e))
            Assert.Equal(family.Identity, reopened.Family("switch")!!.Identity)
            Assert.Equal(fallback.FamilyKey, loaded.Where(e -> e.Kind == "family_load").Single().FamilyKey)
            Assert.Equal("loaded", loaded.Where(e -> e.Kind == "family_load").Single().Status)
            q["require_family_scorer"] = true
            Assert.Throws[ContractError](() -> service.StreamIndex(index, q))
            Assert.Single(events.Where(e -> e.Kind == "scorer_fallback"))
            q["require_family_scorer"] = false
            let request = JsonObject()
            request["state"] = Js.FromVector(Option(0))
            let named = JsonObject()
            named["first"] = Js.Clone(q)
            named["bad"] = Js.Parse("{\"type\":\"unknown\"}")
            request["questions"] = named
            Assert.Throws[ContractError](() -> service.Decide(request))
            Assert.Single(events.Where(e -> e.Kind == "scorer_fallback"))
            q["row_cap"] = 0
            Assert.Empty(List[string](service.StreamIndex(index, q)))
            Assert.Single(events.Where(e -> e.Kind == "scorer_fallback"))
            q["family"] = "missing"
            q.Remove("row_cap")
            named.Remove("bad")
            named["first"] = Js.Clone(q)
            service.Decide(request)
            let missing = events.Last(e -> e.Kind == "scorer_fallback")
            Assert.Equal("family_missing", missing.Status)
            Assert.Equal(Hashing.Sha256Hex("missing"), missing.FamilyKey)
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func DiagnosticCallbacksAreIsolatedReentrantAndConcurrent() {
        let events = ConcurrentQueue[DecisionDiagnostic]()
        var service DecisionService? = nil
        let instance = DecisionService(
            HeadBundle.Heuristic(8),
            DeterministicEmbedder(8),
            diagnostics: e -> {
                events.Enqueue(e)
                if e.Kind == "family_change" {
                    let nested = Task.Run(() -> service!!.SetCalibration("switch", "Choice", 2.0))
                    if !nested.Wait(TimeSpan.FromSeconds(5)) {
                        throw TimeoutException()
                    }
                    throw InvalidOperationException("host error")
                }
            }
        )
        service = instance
        let family = ResidualChoiceFamily(
            "switch",
            instance.TextTag,
            ResidualChoiceScorer.Create(60, 8),
            instance.Bundle.Head,
            Option(0),
            labels,
            [][]float32{Option(0), Option(1), Option(2)},
            1.0,
            false,
            true,
            JsonObject()
        )
        instance.CommitFamily(family)
        Assert.NotNull(instance.Family("switch"))
        Assert.Equal(2.0, instance.Calibration("switch")!!)
        Assert.Empty(events.Where(e -> e.Kind == "calibration_change"))
        let workers = [8]Task
        for i in 0 ... workers.Length {
            workers[i] = Task.Run(() -> Decide(instance, "switch", Option(0)))
        }
        Task.WaitAll(workers)
        Assert.Equal(8, events.Count(e -> e.Kind == "calibration"))
        Assert.Empty(events.Where(e -> e.Kind == "scorer_fallback"))
        let quiet = DecisionService(HeadBundle.Heuristic(8), DeterministicEmbedder(8))
        Assert.NotNull(Decide(quiet, "", Option(0)))
    }

    @Fact
    public func DiagnosticsReportQuarantinedLoads() {
        let home = Path.Combine(Directory.GetCurrentDirectory(), "diagnostics-" + Guid.NewGuid().ToString("N"))
        let directory = Path.Combine(home, "registry", "families")
        Directory.CreateDirectory(directory)
        try {
            File.WriteAllText(Path.Combine(home, "registry", "calibrations.json"), "{")
            File.WriteAllText(Path.Combine(directory, "bad.json"), "{")
            let events = List[DecisionDiagnostic]()
            DecisionService(HeadBundle.Heuristic(8), DeterministicEmbedder(8), home, diagnostics: e -> events.Add(e))
            Assert.Equal("quarantined", events.Where(e -> e.Kind == "calibration_load").Single().Status)
            let failed = events.Where(e -> e.Kind == "family_load").Single()
            Assert.Equal("quarantined", failed.Status)
            Assert.Equal(Hashing.Sha256Hex("bad"), failed.FamilyKey)
            Assert.Empty(Directory.GetFiles(directory, "*.json"))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func DiagnosticsPreserveStreamSnapshotDuringReentrantReplacement() {
        var service DecisionService? = nil
        var replacement ResidualChoiceFamily? = nil
        let head = HeadBundle.Heuristic(8)
        let instance = DecisionService(
            head,
            DeterministicEmbedder(8),
            diagnostics: e -> {
                if e.Kind == "calibration" {
                    service!!.CommitFamily(replacement!!)
                }
            }
        )
        service = instance
        let scorer = ResidualChoiceScorer.Create(60, 8)
        let vectors = [][]float32{Option(0), Option(1), Option(2)}
        let first = ResidualChoiceFamily(
            "switch",
            instance.TextTag,
            scorer,
            head.Head,
            Option(0),
            labels,
            vectors,
            1.0,
            false,
            true,
            JsonObject()
        )
        replacement = ResidualChoiceFamily(
            "switch",
            instance.TextTag,
            scorer,
            head.Head,
            Option(0),
            labels,
            vectors,
            1.0,
            false,
            false,
            JsonObject()
        )
        instance.CommitFamily(first)
        let q = JsonObject()
        q["family"] = "switch"
        q["instructions_vec"] = Js.FromVector(Option(0))
        q["options"] = Options()
        q["options"]!!.AsArray().RemoveAt(2)
        q["batch_size"] = 1
        let index = instance.RegisterIndex(Js.FromMatrix([][]float32{Option(0), Option(1)}), Js.Parse("[\"a\",\"b\"]"))
        let lines = List[string](instance.StreamIndex(index, q))
        Assert.Equal(2, lines.Count)
        for line in lines {
            let row = Js.Parse(line)!!["rows"]!![0]!!
            Assert.Equal("generic", Js.Str(row["scorer_type"]))
            Assert.Equal(first.Identity, Js.Str(row["family_identity"]))
        }
        Assert.Equal(replacement.Identity, instance.Family("switch")!!.Identity)
    }

    @Fact
    public func CalibrationCriteriaAreConfigurableAndReported() {
        let service = Service()
        let body = ChoiceBody("linear")
        let train = JsonArray()
        let heldOut = JsonArray()
        for i in 0 ... 60 {
            if i < 45 {
                train.Add(i)
            } else {
                heldOut.Add(i)
            }
        }
        let split = JsonObject()
        split["train"] = train
        split["report"] = heldOut
        body["split"] = split
        body["calibration_minimum_report_rows"] = 1
        body["calibration_error_bar"] = 1.0
        let report = service.RegisterFamily("criteria", body)
        Assert.Equal(1, Js.Int(report["calibration_minimum_report_rows"])!!)
        Assert.Equal(1.0, Js.Num(report["calibration_error_bar"])!!)
        Assert.True(Js.Bool(report["calibrated"])!!)
        let state = []float32{1, 0, 0, 0, 0, 0, 0, 0}
        Assert.True(Js.Bool(Decide(service, "criteria", state)["calibrated"])!!)
        let subset = Js.Parse(
            "{\"type\":\"Choice\",\"family\":\"criteria\",\"instructions_vec\":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8]}"
        )!!.AsObject()
        let opts = Options()
        opts.RemoveAt(2)
        subset["options"] = opts
        let request = JsonObject()
        request["state"] = Js.FromVector(state)
        let named = JsonObject()
        named["q"] = subset
        request["questions"] = named
        Assert.False(Js.Bool(service.Decide(request)["answers"]!!["q"]!!["calibrated"])!!)
        subset["options"] = Options()
        request["state"] = JsonValue.Create("A technical problem")
        Assert.False(Js.Bool(service.Decide(request)["answers"]!!["q"]!!["calibrated"])!!)
        body["form"] = "residual"
        body["cv"] = Js.Parse("{\"folds\":2,\"max_epochs\":3}")
        let residual = service.RegisterFamily("criteria-residual", body)
        Assert.Equal(1, Js.Int(residual["calibration_minimum_report_rows"])!!)
        Assert.Equal(1.0, Js.Num(residual["calibration_error_bar"])!!)
        Assert.True(Js.Bool(residual["calibrated"])!!)
        body["calibration_minimum_report_rows"] = 0
        Assert.Equal(
            "calibration_criteria",
            Assert.Throws[ContractError](() -> service.RegisterFamily("bad", body)).Code
        )
        body["calibration_minimum_report_rows"] = 1
        body["calibration_error_bar"] = 1.1
        Assert.Equal(
            "calibration_criteria",
            Assert.Throws[ContractError](() -> service.RegisterFamily("bad", body)).Code
        )
    }

    @Fact
    public async func ChildProcessDrainsBothPipesAndKillsTimedOutChildren() {
        using let flooded = StartChild("--pipe-probe", "flood")
        let (output, errors) = await ReadChild(flooded, TimeSpan.FromSeconds(10))
        Assert.Equal("finished", output)
        Assert.Equal(1024 * 1024, errors.Length)
        Assert.Equal(0, flooded.ExitCode)
        using let hung = StartChild("--pipe-probe", "hang")
        let watch = Stopwatch.StartNew()
        var timedOut = false
        try {
            await ReadChild(hung, TimeSpan.FromSeconds(1))
        } catch (e TimeoutException) {
            timedOut = true
        }
        Assert.True(timedOut)
        Assert.True(hung.HasExited)
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(8))
    }

    @Fact
    public func RegistrationTrainingDigestsPreserveOriginalMaterial() {
        let service = Service()
        let choice = ChoiceBody("linear")
        for i in 0 ... choice["examples"]!!.AsArray().Count {
            choice["examples"]!![i]!!["group_id"] = "group${i / 3}"
        }
        choice["class_weight"] = Js.Parse("{\"red\":2,\"green\":3,\"blue\":4}")
        let choiceDigest = Js.Str(service.RegisterFamily("weighted", choice)["training_sha256"])!!
        choice["form"] = "residual"
        choice["cv"] = Js.Parse("{\"folds\":2,\"max_epochs\":3}")
        let residualDigest = Js.Str(service.RegisterFamily("weighted-residual", choice)["training_sha256"])!!

        let examples = JsonArray()
        let vectors = JsonArray()
        let ids = JsonArray()
        let outcomes = JsonArray()
        for i in 0 ... 30 {
            let raw = [8]float32
            raw[i % 3] = 2.0f
            let vector = Js.FromVector(raw)
            let row = JsonObject()
            row["state"] = Js.Clone(vector)
            row["price"] = float64(i % 3) * 10.0
            Js.Add(examples, row)
            Js.Add(vectors, vector)
            ids.Add("r$i")
            outcomes.Add(float64(i % 3) * 10.0)
        }
        let regression = JsonObject()
        regression["objective"] = "regress"
        regression["target"] = "price"
        regression["examples"] = examples
        regression["alphas"] = Js.Parse("[1]")
        regression["cv"] = Js.Parse("{\"folds\":2,\"repeats\":1}")
        let exampleDigest = Js.Str(service.RegisterFamily("examples", regression)["training_sha256"])!!
        regression["form"] = "kernel_ridge"
        regression["gammas"] = Js.Parse("[1]")
        let kernelDigest = Js.Str(service.RegisterFamily("examples-kernel", regression)["training_sha256"])!!
        regression["form"] = "ridge"
        let changed = [8]float32
        changed[0] = 4.0f
        examples[0]!!["state"] = Js.FromVector(changed)
        Assert.NotEqual(exampleDigest, Js.Str(service.RegisterFamily("scaled", regression)["training_sha256"]))
        changed[0] = 2.0f
        examples[0]!!["state"] = Js.FromVector(changed)
        let index = service.RegisterIndex(vectors, ids, outcomes)
        regression.Remove("examples")
        regression["from_store"] = index
        let indexDigest = Js.Str(service.RegisterFamily("index", regression)["training_sha256"])!!

        let table = JsonObject()
        for i in 0 ... 3 {
            let vector = [8]float32
            vector[i] = 1.0f
            table[labels[i].Substring(0, 1)] = Js.FromVector(vector)
        }
        let textService = DecisionService(HeadBundle.Heuristic(8), TableEmbedder(table, 8))
        let textExamples = JsonArray()
        for i in 0 ... 30 {
            let row = JsonObject()
            row["state"] = labels[i % 3].Substring(0, 1)
            row["price"] = i
            Js.Add(textExamples, row)
        }
        regression.Remove("from_store")
        regression["examples"] = textExamples
        regression["inputs"] = Js.Parse("[\"log_words\",\"log_chars\"]")
        let textDigest = Js.Str(textService.RegisterFamily("text", regression)["training_sha256"])!!
        Assert.Equal("d70c829e2352dbee6e6f3dbbd5bbe26ac6b60d25dd5cc16bbf84422de6c56c9e", choiceDigest)
        Assert.Equal(choiceDigest, residualDigest)
        Assert.Equal("89aeaaa359ceb2d8398bdda19df3cbdc56687a45407b2de455f9a682f7d9ae99", exampleDigest)
        Assert.Equal(exampleDigest, kernelDigest)
        Assert.Equal("72291e5207cff351e9918efc9ad378373cf4b74cf63a8396843a1ba57adc1b4a", indexDigest)
        Assert.Equal("80861f56cda3924c8ad31494a312b8789737289f159573f186c00cd901cb04e2", textDigest)
    }

    @Fact
    public func FamilyNoulScorerIdentityTracksTheGenericChoiceTemperature() {
        let cold = Service()
        let head = cold.Bundle.Head
        let hot = DecisionService(
            HeadBundle(nil, head, cold.GenericTemperature * 4.0, head.Temperature, head.NoneIntercept, false),
            cold.Embedder
        )
        let family = LinearChoiceFamily(
            "noul",
            cold.TextTag,
            labels,
            [][]float32{Option(0), Option(1), Option(2)},
            [][]float64{
                []float64{2, 0, 0, 0, 0, 0, 0, 0},
                []float64{0, 1, 0, 0, 0, 0, 0, 0},
                []float64{0, 0, 0.5, 0, 0, 0, 0, 0}
            },
            []float64{0, 0, 0},
            1.0,
            false,
            JsonObject()
        )
        cold.CommitFamily(family)
        hot.CommitFamily(family)
        let q = JsonObject()
        q["type"] = "Noul"
        q["family"] = "noul"
        q["options"] = Options()
        q["instructions_vec"] = Js.FromVector(Option(0))
        let request = JsonObject()
        request["state"] = Js.FromVector(Option(0))
        let questions = JsonObject()
        questions["q"] = q
        request["questions"] = questions
        let first = cold.Decide(request)["answers"]!!["q"]!!
        let second = hot.Decide(request)["answers"]!!["q"]!!
        Assert.Equal(family.Identity, Js.Str(first["family_identity"]))
        Assert.Equal(Js.Str(first["family_identity"]), Js.Str(second["family_identity"]))
        Assert.NotEqual(Js.Num(first["probabilities"]!!["red"]), Js.Num(second["probabilities"]!!["red"]))
        Assert.NotEqual(Js.Str(first["scorer_identity"]), Js.Str(second["scorer_identity"]))
        Assert.Equal(
            Js.Str(first["scorer_identity"]),
            Js.Str(cold.Decide(request)["answers"]!!["q"]!!["scorer_identity"])
        )
        let coldReference = cold.RegisterQuestion(q)
        let hotReference = hot.RegisterQuestion(q)
        questions["q"] = Js.Parse("{\"question_ref\":\"$coldReference\"}")
        Assert.Equal(
            Js.Str(first["scorer_identity"]),
            Js.Str(cold.Decide(request)["answers"]!!["q"]!!["scorer_identity"])
        )
        questions["q"] = Js.Parse("{\"question_ref\":\"$hotReference\"}")
        Assert.Equal(
            Js.Str(second["scorer_identity"]),
            Js.Str(hot.Decide(request)["answers"]!!["q"]!!["scorer_identity"])
        )
        q["type"] = "Choice"
        questions["q"] = q
        let firstChoice = cold.Decide(request)["answers"]!!["q"]!!
        let secondChoice = hot.Decide(request)["answers"]!!["q"]!!
        Assert.Equal(family.Identity, Js.Str(firstChoice["scorer_identity"]))
        Assert.Equal(Js.Str(firstChoice["scorer_identity"]), Js.Str(secondChoice["scorer_identity"]))
    }

    @Fact
    public func DecisionsApiNoulUsesFamilyChoiceScoring() {
        let table = JsonObject()
        table["no"] = Js.FromVector(Option(0))
        table["yes"] = Js.FromVector(Option(1))
        table["question"] = Js.FromVector(Option(2))
        let reader = TableEmbedder(table, 8)
        let head = HeadBundle.Heuristic(8).Head
        let cold = DecisionService(HeadBundle(nil, head, 0.5, head.Temperature, head.NoneIntercept, false), reader)
        let hot = DecisionService(HeadBundle(nil, head, 2.0, head.Temperature, head.NoneIntercept, false), reader)
        let family = LinearChoiceFamily(
            "noul",
            cold.TextTag,
            []string{"false", "true"},
            [][]float32{Option(0), Option(1)},
            [][]float64{[]float64{2, 0, 0, 0, 0, 0, 0, 0}, []float64{0, 1, 0, 0, 0, 0, 0, 0}},
            []float64{0, 0},
            1.0,
            false,
            JsonObject()
        )
        cold.CommitFamily(family)
        hot.CommitFamily(family)
        let request = JsonObject()
        request["model"] = cold.Profile.Id
        let state = JsonObject()
        state["vector"] = Js.FromVector(Option(0))
        request["state"] = state
        request["questions"] = Js.Parse(
            "{\"q\":{\"type\":\"noul\",\"family\":\"noul\",\"instructions\":\"question\",\"criteria\":{\"false\":\"no\",\"true\":\"yes\"}}}"
        )
        let first = DecisionsApi.Decide(cold, request)["answers"]!!["q"]!!
        let second = DecisionsApi.Decide(hot, request)["answers"]!!["q"]!!
        Assert.Equal(Js.Num(first["noul"]), Js.Num(second["noul"]))
        for key in[]string{"hyperplane", "venn"} {
            Assert.Equal(family.Identity, Js.Str(first[key]!!["family_identity"]))
            Assert.Equal(family.Identity, Js.Str(second[key]!!["family_identity"]))
            Assert.Equal(family.Identity, Js.Str(first[key]!!["scorer_identity"]))
            Assert.Equal(Js.Str(first[key]!!["scorer_identity"]), Js.Str(second[key]!!["scorer_identity"]))
        }
    }

    @Fact
    public func FamilyStorePreservesSignedZeroWithoutQuarantine() {
        let home = Home()
        try {
            let service = Service(home)
            let options = [][]float32{Option(0), Option(1), Option(2)}
            options[0][7] = BitConverter.Int32BitsToSingle(Int32.MinValue)
            let family = LinearChoiceFamily(
                "zero",
                service.TextTag,
                labels,
                options,
                [][]float64{
                    []float64{1, 0, 0, 0, 0, 0, 0, 0},
                    []float64{0, 1, 0, 0, 0, 0, 0, 0},
                    []float64{0, 0, 1, 0, 0, 0, 0, 0}
                },
                []float64{0, 0, 0},
                1.0,
                false,
                JsonObject()
            )
            let store = FamilyStore(Path.Combine(home, "registry", "families"))
            store.Commit(family)
            let loaded = Assert.IsType[LinearChoiceFamily](
                Assert.Single(store.LoadAll(FamilyFormats.Loader(service.Bundle.Head)))
            )
            Assert.Equal(family.Identity, loaded.Identity)
            Assert.Equal(Int32.MinValue, BitConverter.SingleToInt32Bits(loaded.OptionVectors[0][7]))
            Assert.Empty(Directory.GetFiles(store.Directory, "*.invalid"))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public async func CanonicalManifestRoundTripsSignedZeroAndLargeInt64() {
        let value = JsonObject()
        value["seed"] = 9007199254740993L
        value["zero"] = BitConverter.Int64BitsToDouble(Int64.MinValue)
        let encoded = CanonicalJson.Serialize(value)
        Assert.Equal("{\"seed\":9007199254740993,\"zero\":-0.0}", encoded)
        let decoded = Js.Parse(encoded)!!
        Assert.Equal(encoded, CanonicalJson.Serialize(decoded))
        Assert.True(Double.IsNegative(Js.Num(decoded["zero"])!!))
        Assert.Equal(encoded, CanonicalJson.Serialize(Js.Parse(Js.Write(value))))
        Assert.Equal(encoded, CanonicalJson.Serialize(Js.Parse(Js.Write(decoded))))

        let home = Home()
        try {
            let service = Service(home)
            let options = [][]float32{Option(0), Option(1), Option(2)}
            options[0][7] = BitConverter.Int32BitsToSingle(Int32.MinValue)
            let report = JsonObject()
            report["seed"] = 9007199254740993L
            let family = LinearChoiceFamily(
                "numbers",
                service.TextTag,
                labels,
                options,
                [][]float64{
                    []float64{1, 0, 0, 0, 0, 0, 0, 0},
                    []float64{0, 1, 0, 0, 0, 0, 0, 0},
                    []float64{0, 0, 1, 0, 0, 0, 0, 0}
                },
                []float64{0, 0, 0},
                1.0,
                false,
                report
            )
            let identity = family.Identity
            let store = FamilyStore(Path.Combine(home, "registry", "families"))
            store.Commit(family)
            let path = Path.Combine(store.Directory, store.Key("numbers") + ".json")
            let stored = Js.Parse(File.ReadAllText(path))!!
            Assert.Equal("9007199254740993", CanonicalJson.Serialize(stored["report"]!!["seed"]))
            Assert.Equal("-0.0", CanonicalJson.Serialize(stored["options"]!![0]!![7]))
            let crossProcessIdentity = await CrossProcessIdentity(path)
            Assert.Equal(identity, crossProcessIdentity)
            let loaded = Assert.IsType[LinearChoiceFamily](
                Assert.Single(store.LoadAll(FamilyFormats.Loader(service.Bundle.Head)))
            )
            Assert.Equal(identity, loaded.Identity)
            Assert.Equal(Int32.MinValue, BitConverter.SingleToInt32Bits(loaded.OptionVectors[0][7]))
            Assert.Empty(Directory.GetFiles(store.Directory, "*.invalid"))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func RequestSeedsKeepFullInt64Precision() {
        let service = Service()
        let body = ChoiceBody("linear")
        for value in[]string{"9007199254740993", "9223372036854775807", "-9223372036854775808"} {
            body["seed"] = Js.Parse(value)
            let report = service.RegisterFamily("seed", body)
            Assert.Equal(value, CanonicalJson.Serialize(report["seed"]))
            Assert.Equal(value, CanonicalJson.Serialize(Js.Parse(Js.Write(report))!!["seed"]))
        }
        for value in[]string{"9223372036854775808", "-9223372036854775809", "1.5"} {
            body["seed"] = Js.Parse(value)
            Assert.Equal("family_seed", Assert.Throws[ContractError](() -> service.RegisterFamily("seed", body)).Code)
        }
        Assert.Equal(9007199254740993L, Js.Int64(Js.Parse("9007199254740993.0"))!!)
        Assert.Equal(9007199254740993L, Js.Int64(Js.Parse("90071992547409930e-1"))!!)
        Assert.Equal(9007199254740993L, Js.Int64(Js.Parse(Js.Write(Js.Parse("9007199254740993.0"))))!!)
        Assert.Equal(Int64.MaxValue, Js.Int64(Js.Parse("9223372036854775807.0"))!!)
        Assert.Equal(Int64.MinValue, Js.Int64(JsonValue.Create(-9223372036854775808.0))!!)
        Assert.Null(Js.Int64(Js.Parse("1e-100")))
        Assert.Null(Js.Int64(Js.Parse("1.0000000000000000000000000000001")))
        Assert.Null(Js.Int64(JsonValue.Create(9223372036854775808.0)))
    }

    @Fact
    public async func FittedExtremeSeedAndSignedZeroReloadWithLineage() {
        let home = Home()
        try {
            let service = Service(home)
            let body = ChoiceBody("linear")
            body["seed"] = Js.Parse("9007199254740993")
            body["options"]!![0]!!["vector"]!![7] = JsonValue.Create(BitConverter.Int64BitsToDouble(Int64.MinValue))
            let report = service.RegisterFamily("extreme", body)
            let reopened = Service(home)
            let family = (reopened.Family("extreme") as LinearChoiceFamily)!!
            Assert.Equal(Js.Str(report["identity"]), family.Identity)
            let path = Path.Combine(home, "registry", "families", Hashing.Sha256Hex("extreme") + ".json")
            let crossProcessIdentity = await CrossProcessIdentity(path)
            Assert.Equal(family.Identity, crossProcessIdentity)
            Assert.Equal("9007199254740993", CanonicalJson.Serialize(family.Report["seed"]))
            Assert.Equal(Int32.MinValue, BitConverter.SingleToInt32Bits(family.OptionVectors[0][7]))
            Assert.NotNull(reopened.FamilyLineageHead("extreme"))
            Assert.Empty(Directory.GetFiles(Path.Combine(home, "registry", "families"), "*.invalid"))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func SavingRejectsChangedOrForgedTrainingReports() {
        let home = Home()
        try {
            let service = Service(home)
            service.RegisterFamily("linear", ChoiceBody("linear"))
            let family = service.Family("linear")!!
            family.Report["split_hashes"]!!["train"] = String('a', 64)
            Assert.Throws[InvalidOperationException](() -> family.Save(Path.Combine(home, "changed")))
            let original = (service.Family("linear") as LinearChoiceFamily)!!
            let caller = LinearChoiceFamily(
                "caller",
                original.Tag,
                original.Labels,
                original.OptionVectors,
                original.W,
                original.B,
                original.Temperature,
                original.Calibrated,
                original.Report
            )
            caller.Report["training_sha256"] = Js.Clone(original.Report["training_sha256"])
            caller.Report["split_hashes"] = Js.Clone(original.Report["split_hashes"])
            Assert.Throws[InvalidOperationException](() -> caller.Save(Path.Combine(home, "forged")))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func LinearDirectSaveRejectsStaleProvenance() {
        CheckStaleProvenance("linear", false)
    }

    @Fact
    public func ResidualDirectSaveRejectsStaleProvenance() {
        CheckStaleProvenance("residual", false)
    }

    @Fact
    public func RidgeDirectSaveRejectsStaleProvenance() {
        CheckStaleProvenance("ridge", false)
    }

    @Fact
    public func KernelDirectSaveRejectsStaleProvenance() {
        CheckStaleProvenance("kernel_ridge", false)
    }

    @Fact
    public func LinearStoreRejectsStaleProvenance() {
        CheckStaleProvenance("linear", true)
    }

    @Fact
    public func ResidualStoreRejectsStaleProvenance() {
        CheckStaleProvenance("residual", true)
    }

    @Fact
    public func RidgeStoreRejectsStaleProvenance() {
        CheckStaleProvenance("ridge", true)
    }

    @Fact
    public func KernelStoreRejectsStaleProvenance() {
        CheckStaleProvenance("kernel_ridge", true)
    }

    private func CheckStaleProvenance(form string, throughStore bool) {
        let home = Home()
        try {
            let service = Service(home)
            if form == "linear" || form == "residual" {
                service.RegisterFamily(form, ChoiceBody(form))
            } else {
                let examples = JsonArray()
                let random = Random(23)
                for i in 0 ... 30 {
                    let row = JsonObject()
                    row["state"] = Js.FromVector(Noisy(i % 3, random))
                    row["value"] = i
                    Js.Add(examples, row)
                }
                let body = JsonObject()
                body["objective"] = "regress"
                body["form"] = form
                body["target"] = "value"
                body["examples"] = examples
                body["alphas"] = Js.Parse("[1]")
                body["gammas"] = Js.Parse("[1]")
                body["cv"] = Js.Parse("{\"folds\":2,\"repeats\":1}")
                service.RegisterFamily(form, body)
            }
            let family = service.Family(form)!!
            let identity = family.Identity
            let direct = Path.Combine(home, "direct")
            let saved = family.Save(direct)
            let decoded = Js.Parse(CanonicalJson.Serialize(saved))!!.AsObject()
            let directLoaded = FamilyFormats.Load(decoded, direct, service.Bundle.Head)
            Assert.Equal(identity, directLoaded.Identity)
            Assert.NotNull(Js.Str(directLoaded.Report["training_sha256"]))
            let store = FamilyStore(Path.Combine(home, "registry", "families"))
            let path = Path.Combine(store.Directory, store.Key(form) + ".json")
            let oldManifest = File.ReadAllText(path)
            Assert.Equal(identity, Service(home).Family(form)!!.Identity)
            Assert.NotNull(Service(home).FamilyLineageHead(form))

            if let linear = family as LinearChoiceFamily {
                linear.W[0][0] += 1.0
            } else if let residual = family as ResidualChoiceFamily {
                residual.Scorer.NoneB2[0] += 1.0
            } else {
                let regression = (family as RegressionFamily)!!
                if form == "ridge" {
                    regression.Head.Coef!![0] += 1.0
                } else {
                    regression.Head.Dual!![0] += 1.0
                }
            }
            if throughStore {
                Assert.Throws[InvalidOperationException](() -> store.Commit(family))
            } else {
                Assert.Throws[InvalidOperationException](() -> family.Save(Path.Combine(home, "stale")))
                Assert.Empty(Directory.GetFiles(home, "stale.*"))
            }
            Assert.Equal(oldManifest, File.ReadAllText(path))
            Assert.Equal(identity, Service(home).Family(form)!!.Identity)
            Assert.NotNull(Service(home).FamilyLineageHead(form))
            family.Report.Remove("training_sha256")
            family.Report.Remove("split_hashes")
            if throughStore {
                Assert.Throws[InvalidOperationException](() -> store.Commit(family))
            } else {
                Assert.Throws[InvalidOperationException](() -> family.Save(Path.Combine(home, "stale-profile")))
            }
            family.Report.Remove("embedding_profile")
            let unverified = if throughStore {
                store.Commit(family)
            } else {
                family.Save(Path.Combine(home, "unverified"))
            }
            Assert.True(Js.IsNull(unverified["training_sha256"]))
            Assert.True(Js.IsNull(unverified["split_hashes"]))
            let basePath = if throughStore {
                Path.Combine(store.Directory, Js.Str(unverified["generation"])!!)
            } else {
                Path.Combine(home, "unverified")
            }
            let reloaded = FamilyFormats.Load(
                Js.Parse(CanonicalJson.Serialize(unverified))!!.AsObject(),
                basePath,
                service.Bundle.Head
            )
            Assert.Equal(family.Identity, reloaded.Identity)
            Assert.Null(Js.Str(reloaded.Report["training_sha256"]))
            if throughStore {
                Assert.Null(Service(home).FamilyLineageHead(form))
            }
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func TextTrainingDigestsDistinguishInputsWithIdenticalEmbeddingsAndApiReturnsIdentity() {
        let body = ChoiceBody("linear")
        let fixture = Fixture.Load("decisions.json")
        let table = Js.Clone(fixture["table"])!!.AsObject()
        let state = body["examples"]!![0]!!["state"]
        table["training-one"] = Js.Clone(state)
        table["training-two"] = Js.Clone(state)
        table["instructions"] = Js.Clone(body["instructions_vec"])
        for i in 0 ... labels.Length {
            table[labels[i]] = Js.FromVector(Option(i))
        }
        let head = CosineAbstentionHead.FromTensors(SafeTensors.Read(Fixture.Path("tiny_head.safetensors")))
        let service = DecisionService(
            HeadBundle(nil, head, 1.0, head.Temperature, head.NoneIntercept, false),
            TableEmbedder(table, 8)
        )
        body["examples"]!![0]!!["state"] = JsonValue.Create("training-one")
        let first = service.RegisterFamily("text", body)
        body["examples"]!![0]!!["state"] = JsonValue.Create("training-two")
        let second = service.RegisterFamily("text", body)
        Assert.NotEqual(Js.Str(first["training_sha256"]), Js.Str(second["training_sha256"]))
        Assert.NotEqual(Js.Str(first["identity"]), Js.Str(second["identity"]))
        let question = Js.Parse(
            "{\"type\":\"choice\",\"family\":\"text\",\"instructions\":\"instructions\",\"criteria\":{\"red\":\"red\",\"green\":\"green\",\"blue\":\"blue\"}}"
        )!!
        let stateObject = JsonObject()
        stateObject["vector"] = Js.FromVector(Option(0))
        let request = JsonObject()
        request["model"] = service.Profile.Id
        request["state"] = stateObject
        let questions = JsonObject()
        questions["q"] = question
        request["questions"] = questions
        let answer = DecisionsApi.Decide(service, request)["answers"]!!["q"]!!
        Assert.Equal(Js.Str(second["identity"]), Js.Str(answer["hyperplane"]!!["family_identity"]))
        Assert.Equal(Js.Str(second["identity"]), Js.Str(answer["venn"]!!["family_identity"]))
    }

    @Fact
    public async func FamilyIdentityTracksTrainingAndPersistsLineageAndCalibrationBinding() {
        let home = Home()
        try {
            let service = Service(home)
            let body = ChoiceBody("linear")
            let first = service.RegisterFamily("identity", body)
            let identity = Js.Str(first["identity"])!!
            let training = Js.Str(first["training_sha256"])!!
            Assert.Equal(64, identity.Length)
            Assert.Equal(64, training.Length)
            let parent = service.FamilyHistory.Lineage(service.FamilyLineageHead("identity")!!)
            Assert.Equal(2, parent.Count)
            Assert.Equal(training, Js.Str(parent[0]["payload"]!!["training_sha256"]))
            Assert.Equal(Js.Str(parent[0]["id"]), Js.Str(parent[1]["parent"]))
            Assert.Equal(identity, Js.Str(parent[1]["payload"]!!["family_identity"]))
            let repeated = service.RegisterFamily("identity", ChoiceBody("linear"))
            Assert.Equal(identity, Js.Str(repeated["identity"]))
            Assert.Equal(training, Js.Str(repeated["training_sha256"]))
            let directory = Path.Combine(home, "registry", "families")
            let path = Path.Combine(directory, Hashing.Sha256Hex("identity") + ".json")
            let manifest = Js.Parse(File.ReadAllText(path))!!
            Assert.Equal(identity, Js.Str(manifest["identity"]))
            Assert.Equal(training, Js.Str(manifest["training_sha256"]))
            Assert.Equal("hyperplane-family-identity-v2", Js.Str(manifest["identity_format"]))
            Assert.True(Js.IsNull(manifest["reader_identity_source"]))
            Assert.NotNull(manifest["split_hashes"])
            let reopened = Service(home)
            Assert.Equal(identity, reopened.Family("identity")!!.Identity)
            let crossProcessIdentity = await CrossProcessIdentity(path)
            Assert.Equal(identity, crossProcessIdentity)
            Assert.Equal(service.FamilyLineageHead("identity"), reopened.FamilyLineageHead("identity"))
            Assert.Equal(identity, Js.Str(Decide(reopened, "identity", Option(0))["family_identity"]))
            reopened.SetCalibration("identity", "Choice", 2.0)
            Assert.Equal(2.0, Service(home).Calibration("identity")!!)
            let intercept = reopened.Bundle.Head.NoneIntercept
            reopened.Bundle.Head.NoneIntercept += 0.1
            Assert.Equal(2.0, reopened.Calibration("identity")!!)
            let changedHead = DecisionService(reopened.Bundle, reopened.Embedder, home)
            Assert.Null(changedHead.Calibration("identity"))
            reopened.Bundle.Head.NoneIntercept = intercept
            Assert.Equal(2.0, reopened.Calibration("identity")!!)

            let changed = ChoiceBody("linear")
            let state = Js.Vector(changed["examples"]!![0]!!["state"])!!
            for i in 0 ... state.Length {
                state[i] *= 2.0f
            }
            changed["examples"]!![0]!!["state"] = Js.FromVector(state)
            let next = reopened.RegisterFamily("identity", changed)
            Assert.NotEqual(identity, Js.Str(next["identity"]))
            Assert.NotEqual(training, Js.Str(next["training_sha256"]))
            Assert.Null(reopened.Calibration("identity"))
            Assert.Null(Service(home).Calibration("identity"))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func RegistrySnapshotsIsolateMutableHeadsAndFamilyWeights() {
        let home = Home()
        try {
            let service = Service(home)
            service.SetCalibration("generic", "Choice", 2.0)
            let genericBefore = Decide(service, "generic", Option(0))
            service.Bundle.Head.NoneIntercept += 2.0
            service.Bundle.Head.W1[0] += 1.0f
            Assert.Equal(2.0, service.Calibration("generic")!!)
            Assert.Equal(
                CanonicalJson.Serialize(genericBefore),
                CanonicalJson.Serialize(Decide(service, "generic", Option(0)))
            )
            let changedHead = DecisionService(service.Bundle, service.Embedder, home)
            Assert.Null(changedHead.Calibration("generic"))
            Assert.NotEqual(
                Js.Str(genericBefore["scorer_identity"]),
                Js.Str(Decide(changedHead, "generic", Option(0))["scorer_identity"])
            )
            let genericQuestion = JsonObject()
            genericQuestion["type"] = "Choice"
            genericQuestion["options"] = Options()
            genericQuestion["instructions_vec"] = Js.FromVector(Option(0))
            let genericHandle = service.RegisterQuestion(genericQuestion)
            let exposedQuestion = service.Question(genericHandle)!!
            Assert.False(exposedQuestion.Scorer is PreparedQuestion)
            exposedQuestion.Labels[0] = "changed"
            exposedQuestion.Definition["family"] = "changed"
            Assert.NotEqual("changed", service.Question(genericHandle)!!.Labels[0])
            Assert.Null(Js.Str(service.Question(genericHandle)!!.Definition["family"]))

            let first = service.RegisterFamily("identity", ChoiceBody("linear"))
            let identity = Js.Str(first["identity"])!!
            service.SetCalibration("identity", "Choice", 2.0)
            let before = Decide(service, "identity", Option(0))
            let detached = (service.Family("identity") as LinearChoiceFamily)!!
            detached.W[0][0] += 10.0
            Assert.NotEqual(identity, detached.Identity)
            Assert.Equal(identity, service.Family("identity")!!.Identity)
            Assert.Equal(2.0, service.Calibration("identity")!!)
            Assert.Equal(
                CanonicalJson.Serialize(before),
                CanonicalJson.Serialize(Decide(service, "identity", Option(0)))
            )
            service.CommitFamily(detached)
            let after = Decide(service, "identity", Option(0))
            Assert.NotEqual(identity, Js.Str(after["family_identity"]))
            Assert.Equal("caller", Js.Str(after["family_provenance"]))
            Assert.Null(service.Calibration("identity"))
            Assert.Null(service.FamilyLineageHead("identity"))
            detached.W[0][0] += 10.0
            Assert.Equal(
                CanonicalJson.Serialize(after),
                CanonicalJson.Serialize(Decide(service, "identity", Option(0)))
            )
            Assert.Equal(Js.Str(after["family_identity"]), Service(home).Family("identity")!!.Identity)
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func ResidualRegistrySnapshotDoesNotExposeItsScorer() {
        let service = Service()
        service.RegisterFamily("residual", ChoiceBody("residual"))
        service.SetCalibration("residual", "Choice", 2.0)
        let before = Decide(service, "residual", Option(0))
        let detached = (service.Family("residual") as ResidualChoiceFamily)!!
        detached.Scorer.NoneB2[0] += 1.0
        detached.Universal.NoneIntercept += 1.0
        Assert.Equal(2.0, service.Calibration("residual")!!)
        Assert.Equal(CanonicalJson.Serialize(before), CanonicalJson.Serialize(Decide(service, "residual", Option(0))))
        let question = JsonObject()
        question["type"] = "Choice"
        question["family"] = "residual"
        question["options"] = Options()
        question["instructions_vec"] = Js.FromVector(Option(0))
        let handle = service.RegisterQuestion(question)
        Assert.False(service.Question(handle)!!.Scorer is ResidualQuestion)
        service.CommitFamily(detached)
        let after = Decide(service, "residual", Option(0))
        Assert.NotEqual(Js.Str(before["family_identity"]), Js.Str(after["family_identity"]))
        Assert.Equal("caller", Js.Str(after["family_provenance"]))
        Assert.Null(service.Calibration("residual"))
        Assert.Null(service.FamilyLineageHead("residual"))
    }

    @Fact
    public func LegacyFamilyRemainsUsableWithoutInventingTrainingProvenance() {
        let home = Home()
        try {
            let service = Service(home)
            service.RegisterFamily("legacy", ChoiceBody("linear"))
            let path = Path.Combine(home, "registry", "families", Hashing.Sha256Hex("legacy") + ".json")
            let manifest = Js.Parse(File.ReadAllText(path))!!.AsObject()
            manifest.Remove("identity")
            manifest.Remove("training_sha256")
            manifest.Remove("split_hashes")
            manifest["report"]!!.AsObject().Remove("training_sha256")
            manifest["report"]!!.AsObject().Remove("split_hashes")
            File.WriteAllText(path, Js.Write(manifest))
            let reopened = Service(home)
            Assert.NotNull(reopened.Family("legacy"))
            Assert.Null(reopened.FamilyLineageHead("legacy"))
            let answer = Decide(reopened, "legacy", Option(0))
            Assert.Equal("legacy", Js.Str(answer["family_provenance"]))
            Assert.NotNull(Js.Str(answer["family_identity"]))
            Assert.False(File.Exists(path + ".invalid"))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func LegacyCalibrationIsNotAppliedToARegisteredFamily() {
        let home = Home()
        try {
            let registry = Path.Combine(home, "registry")
            Directory.CreateDirectory(registry)
            File.WriteAllText(Path.Combine(registry, "calibrations.json"), "{\"identity/Choice\":2.0}")
            let service = Service(home)
            Assert.Equal(2.0, service.Calibration("identity")!!)
            service.RegisterFamily("identity", ChoiceBody("linear"))
            Assert.Null(service.Calibration("identity"))
            Assert.Null(Service(home).Calibration("identity"))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func TamperedIdentityOrProvenanceCannotBeReloadedAsVerified() {
        for field in[]string{"identity", "training_sha256", "options"} {
            let home = Home()
            try {
                Service(home).RegisterFamily("tamper", ChoiceBody("linear"))
                let path = Path.Combine(home, "registry", "families", Hashing.Sha256Hex("tamper") + ".json")
                let manifest = Js.Parse(File.ReadAllText(path))!!.AsObject()
                if field == "options" {
                    manifest["options"]!![0]!![0] = 0.125
                } else {
                    manifest[field] = String('0', 64)
                }
                File.WriteAllText(path, Js.Write(manifest))
                let service = Service(home)
                Assert.Null(service.Family("tamper"))
                Assert.Null(service.FamilyLineageHead("tamper"))
                Assert.Single(Directory.GetFiles(Path.GetDirectoryName(path)!!, "*.invalid"))
            } finally {
                Directory.Delete(home, true)
            }
        }
    }

    @Fact
    public func FailedOrCancelledPublicationDoesNotAppendFamilyLineage() {
        let home = Home()
        try {
            let service = Service(home)
            service.RegisterFamily("identity", ChoiceBody("linear"))
            let old = service.Family("identity")!!
            let id = old.Identity
            let head = service.FamilyLineageHead("identity")
            let count = service.FamilyHistory.Count
            using let cancelled = CancellationTokenSource()
            cancelled.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> service.CommitFamily(old, cancelled.Token))
            Assert.Equal(count, service.FamilyHistory.Count)
            let path = Path.Combine(home, "registry", "families", Hashing.Sha256Hex("identity") + ".json")
            File.Move(path, path + ".saved")
            Directory.CreateDirectory(path)
            Assert.ThrowsAny[IOException](() -> service.CommitFamily(old))
            Assert.Equal(id, service.Family("identity")!!.Identity)
            Assert.Equal(head, service.FamilyLineageHead("identity"))
            Assert.Equal(count, service.FamilyHistory.Count)
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func DetachedRidgeScoringUsesTruthfulSnapshot() {
        CheckDetachedRegression("ridge")
    }

    @Fact
    public func DetachedKernelScoringUsesTruthfulSnapshot() {
        CheckDetachedRegression("kernel_ridge")
    }

    @Fact
    public func CustomRegressionScoringRemainsCallerOwned() {
        let service = Service()
        let family = ProbeRegressionFamily(service.TextTag)
        let answer = service.RegressionAnswers(family, [][]float32{Option(0)})[0]
        Assert.Equal(1, family.Calls)
        Assert.Equal("custom", Js.Str(answer["family_provenance"]))
        Assert.Null(Js.Str(answer["family_identity"]))
    }

    private func CheckDetachedRegression(form string) {
        let home = Home()
        try {
            let service = Service(home)
            let examples = JsonArray()
            let random = Random(23)
            for i in 0 ... 30 {
                let row = JsonObject()
                row["state"] = Js.FromVector(Noisy(i % 3, random))
                row["value"] = i
                Js.Add(examples, row)
            }
            let body = JsonObject()
            body["objective"] = "regress"
            body["form"] = form
            body["target"] = "value"
            body["examples"] = examples
            body["alphas"] = Js.Parse("[1]")
            body["gammas"] = Js.Parse("[1]")
            body["cv"] = Js.Parse("{\"folds\":2,\"repeats\":1}")
            let report = service.RegisterFamily(form, body)
            let id = Js.Str(report["identity"])!!
            let family = (service.Family(form) as RegressionFamily)!!
            let inputs = [][]float32{Option(0), Option(1)}
            using let cancellation = CancellationTokenSource()
            cancellation.Cancel()
            Assert.ThrowsAny[OperationCanceledException](
                () -> service.RegressionAnswers(family, inputs, nil, cancellation.Token)
            )
            let unchanged = service.RegressionAnswers(family, inputs)
            for answer in unchanged {
                Assert.Equal("fitted", Js.Str(answer["family_provenance"]))
                Assert.Equal(id, Js.Str(answer["family_identity"]))
                Assert.Equal(id, Js.Str(answer["scorer_identity"]))
            }
            Assert.Equal(Js.Num(Decide(service, form, Option(0), "Score")["score"]), Js.Num(unchanged[0]["score"]))

            let path = Path.Combine(home, "legacy")
            let manifest = family.Save(path)
            manifest.Remove("identity")
            manifest.Remove("training_sha256")
            manifest.Remove("split_hashes")
            manifest["report"]!!.AsObject().Remove("training_sha256")
            manifest["report"]!!.AsObject().Remove("split_hashes")
            let legacy = RegressionFamily.Load(manifest, path)
            let legacyAnswer = service.RegressionAnswers(legacy, inputs)[0]
            Assert.Equal("legacy", Js.Str(legacyAnswer["family_provenance"]))
            Assert.Equal(legacy.Identity, Js.Str(legacyAnswer["family_identity"]))

            if form == "ridge" {
                family.Head.Coef!![0] += 1.0
            } else {
                family.Head.Dual!![0] += 1.0
            }
            let callerIdentity = family.Identity
            let digest = Js.Str(family.Report["training_sha256"])
            let direct = family.Answers(inputs, nil)
            let changed = service.RegressionAnswers(family, inputs)
            for i in 0 ... inputs.Length {
                Assert.Equal("caller", Js.Str(changed[i]["family_provenance"]))
                Assert.NotEqual(callerIdentity, Js.Str(changed[i]["family_identity"]))
                Assert.Equal(Js.Str(changed[i]["family_identity"]), Js.Str(changed[i]["scorer_identity"]))
                Assert.Equal(Js.Num(direct[i]["score"]), Js.Num(changed[i]["score"]))
            }
            Assert.Equal(callerIdentity, family.Identity)
            Assert.Equal(digest, Js.Str(family.Report["training_sha256"]))
            let caller = RegressionFamily("manual", family.Tag, family.Head, family.Report)
            caller.Report["training_sha256"] = Js.Clone(family.Report["training_sha256"])
            caller.Report["split_hashes"] = Js.Clone(family.Report["split_hashes"])
            let callerAnswer = service.RegressionAnswers(caller, inputs)[0]
            Assert.Equal("caller", Js.Str(callerAnswer["family_provenance"]))
            Assert.NotEqual(caller.Identity, Js.Str(callerAnswer["family_identity"]))
            let registry = Decide(service, form, Option(0), "Score")
            Assert.Equal(id, Js.Str(registry["family_identity"]))
            Assert.Equal("fitted", Js.Str(registry["family_provenance"]))
            service.CommitFamily(family)
            let committed = Decide(service, form, Option(0), "Score")
            Assert.Equal(Js.Str(changed[0]["family_identity"]), Js.Str(committed["family_identity"]))
            Assert.Equal(Js.Num(changed[0]["score"]), Js.Num(committed["score"]))
            Assert.Equal("caller", Js.Str(committed["family_provenance"]))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public async func RegressionIdentitiesSurviveCrossProcessAndTrackTargets() {
        let home = Home()
        try {
            let service = Service(home)
            for form in[]string{"ridge", "kernel_ridge"} {
                let examples = JsonArray()
                let random = Random(23)
                for i in 0 ... 30 {
                    let row = JsonObject()
                    row["state"] = Js.FromVector(Noisy(i % 3, random))
                    row["value"] = i
                    Js.Add(examples, row)
                }
                let body = JsonObject()
                body["objective"] = "regress"
                body["form"] = form
                body["target"] = "value"
                body["examples"] = examples
                body["alphas"] = Js.Parse("[1]")
                body["gammas"] = Js.Parse("[1]")
                body["cv"] = Js.Parse("{\"folds\":2,\"repeats\":1}")
                let first = service.RegisterFamily(form, body)
                let id = Js.Str(first["identity"])!!
                let path = Path.Combine(home, "registry", "families", Hashing.Sha256Hex(form) + ".json")
                let crossProcessIdentity = await CrossProcessIdentity(path)
                Assert.Equal(id, crossProcessIdentity)
                Assert.Equal(id, Service(home).Family(form)!!.Identity)
                let question = JsonObject()
                question["type"] = "score"
                question["family"] = form
                let questions = JsonObject()
                questions["one"] = Js.Clone(question)
                questions["two"] = Js.Clone(question)
                let state = JsonObject()
                state["vector"] = Js.FromVector(Option(0))
                let request = JsonObject()
                request["model"] = service.Profile.Id
                request["state"] = state
                request["questions"] = questions
                let answers = DecisionsApi.Decide(service, request)["answers"]!!
                for key in[]string{"one", "two"} {
                    Assert.Equal(id, Js.Str(answers[key]!!["hyperplane"]!!["family_identity"]))
                    Assert.Equal(id, Js.Str(answers[key]!!["venn"]!!["family_identity"]))
                }
                let handle = service.RegisterIndex(
                    Js.FromMatrix([]([]float32){Option(0), Option(1)}),
                    Js.Parse("[\"a\",\"b\"]")
                )
                let streamQuestion = JsonObject()
                streamQuestion["family"] = form
                streamQuestion["type"] = "IndexApply"
                streamQuestion["batch_size"] = 1
                for line in service.StreamIndex(handle, streamQuestion) {
                    Assert.Equal(id, Js.Str(Js.Parse(line)!!["rows"]!![0]!!["family_identity"]))
                }
                Assert.Equal(id, Js.Str(service.RegisterFamily(form, body)["identity"]))
                body["examples"]!![0]!!["value"] = 0.25
                Assert.NotEqual(id, Js.Str(service.RegisterFamily(form, body)["identity"]))
                let beforeMutation = Decide(service, form, Option(0), "Score")
                let detached = (service.Family(form) as RegressionFamily)!!
                if form == "ridge" {
                    detached.Head.Coef!![0] += 1.0
                } else {
                    detached.Head.Dual!![0] += 1.0
                }
                Assert.Equal(
                    CanonicalJson.Serialize(beforeMutation),
                    CanonicalJson.Serialize(Decide(service, form, Option(0), "Score"))
                )
                service.CommitFamily(detached)
                let afterMutation = Decide(service, form, Option(0), "Score")
                Assert.NotEqual(Js.Str(beforeMutation["family_identity"]), Js.Str(afterMutation["family_identity"]))
                Assert.Equal("caller", Js.Str(afterMutation["family_provenance"]))
                Assert.Null(service.FamilyLineageHead(form))
            }
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func GenericFallbackReportsBothFamilyAndActualHeadIdentities() {
        let home = Home()
        try {
            let service = Service(home)
            service.RegisterFamily("fallback", ChoiceBody("residual"))
            let original = (service.Family("fallback") as ResidualChoiceFamily)!!
            let family = ResidualChoiceFamily(
                "fallback",
                original.Tag,
                original.Scorer,
                original.Universal,
                original.Question,
                original.Labels,
                original.OptionVectors,
                original.Temperature,
                original.Calibrated,
                true,
                original.Report
            )
            service.CommitFamily(family)
            let options = Options()
            options.RemoveAt(2)
            let question = JsonObject()
            question["type"] = "Choice"
            question["family"] = "fallback"
            question["options"] = options
            question["instructions_vec"] = Js.FromVector(family.Question)
            let questions = JsonObject()
            questions["first"] = Js.Clone(question)
            questions["second"] = Js.Clone(question)
            let request = JsonObject()
            request["questions"] = questions
            request["state"] = Js.FromVector(Option(0))
            let directAnswers = service.Decide(request)["answers"]!!
            Assert.Equal("caller", Js.Str(directAnswers["first"]!!["family_provenance"]))
            Assert.Null(service.FamilyLineageHead("fallback"))
            let answers = Service(home).Decide(request)["answers"]!!
            for name in[]string{"first", "second"} {
                let answer = answers[name]!!
                Assert.Equal(family.Identity, Js.Str(answer["family_identity"]))
                Assert.Equal("legacy", Js.Str(answer["family_provenance"]))
                Assert.Equal("generic", Js.Str(answer["scorer_type"]))
                Assert.NotNull(Js.Str(answer["scorer_identity"]))
                Assert.NotEqual(family.Identity, Js.Str(answer["scorer_identity"]))
            }
            let head = service.Bundle.Head
            let hotter = DecisionService(
                HeadBundle(nil, head, service.GenericTemperature * 4.0, head.Temperature, head.NoneIntercept, false),
                service.Embedder
            )
            hotter.CommitFamily(family)
            question["type"] = "Noul"
            questions["first"] = Js.Clone(question)
            questions["second"] = Js.Clone(question)
            let coldNoul = service.Decide(request)["answers"]!!["first"]!!
            let hotNoul = hotter.Decide(request)["answers"]!!["first"]!!
            Assert.Equal(family.Identity, Js.Str(coldNoul["family_identity"]))
            Assert.Equal(Js.Str(coldNoul["family_identity"]), Js.Str(hotNoul["family_identity"]))
            Assert.Equal("generic", Js.Str(coldNoul["scorer_type"]))
            Assert.NotEqual(Js.Str(coldNoul["scorer_identity"]), Js.Str(hotNoul["scorer_identity"]))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func FamilyScorerRequirementCoversChoicesReferencesAndStreams() {
        let table = JsonObject()
        table["red text"] = Js.FromVector(Option(0))
        table["green text"] = Js.FromVector(Option(1))
        table["blue text"] = Js.FromVector(Option(2))
        table["question"] = Js.FromVector(Option(0))
        let head = HeadBundle.Heuristic(8)
        let service = DecisionService(head, TableEmbedder(table, 8))
        let family = ResidualChoiceFamily(
            "residual",
            service.TextTag,
            ResidualChoiceScorer.Create(60, 8),
            head.Head,
            Option(0),
            labels,
            [][]float32{Option(0), Option(1), Option(2)},
            1.0,
            false,
            true,
            JsonObject()
        )
        service.CommitFamily(family)
        let question = JsonObject()
        question["family"] = "residual"
        question["instructions_vec"] = Js.FromVector(Option(0))
        question["options"] = Options()
        let named = JsonObject()
        named["q"] = question
        let request = JsonObject()
        request["state"] = Js.FromVector(Option(0))
        request["questions"] = named

        question["require_family_scorer"] = true
        let normal = service.Decide(request)["answers"]!!["q"]!!
        Assert.Equal("family", Js.Str(normal["scorer_type"]))
        Assert.Equal(family.Identity, Js.Str(normal["scorer_identity"]))
        let normalRef = service.RegisterQuestion(question)
        let normalReference = Js.Parse("{\"question_ref\":\"$normalRef\"}")!!.AsObject()
        named["q"] = normalReference
        Assert.Equal("family", Js.Str(service.Decide(request)["answers"]!!["q"]!!["scorer_type"]))
        Assert.Equal(normalRef, service.RegisterQuestion(normalReference))

        question["options"]!!.AsArray().RemoveAt(2)
        named["q"] = question
        Assert.Equal("scorer_unavailable", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
        Assert.Equal("scorer_unavailable", Assert.Throws[ContractError](() -> service.RegisterQuestion(question)).Code)
        question["require_family_scorer"] = false
        let fallback = service.Decide(request)["answers"]!!["q"]!!
        let scorerId = Js.Str(fallback["scorer_identity"])
        Assert.Equal("generic", Js.Str(fallback["scorer_type"]))
        Assert.Equal(family.Identity, Js.Str(fallback["family_identity"]))
        Assert.NotEqual(family.Identity, scorerId)
        let fallbackRef = service.RegisterQuestion(question)
        let reference = Js.Parse("{\"question_ref\":\"$fallbackRef\"}")!!.AsObject()
        named["q"] = reference
        Assert.Equal(scorerId, Js.Str(service.Decide(request)["answers"]!!["q"]!!["scorer_identity"]))
        reference["require_family_scorer"] = true
        Assert.Equal("scorer_unavailable", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
        Assert.Equal("scorer_unavailable", Assert.Throws[ContractError](() -> service.RegisterQuestion(reference)).Code)
        reference["require_family_scorer"] = "true"
        Assert.Equal("scorer_requirement", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
        question["family"] = "missing"
        question["require_family_scorer"] = true
        named["q"] = question
        Assert.Equal("scorer_unavailable", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
        question["family"] = "residual"

        let index = service.RegisterIndex(Js.FromMatrix([][]float32{Option(0), Option(1)}), Js.Parse("[\"a\",\"b\"]"))
        question["type"] = "IndexApply"
        request["state"] = Js.Parse("{\"index_ref\":\"$index\"}")
        Assert.Equal("scorer_unavailable", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
        Assert.Equal(
            "scorer_unavailable",
            Assert.Throws[ContractError](() -> service.StreamIndex(index, question)).Code
        )
        question["require_family_scorer"] = false
        let inline = service.Decide(request)["answers"]!!["q"]!!
        Assert.Equal("generic", Js.Str(inline["scorer_type"]))
        for line in service.StreamIndex(index, question) {
            for row in Js.Arr(Js.Parse(line)!!["rows"])!! {
                Assert.Equal("generic", Js.Str(row["scorer_type"]))
                Assert.Equal(scorerId, Js.Str(row["scorer_identity"]))
            }
        }
        reference["require_family_scorer"] = true
        Assert.Equal(
            "scorer_unavailable",
            Assert.Throws[ContractError](() -> service.StreamIndex(index, reference)).Code
        )
        reference["require_family_scorer"] = false
        Assert.Equal(
            "generic",
            Js.Str(Js.Parse(List[string](service.StreamIndex(index, reference))[0])!!["rows"]!![0]!!["scorer_type"])
        )
        Assert.ThrowsAny[OperationCanceledException](
            () -> service.StreamIndex(index, reference, CancellationToken(true))
        )
        normalReference["require_family_scorer"] = true
        let familyStream = Js.Parse(List[string](service.StreamIndex(index, normalReference))[0])!!["rows"]!![0]!!
        Assert.Equal("family", Js.Str(familyStream["scorer_type"]))
        Assert.Equal(family.Identity, Js.Str(familyStream["scorer_identity"]))

        let api = Js.Parse(
            "{\"model\":\"${service.Profile.Id}\",\"state\":{\"vector\":[1,0,0,0.5,0,0,0,0]},\"questions\":{\"q\":{\"type\":\"choice\",\"family\":\"residual\",\"instructions\":\"question\",\"criteria\":{\"red\":\"red text\",\"green\":\"green text\"}}}}"
        )!!.AsObject()
        let apiQuestion = api["questions"]!!["q"]!!.AsObject()
        let answer = DecisionsApi.Decide(service, api)["answers"]!!["q"]!!
        for key in[]string{"hyperplane", "venn"} {
            Assert.Equal("generic", Js.Str(answer[key]!!["scorer_type"]))
            Assert.Equal(family.Identity, Js.Str(answer[key]!!["family_identity"]))
            Assert.NotEqual(family.Identity, Js.Str(answer[key]!!["scorer_identity"]))
        }
        apiQuestion["require_family_scorer"] = true
        Assert.Equal("scorer_unavailable", Assert.Throws[ContractError](() -> DecisionsApi.Decide(service, api)).Code)
        apiQuestion["criteria"]!!["blue"] = "blue text"
        Assert.Equal(
            "family",
            Js.Str(DecisionsApi.Decide(service, api)["answers"]!!["q"]!!["hyperplane"]!!["scorer_type"])
        )
    }

    @Fact
    public func StrictRegisteredQuestionsSurviveFamilyReplacementAndDeletion() {
        let home = Home()
        try {
            let head = HeadBundle.Heuristic(8)
            let reader = DeterministicEmbedder(8)
            let service = DecisionService(head, reader, home)
            let scorer = ResidualChoiceScorer.Create(60, 8)
            let vectors = [][]float32{Option(0), Option(1), Option(2)}
            let initial = ResidualChoiceFamily(
                "switch",
                service.TextTag,
                scorer,
                head.Head,
                Option(0),
                labels,
                vectors,
                1.0,
                false,
                false,
                JsonObject()
            )
            let fallback = ResidualChoiceFamily(
                "switch",
                service.TextTag,
                scorer,
                head.Head,
                Option(0),
                labels,
                vectors,
                1.0,
                false,
                true,
                JsonObject()
            )
            service.CommitFamily(initial)
            let q = JsonObject()
            q["family"] = "switch"
            q["instructions_vec"] = Js.FromVector(Option(0))
            q["options"] = Options()
            q["require_family_scorer"] = true
            let threeRef = service.RegisterQuestion(q)
            q["options"]!!.AsArray().RemoveAt(2)
            let strictRef = service.RegisterQuestion(q)
            q["require_family_scorer"] = false
            let permissiveRef = service.RegisterQuestion(q)
            let strict = Js.Parse("{\"question_ref\":\"$strictRef\"}")!!.AsObject()
            let permissive = Js.Parse("{\"question_ref\":\"$permissiveRef\"}")!!.AsObject()
            let named = JsonObject()
            named["q"] = strict
            let request = JsonObject()
            request["state"] = Js.FromVector(Option(0))
            request["questions"] = named
            let first = service.Decide(request)["answers"]!!["q"]!!
            Assert.Equal("family", Js.Str(first["scorer_type"]))
            Assert.Equal(initial.Identity, Js.Str(first["scorer_identity"]))
            let index = service.RegisterIndex(Js.FromMatrix([][]float32{Option(0)}), Js.Parse("[\"a\"]"))

            let changedVectors = [][]float32{Option(1), Option(1), Option(2)}
            let incompatible = ResidualChoiceFamily(
                "switch",
                service.TextTag,
                scorer,
                head.Head,
                Option(0),
                labels,
                changedVectors,
                1.0,
                false,
                false,
                JsonObject()
            )
            Assert.Equal("family_options", Assert.Throws[ContractError](() -> service.CommitFamily(incompatible)).Code)
            Assert.Equal(initial.Identity, service.Family("switch")!!.Identity)
            service.CommitFamily(fallback)
            Assert.Equal(fallback.Identity, service.Family("switch")!!.Identity)
            Assert.Equal(fallback.Identity, DecisionService(head, reader, home).Family("switch")!!.Identity)
            Assert.True(Js.Bool(service.Question(strictRef)!!.Definition["require_family_scorer"])!!)
            Assert.Equal("scorer_unavailable", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
            Assert.Equal(
                "scorer_unavailable",
                Assert.Throws[ContractError](() -> service.StreamIndex(index, strict)).Code
            )
            q["require_family_scorer"] = true
            named["q"] = q
            Assert.Equal("scorer_unavailable", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
            named["q"] = Js.Parse("{\"question_ref\":\"$threeRef\"}")
            let three = service.Decide(request)["answers"]!!["q"]!!
            Assert.Equal("family", Js.Str(three["scorer_type"]))
            Assert.Equal(fallback.Identity, Js.Str(three["scorer_identity"]))
            named["q"] = permissive
            let generic = service.Decide(request)["answers"]!!["q"]!!
            Assert.Equal("generic", Js.Str(generic["scorer_type"]))
            Assert.Equal(fallback.Identity, Js.Str(generic["family_identity"]))
            let genericId = Js.Str(generic["scorer_identity"])
            Assert.NotEqual(fallback.Identity, genericId)
            strict["require_family_scorer"] = false
            named["q"] = strict
            Assert.Equal(genericId, Js.Str(service.Decide(request)["answers"]!!["q"]!!["scorer_identity"]))
            strict.Remove("require_family_scorer")

            service.DeleteFamily("switch")
            Assert.Null(service.Family("switch"))
            Assert.Null(DecisionService(head, reader, home).Family("switch"))
            Assert.Equal("scorer_unavailable", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
            Assert.Equal(
                "scorer_unavailable",
                Assert.Throws[ContractError](() -> service.StreamIndex(index, strict)).Code
            )
            named["q"] = permissive
            let deleted = service.Decide(request)["answers"]!!["q"]!!
            Assert.Equal("generic", Js.Str(deleted["scorer_type"]))
            Assert.Null(Js.Str(deleted["family_identity"]))
            Assert.Equal(genericId, Js.Str(deleted["scorer_identity"]))
            let row = Js.Parse(List[string](service.StreamIndex(index, permissive))[0])!!["rows"]!![0]!!
            Assert.Equal(genericId, Js.Str(row["scorer_identity"]))

            service.CommitFamily(initial)
            named["q"] = strict
            let restored = service.Decide(request)["answers"]!!["q"]!!
            Assert.Equal("family", Js.Str(restored["scorer_type"]))
            Assert.Equal(initial.Identity, Js.Str(restored["family_identity"]))
            Assert.Equal(initial.Identity, Js.Str(restored["scorer_identity"]))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func RegressionRequestGridsValidateAndForwardKernelGamma() {
        let service = Service()
        for key in[]string{"gammas", "scales"} {
            let invalid = JsonObject()
            invalid["objective"] = "regress"
            invalid[key] = Js.Parse("[0]")
            Assert.Equal(
                "family_grid",
                Assert.Throws[ContractError](() -> service.RegisterFamily("invalid", invalid)).Code
            )
            invalid[key] = Js.Parse("\"bad\"")
            Assert.Equal(
                "family_grid",
                Assert.Throws[ContractError](() -> service.RegisterFamily("invalid", invalid)).Code
            )
        }
        let body = JsonObject()
        body["objective"] = "regress"
        body["form"] = "kernel_ridge"
        body["target"] = "value"
        body["alphas"] = Js.Parse("[0.5]")
        body["gammas"] = Js.Parse("[3.25]")
        body["cv"] = Js.Parse("{\"folds\":2,\"repeats\":1}")
        let examples = JsonArray()
        let random = Random(23)
        for i in 0 ... 30 {
            let row = JsonObject()
            row["state"] = Js.FromVector(Noisy(i % 3, random))
            row["value"] = i
            Js.Add(examples, row)
        }
        body["examples"] = examples
        Assert.Equal(3.25, Js.Num(service.RegisterFamily("kernel-grid", body)["gamma"])!!)
    }

    @Fact
    public func BalancedClassWeightReportsAgreeAcrossChoiceForms() {
        let service = Service()
        for form in[]string{"linear", "residual"} {
            let body = ChoiceBody(form)
            body["class_weight"] = "balanced"
            let report = service.RegisterFamily("balanced-" + form, body)
            Assert.Equal("balanced", Js.Str(report["class_weight"]))
        }
    }

    @Fact
    public func ChoiceDuplicatesAndWeightsProduceTheSameFitAndPersistedIdentity() {
        let home = Path.Combine(Directory.GetCurrentDirectory(), "weights-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(home)
        try {
            let service = Service(home)
            for form in[]string{"linear", "residual"} {
                for classWeight in[]string{"null", "\"balanced\"", "{\"red\":2}"} {
                    let weighted = ChoiceBody(form)
                    weighted["cv"] = Js.Parse("{\"folds\":2,\"max_epochs\":1}")
                    if classWeight != "null" {
                        weighted["class_weight"] = Js.Parse(classWeight)
                    }
                    let examples = weighted["examples"]!!.AsArray()
                    examples[0]!!["weight"] = 2.0
                    let duplicated = Js.Clone(weighted)!!.AsObject()
                    let copies = duplicated["examples"]!!.AsArray()
                    copies[0]!!.AsObject().Remove("weight")
                    Js.Add(copies, Js.Clone(copies[0]))
                    let first = service.RegisterFamily("weighted", weighted)
                    let second = service.RegisterFamily("duplicated", duplicated)
                    Assert.Equal(Js.Str(first["training_sha256"]), Js.Str(second["training_sha256"]))
                    Assert.Equal(Js.Str(first["identity"]), Js.Str(second["identity"]))
                    Assert.Equal(
                        CanonicalJson.Serialize(first["split_hashes"]),
                        CanonicalJson.Serialize(second["split_hashes"])
                    )
                    let reloaded = Service(home)
                    Assert.Equal(Js.Str(first["identity"]), reloaded.Family("weighted")!!.Identity)
                    Assert.Equal(Js.Str(second["identity"]), reloaded.Family("duplicated")!!.Identity)
                }
            }
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func ChoiceWeightsChangeIdentityAndInvalidFieldsAreRejected() {
        let service = Service()
        let original = ChoiceBody("linear")
        let baseReport = service.RegisterFamily("original", original)
        let weighted = Js.Clone(original)!!.AsObject()
        weighted["examples"]!![0]!!["weight"] = 3.0
        let report = service.RegisterFamily("weighted", weighted)
        Assert.NotEqual(Js.Str(baseReport["training_sha256"]), Js.Str(report["training_sha256"]))
        Assert.NotEqual(Js.Str(baseReport["identity"]), Js.Str(report["identity"]))
        let first = (service.Family("original") as LinearChoiceFamily)!!
        let second = (service.Family("weighted") as LinearChoiceFamily)!!
        Assert.NotEqual(first.W[0], second.W[0])
        let residual = ChoiceBody("residual")
        residual["cv"] = Js.Parse("{\"folds\":2,\"max_epochs\":1}")
        let plainResidual = service.RegisterFamily("residual-original", residual)
        residual["examples"]!![0]!!["weight"] = 3.5
        let weightedResidual = service.RegisterFamily("residual-weighted", residual)
        Assert.NotEqual(Js.Str(plainResidual["training_sha256"]), Js.Str(weightedResidual["training_sha256"]))
        let plainScorer = (service.Family("residual-original") as ResidualChoiceFamily)!!.Scorer
        let weightedScorer = (service.Family("residual-weighted") as ResidualChoiceFamily)!!.Scorer
        Assert.NotEqual(plainScorer.Parameters[0], weightedScorer.Parameters[0])
        for value in[]string{"0", "-1", "null", "true", "\"2\"", "1e400", "100000001"} {
            let invalid = Js.Clone(original)!!.AsObject()
            invalid["examples"]!![0]!!["weight"] = Js.Parse(value)
            Assert.Equal(
                "family_examples",
                Assert.Throws[ContractError](() -> service.RegisterFamily("invalid", invalid)).Code
            )
        }
        let excessiveClassWeight = Js.Clone(original)!!.AsObject()
        excessiveClassWeight["class_weight"] = Js.Parse("{\"red\":100000000}")
        Assert.Equal(
            "family_examples",
            Assert.Throws[ContractError](() -> service.RegisterFamily("too-heavy", excessiveClassWeight)).Code
        )
        let tooFew = Js.Clone(original)!!.AsObject()
        let repeated = tooFew["examples"]!!.AsArray()
        for i in 3 ... repeated.Count {
            repeated[i]!!["state"] = Js.Clone(repeated[i % 3]!!["state"])
        }
        Assert.Equal(
            "family_examples",
            Assert.Throws[ContractError](() -> service.RegisterFamily("too-few", tooFew)).Code
        )
        let typo = Js.Clone(original)!!.AsObject()
        typo["examples"]!![0]!!["wieght"] = 2
        Assert.Equal("family_examples", Assert.Throws[ContractError](() -> service.RegisterFamily("typo", typo)).Code)
        let regression = JsonObject()
        regression["objective"] = "regress"
        regression["target"] = "value"
        let rows = JsonArray()
        for i in 0 ... 10 {
            let row = JsonObject()
            row["state"] = Js.FromVector(Option(0))
            row["value"] = i
            row["weight"] = 2
            Js.Add(rows, row)
        }
        regression["examples"] = rows
        Assert.Equal(
            "family_examples",
            Assert.Throws[ContractError](() -> service.RegisterFamily("regression", regression)).Code
        )
    }

    @Fact
    public func BalancedClassWeightsUseExampleMass() {
        let service = Service()
        for form in[]string{"linear", "residual"} {
            let balanced = ChoiceBody(form)
            balanced["cv"] = Js.Parse("{\"folds\":2,\"max_epochs\":1}")
            balanced["examples"]!![0]!!["weight"] = 2.0
            balanced["class_weight"] = "balanced"
            let explicitWeights = Js.Clone(balanced)!!.AsObject()
            let classWeights = JsonObject()
            classWeights["red"] = 61.0 / 63.0
            classWeights["green"] = 61.0 / 60.0
            classWeights["blue"] = 61.0 / 60.0
            explicitWeights["class_weight"] = classWeights
            let a = service.RegisterFamily("balanced", balanced)
            let b = service.RegisterFamily("explicit", explicitWeights)
            Assert.Equal(Js.Str(a["training_sha256"]), Js.Str(b["training_sha256"]))
            Assert.Equal(Js.Str(a["identity"]), Js.Str(b["identity"]))
        }
    }

    @Fact
    public func MixedLabelDuplicatesStayTogetherAndCannotCrossExplicitSplits() {
        let service = Service()
        for form in[]string{"linear", "residual"} {
            let body = ChoiceBody(form)
            body["cv"] = Js.Parse("{\"folds\":2,\"max_epochs\":1}")
            let rows = body["examples"]!!.AsArray()
            rows[1]!!["state"] = Js.Clone(rows[0]!!["state"])
            let report = service.RegisterFamily("mixed-" + form, body)
            Assert.NotNull(report["identity"])
            Assert.Contains("grouped by normalized state", Js.Str(report["settings"]!!["chosen_by"])!!)
            let split = JsonObject()
            let train = JsonArray()
            for i in 0 ... rows.Count {
                if i != 1 {
                    Js.Add(train, JsonValue.Create(i))
                }
            }

            split["train"] = train
            split["report"] = Js.Parse("[1]")
            body["split"] = split
            Assert.Equal("family_split", Assert.Throws[ContractError](() -> service.RegisterFamily("leak", body)).Code)
            split["report"] = Js.Parse("[]")
            Assert.Equal(
                "family_split",
                Assert.Throws[ContractError](() -> service.RegisterFamily("excluded", body)).Code
            )
            let scaled = rows[0]!!["state"]!!.AsArray()
            let doubleState = JsonArray()
            for value in scaled {
                Js.Add(doubleState, JsonValue.Create(Js.Num(value)!!* 2.0))
            }
            rows[1]!!["state"] = doubleState
            split["report"] = Js.Parse("[1]")
            Assert.Equal(
                "family_split",
                Assert.Throws[ContractError](() -> service.RegisterFamily("scaled", body)).Code
            )
        }
    }

    @Fact
    public func ExplicitSplitMergesCopiesAndGroupsConnectRepeatedStates() {
        let service = Service()
        let weighted = ChoiceBody("linear")
        let rows = weighted["examples"]!!.AsArray()
        rows[0]!!["weight"] = 2
        let split = JsonObject()
        let train = JsonArray()
        for i in 0 ... rows.Count {
            Js.Add(train, JsonValue.Create(i))
        }
        split["train"] = train
        weighted["split"] = split
        let duplicates = Js.Clone(weighted)!!.AsObject()
        let copies = duplicates["examples"]!!.AsArray()
        copies[0]!!.AsObject().Remove("weight")
        Js.Add(copies, Js.Clone(copies[0]))
        Js.Add(duplicates["split"]!!["train"]!!.AsArray(), JsonValue.Create(60))
        let a = service.RegisterFamily("explicit-a", weighted)
        let b = service.RegisterFamily("explicit-b", duplicates)
        Assert.Equal(Js.Str(a["identity"]), Js.Str(b["identity"]))
        Assert.Equal(Js.Str(a["training_sha256"]), Js.Str(b["training_sha256"]))

        let grouped = ChoiceBody("linear")
        let items = grouped["examples"]!!.AsArray()
        for i in 0 ... items.Count {
            items[i]!!["group_id"] = "group-$i"
        }
        items[1]!!["state"] = Js.Clone(items[0]!!["state"])
        items[2]!!["group_id"] = "group-1"
        let partitions = JsonObject()
        let allTrain = JsonArray()
        for i in 0 ... items.Count {
            if i != 2 {
                Js.Add(allTrain, JsonValue.Create(i))
            }
        }
        partitions["train"] = allTrain
        partitions["report"] = Js.Parse("[2]")
        grouped["split"] = partitions
        Assert.Equal(
            "family_split",
            Assert.Throws[ContractError](() -> service.RegisterFamily("transitive", grouped)).Code
        )
    }

    @Fact
    public func MixedDuplicateTrainingDigestRemainsStableAcrossLookupChanges() {
        let service = Service()
        let actual = List[string]()
        for form in[]string{"linear", "residual"} {
            let body = ChoiceBody(form)
            body["cv"] = Js.Parse("{\"folds\":2,\"max_epochs\":1}")
            body["class_weight"] = "balanced"
            let rows = body["examples"]!!.AsArray()
            for i in 0 ... rows.Count {
                rows[i]!!["group_id"] = "g$i"
            }
            rows[1]!!["state"] = Js.Clone(rows[0]!!["state"])
            rows[2]!!["group_id"] = "g1"
            rows[0]!!["weight"] = 2.0
            Js.Add(rows, Js.Clone(rows[0]))
            let report = service.RegisterFamily("golden", body)
            actual.Add(Js.Str(report["training_sha256"])!!)
        }
        Assert.Equal(
            []string{
                "805c1076f2f4c6ed4744a3132dcc3a0c5da978ded88c68d93c44efc651cb0d60",
                "805c1076f2f4c6ed4744a3132dcc3a0c5da978ded88c68d93c44efc651cb0d60"
            },
            actual.ToArray()
        )
    }

    @Fact
    public func RegressionCvTranslatorRejectsInvalidIntegersAndShapes() {
        let service = Service()
        for cv in[]string{
            "{\"folds\":2.5}",
            "{\"folds\":21}",
            "{\"folds\":null}",
            "{\"repeats\":1.5}",
            "{\"repeats\":11}",
            "{\"repeats\":0}",
            "{\"repeats\":true}",
            "[]"
        } {
            let body = JsonObject()
            body["objective"] = "regress"
            body["cv"] = Js.Parse(cv)
            Assert.Equal("family_cv", Assert.Throws[ContractError](() -> service.RegisterFamily("invalid", body)).Code)
        }
        let body = JsonObject()
        body["objective"] = "regress"
        body["seed"] = Js.Parse("1e400")
        Assert.Equal("family_seed", Assert.Throws[ContractError](() -> service.RegisterFamily("invalid", body)).Code)
        body.Remove("seed")
        body["alphas"] = Js.Parse("[\"invalid\"]")
        Assert.Equal("family_grid", Assert.Throws[ContractError](() -> service.RegisterFamily("invalid", body)).Code)
        let examples = JsonArray()
        for i in 0 ... 513 {
            Js.Add(examples, JsonObject())
        }
        body["alphas"] = Js.Parse("[1]")
        body["form"] = "kernel_ridge"
        body["target"] = "value"
        body["examples"] = examples
        let error = Assert.Throws[ContractError](() -> service.RegisterFamily("large", body))
        Assert.Equal(413, error.Status)
        Assert.Equal("family_examples", error.Code)
    }

    @Fact
    public func BadFamilyManifestIsQuarantinedWithoutBlockingHealthyFamilies() {
        let home = Fixture.TempDir()
        let service = Service(home)
        service.RegisterFamily("healthy", ChoiceBody("linear"))
        let directory = Path.Combine(home, "registry", "families")
        let broken = Path.Combine(directory, "broken.json")
        File.WriteAllText(broken, "{\"generation\":")
        File.WriteAllText(Path.Combine(directory, "missing.json"), "{\"generation\":\"not-there\"}")
        let reopened = Service(home)
        Assert.NotNull(reopened.Family("healthy"))
        Assert.Single(reopened.FamilyNames)
        Assert.False(File.Exists(broken))
        let invalid = Directory.GetFiles(directory, "broken.json.*.invalid")
        Assert.Single(invalid)
        Assert.Equal("{\"generation\":", File.ReadAllText(invalid[0]))
        Assert.Single(Directory.GetFiles(directory, "missing.json.*.invalid"))
    }

    @Fact
    public func TemporaryWeightAccessFailuresPreserveManifestsForTheNextLoad() {
        let home = Fixture.TempDir()
        Service(home).RegisterFamily("healthy", ChoiceBody("linear"))
        let directory = Path.Combine(home, "registry", "families")
        let manifest = Path.Combine(directory, Hashing.Sha256Hex("healthy") + ".json")
        let original = File.ReadAllText(manifest)
        let generation = Js.Str(Js.Parse(original)!!["generation"])!!
        let weights = Path.Combine(directory, generation + LinearChoiceFamily.WeightsSuffix)
        let locked = FileStream(weights, FileMode.Open, FileAccess.Read, FileShare.None)
        try {
            Assert.ThrowsAny[IOException](() -> File.ReadAllBytes(weights))
            Assert.Null(Service(home).Family("healthy"))
            Assert.Equal(original, File.ReadAllText(manifest))
        } finally {
            locked.Dispose()
        }
        Assert.NotNull(Service(home).Family("healthy"))
        if !OperatingSystem.IsWindows() {
            let mode = File.GetUnixFileMode(weights)
            File.SetUnixFileMode(weights, UnixFileMode.None)
            try {
                Assert.Throws[UnauthorizedAccessException](() -> File.ReadAllBytes(weights))
                Assert.Null(Service(home).Family("healthy"))
                Assert.Equal(original, File.ReadAllText(manifest))
            } finally {
                File.SetUnixFileMode(weights, mode)
            }
            Assert.NotNull(Service(home).Family("healthy"))
        }
        File.Move(weights, weights + ".unavailable")
        try {
            Assert.Null(Service(home).Family("healthy"))
            Assert.Equal(original, File.ReadAllText(manifest))
        } finally {
            File.Move(weights + ".unavailable", weights)
        }
        Assert.NotNull(Service(home).Family("healthy"))
        Assert.Empty(Directory.GetFiles(directory, "*.invalid"))
        File.WriteAllBytes(weights, []byte{1, 2, 3})
        Assert.Null(Service(home).Family("healthy"))
        Assert.False(File.Exists(manifest))
        Assert.Single(Directory.GetFiles(directory, "*.invalid"))
    }

    @Fact
    public func GenerationCleanupContinuesPastIndividualFailuresAndToleratesMissingDirectories() {
        for failure in[]Exception{IOException("locked"), UnauthorizedAccessException("denied")} {
            let directory = Fixture.TempDir()
            let store = FamilyStore(directory)
            for i in 0 ... 3 {
                File.WriteAllText(Path.Combine(directory, "old.$i"), "weights")
            }
            var attempted = 0
            store.RemoveGenerationWithDelete(
                "old",
                path -> {
                    attempted += 1
                    if attempted == 1 {
                        throw failure
                    }
                    File.Delete(path)
                }
            )
            Assert.Equal(3, attempted)
            let retained = Directory.GetFiles(directory)
            Assert.Single(retained)
            File.Delete(retained[0])
            Directory.Delete(directory)
            store.RemoveGenerationWithDelete("old", path -> Assert.Fail("Unexpected file after directory removal"))
        }
    }

    @Fact
    public func FailedFamilyDeletionKeepsTheRegisteredFamily() {
        let home = Fixture.TempDir()
        let service = Service(home)
        service.RegisterFamily("healthy", ChoiceBody("linear"))
        let path = Path.Combine(home, "registry", "families", Hashing.Sha256Hex("healthy") + ".json")
        File.Move(path, path + ".saved")
        Directory.CreateDirectory(path)
        Assert.ThrowsAny[UnauthorizedAccessException](() -> service.DeleteFamily("healthy"))
        Assert.NotNull(service.Family("healthy"))
    }

    @Fact
    public func CommitValidatesPreviousGenerationAndRecoversCorruptManifest() {
        let home = Fixture.TempDir()
        let familiesDir = Path.Combine(home, "registry", "families")
        let service = Service(home)
        service.RegisterFamily("other", ChoiceBody("linear"))
        service.RegisterFamily("target", ChoiceBody("linear"))
        let targetKey = Hashing.Sha256Hex("target")
        let otherKey = Hashing.Sha256Hex("other")
        let targetManifest = Path.Combine(familiesDir, targetKey + ".json")
        let otherManifest = Path.Combine(familiesDir, otherKey + ".json")
        let outsideFile = Path.Combine(home, "registry", "sibling.keep")
        File.WriteAllText(outsideFile, "keep")

        // Legacy self-matching generation, wildcard, and traversal must never delete the new manifest, weights, or other files.
        for badGeneration in[]string{targetKey, "*", "../sibling", targetKey + "-*"} {
            let parsed = Js.Parse(File.ReadAllText(targetManifest))!!.AsObject()
            parsed["generation"] = badGeneration
            File.WriteAllText(targetManifest, CanonicalJson.Serialize(parsed))
            service.RegisterFamily("target", ChoiceBody("linear"))
            Assert.True(File.Exists(targetManifest), "Manifest was deleted for previous generation '$badGeneration'")
            Assert.True(
                File.Exists(otherManifest),
                "Sibling manifest was deleted for previous generation '$badGeneration'"
            )
            Assert.True(File.Exists(outsideFile), "Outside file was deleted for previous generation '$badGeneration'")
            let reloaded = Service(home)
            Assert.NotNull(reloaded.Family("target"))
            Assert.NotNull(reloaded.Family("other"))
        }

        // Corrupted or duplicate-property existing manifests must not block atomic replacement.
        for badManifest in[]string{"{truncated", "{\"generation\":\"a\",\"generation\":\"b\"}"} {
            File.WriteAllText(targetManifest, badManifest)
            service.RegisterFamily("target", ChoiceBody("linear"))
            Assert.True(File.Exists(targetManifest))
            let reloaded = Service(home)
            Assert.NotNull(reloaded.Family("target"))
            Assert.NotNull(reloaded.Family("other"))
        }
    }

    @Fact
    public func LoadAllQuarantinesInvalidGenerationValuesWithoutInvokingLoader() {
        let payloads = List[string]()
        for rawGeneration in[]string{"\"../escape\"", "\"*\"", "\"\"", "123", "null"} {
            payloads.Add("{\"name\":\"bad\",\"generation\":$rawGeneration}")
        }
        payloads.Add("{\"name\":\"bad\",\"generation\":\"a\",\"generation\":\"b\"}")
        for payload in payloads {
            let directory = Fixture.TempDir()
            let store = FamilyStore(directory)
            let path = Path.Combine(directory, store.Key("bad") + ".json")
            File.WriteAllText(path, payload)
            let failures = List[DecisionDiagnostic]()
            let loaded = store.LoadAllWithStatus(
                (manifest, basePath) -> {
                    Assert.Fail("Loader should not run for invalid manifest $payload")
                    throw InvalidOperationException("unreachable")
                },
                failures
            )
            Assert.Empty(loaded)
            Assert.False(File.Exists(path))
            Assert.Single(failures)
            Assert.Equal("quarantined", failures[0].Status)
        }
    }

    private let labels[]string = []string{"red", "green", "blue"}

    private func Service(home string? = nil) DecisionService {
        let f = Fixture.Load("decisions.json")
        let head = CosineAbstentionHead.FromTensors(SafeTensors.Read(Fixture.Path("tiny_head.safetensors")))
        let bundle = HeadBundle(
            nil,
            head,
            Js.Num(f["generic_temperature"])!!,
            head.Temperature,
            head.NoneIntercept,
            false
        )
        return DecisionService(bundle, TableEmbedder(f["table"]!!.AsObject(), Js.Int(f["dimensions"])!!), home)
    }

    private func Option(i int32)[]float32 {
        let v = [8]float32
        v[i] = 1.0f
        v[i + 3] = 0.5f
        return v
    }

    private func Options() JsonArray {
        let options = JsonArray()
        for i in 0 ... 3 {
            let o = JsonObject()
            o["label"] = labels[i]
            o["vector"] = Js.FromVector(Option(i))
            options.Add(o)
        }
        return options
    }

    private func Noisy(i int32, random Random)[]float32 {
        let v = Option(i)
        for j in 0 ... v.Length {
            v[j] += float32((random.NextDouble() - 0.5) * 0.3)
        }
        return v
    }

    private func ChoiceBody(form string) JsonObject {
        let random = Random(7)
        let examples = JsonArray()
        for n in 0 ... 60 {
            let e = JsonObject()
            e["state"] = Js.FromVector(Noisy(n % 3, random))
            e["label"] = labels[n % 3]
            examples.Add(e)
        }
        let body = JsonObject()
        body["form"] = form
        body["examples"] = examples
        body["options"] = Options()
        body["instructions_vec"] = Js.FromVector([]float32{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f})
        body["seed"] = 3
        if form == "residual" {
            body["cv"] = Js.Parse("{\"folds\": 2, \"max_epochs\": 3}")
        }
        return body
    }

    private func Decide(service DecisionService, family string, state[]float32, kind string = "Choice") JsonObject {
        let q = JsonObject()
        q["type"] = kind
        if kind == "Choice" {
            q["options"] = Options()
            q["instructions_vec"] = Js.FromVector([]float32{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f})
        }
        q["family"] = family
        let questions = JsonObject()
        questions["q"] = q
        let request = JsonObject()
        request["state"] = Js.FromVector(state)
        request["questions"] = questions
        return service.Decide(request)["answers"]!!["q"]!!.AsObject()
    }

    private func Home() string {
        let home = Path.Combine(Path.GetTempPath(), "hyperplane-family-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(home)
        return home
    }

    private async func CrossProcessIdentity(manifest string) string {
        using let process = StartChild("--family-identity", manifest)
        let (output, errors) = await ReadChild(process, TimeSpan.FromSeconds(30))
        Assert.True(process.ExitCode == 0, errors)
        return output.Trim()
    }

    private func StartChild(mode string, argument string) Process {
        let start = ProcessStartInfo("dotnet")
        start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "Hyperplane.ServerConcurrency.dll"))
        start.ArgumentList.Add(mode)
        start.ArgumentList.Add(argument)
        start.UseShellExecute = false
        start.RedirectStandardOutput = true
        start.RedirectStandardError = true
        return Process.Start(start)!!
    }

    private async func ReadChild(process Process, timeout TimeSpan)(string, string) {
        let output = process.StandardOutput.ReadToEndAsync()
        let errors = process.StandardError.ReadToEndAsync()
        try {
            await Task.WhenAll([]Task{process.WaitForExitAsync(), output, errors}).WaitAsync(timeout)
            return (await output, await errors)
        } finally {
            if !process.HasExited {
                try {
                    process.Kill(true)
                } catch (e InvalidOperationException) { }
                await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(3))
            }
        }
    }

    private async func ChoiceRoundTrip(form string) {
        let home = Home()
        defer Directory.Delete(home, true)
        let service = Service(home)
        let report = service.RegisterFamily("colors", ChoiceBody(form))
        Assert.NotNull(report["split_hashes"])
        Assert.NotNull(service.Family("colors"))
        let first = Decide(service, "colors", Option(2))
        Assert.Equal("blue", Js.Str(first["answer"]))
        let reloaded = Service(home)
        Assert.NotNull(reloaded.Family("colors"))
        Assert.Equal(service.Family("colors")!!.Identity, reloaded.Family("colors")!!.Identity)
        let manifest = Path.Combine(home, "registry", "families", Hashing.Sha256Hex("colors") + ".json")
        let crossProcessIdentity = await CrossProcessIdentity(manifest)
        Assert.Equal(reloaded.Family("colors")!!.Identity, crossProcessIdentity)
        let second = Decide(reloaded, "colors", Option(2))
        Assert.Equal("blue", Js.Str(second["answer"]))
        Assert.Equal(Js.Num(first["confidence"])!!, Js.Num(second["confidence"])!!, 9)
        reloaded.DeleteFamily("colors")
        Assert.Null(reloaded.Family("colors"))
        Assert.Null(Service(home).Family("colors"))
    }

    @Fact
    public async func LinearFamilyRegistersDecidesAndPersists() {
        await ChoiceRoundTrip("linear")
    }

    private func AssertSameChoice(expected JsonNode, actual JsonNode) {
        Assert.Equal(Js.Str(expected["answer"]), Js.Str(actual["answer"]))
        for label in[]string{"red", "green", "blue", "none"} {
            Assert.Equal(Js.Num(expected["probabilities"]!![label])!!, Js.Num(actual["probabilities"]!![label])!!, 6)
        }
    }

    private func LinearScaleInvariantDecisions(single bool) {
        let home = Fixture.TempDir()
        try {
            let original = Service(home)
            original.RegisterFamily("colors", ChoiceBody("linear"))
            let state = []float32{1.0f, 1.0f, 0.0f, 0.5f, 0.5f, 0.0f, 0.0f, 0.0f}
            let scaled = []float32{3.0f, 3.0f, 0.0f, 1.5f, 1.5f, 0.0f, 0.0f, 0.0f}
            let first = Decide(original, "colors", state)
            let identity = Js.Str(first["family_identity"])
            let service = Service(home)
            if single {
                AssertSameChoice(first, Decide(original, "colors", scaled))
                AssertSameChoice(first, Decide(service, "colors", scaled))
                return
            }

            let q = JsonObject()
            q["type"] = "IndexApply"
            q["family"] = "colors"
            q["options"] = Options()
            q["instructions_vec"] = Js.FromVector([]float32{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f})
            q["batch_size"] = 1
            let questions = JsonObject()
            questions["q"] = Js.Clone(q)
            let request = JsonObject()
            request["questions"] = questions
            request["state"] = Js.FromMatrix([]([]float32){state, scaled})
            let inline = service.Decide(request)["answers"]!!["q"]!!["rows"]!!
            AssertSameChoice(first, inline[0]!!)
            AssertSameChoice(first, inline[1]!!)

            let handle = service.RegisterIndex(Js.FromMatrix([]([]float32){state, scaled}), Js.Parse("[\"a\",\"b\"]"))
            request["state"] = Js.Parse("{\"index_ref\":\"$handle\"}")
            let indexed = service.Decide(request)["answers"]!!["q"]!!["rows"]!!
            AssertSameChoice(first, indexed[0]!!)
            AssertSameChoice(first, indexed[1]!!)
            let lines = List[string](service.StreamIndex(handle, q))
            Assert.Equal(2, lines.Count)
            for line in lines {
                AssertSameChoice(first, Js.Parse(line)!!["rows"]!![0]!!)
                Assert.Equal(identity, Js.Str(Js.Parse(line)!!["rows"]!![0]!!["family_identity"]))
            }

            using let source = CancellationTokenSource()
            using let rows = service.StreamIndex(handle, q, source.Token).GetEnumerator()
            Assert.True(rows.MoveNext())
            source.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> rows.MoveNext())
            Assert.ThrowsAny[OperationCanceledException](() -> service.Decide(request, source.Token))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func LinearSingleDecisionsNormalizeAfterReload() {
        LinearScaleInvariantDecisions(true)
    }

    @Fact
    public func LinearPluralIndexAndStreamDecisionsNormalizeAfterReload() {
        LinearScaleInvariantDecisions(false)
    }

    @Fact
    public func FeatureIndexTagsAreDetachedAcrossDecisionAndStream() {
        let service = Service()
        let tag = VectorTag(service.Profile.Id, service.Revision, "features", 8, []string{"flag", "count"})
        let original = tag.ToJson()
        let rows = JsonArray()
        for i in 0 ... 3 {
            Js.Add(rows, Js.FromVector(Option(i)))
        }
        let input = JsonObject()
        input["vectors"] = Js.Clone(rows)
        input["tag"] = Js.Clone(original)
        let handle = service.RegisterIndex(input, Js.Parse("[\"a\",\"b\",\"c\"]"))
        tag.Fields[0] = "changed"
        input["tag"]!!["fields"]!![0] = "changed"
        let first = service.Index(handle)
        first.Tag!!.Fields[0] = "changed"
        Assert.Equal("flag", service.Index(handle).Tag!!.Fields[0])
        first.Vectors[0][0] = 123.0f
        first.Ids[0] = "changed"
        let again = service.Index(handle)
        Assert.NotEqual(123.0f, again.Vectors[0][0])
        Assert.Equal("a", again.Ids[0])
        let state = JsonObject()
        state["vector"] = Js.FromVector(Option(0))
        state["tag"] = Js.Clone(original)
        let parsed = service.Vector(state)
        parsed.Tag!!.Fields[0] = "changed"
        Assert.Equal("flag", parsed.Tag!!.Fields[0])

        let body = ChoiceBody("linear")
        body["tag"] = Js.Clone(original)
        service.RegisterFamily("features", body)
        let altered = Js.Clone(original)!!.AsObject()
        altered["fields"]!![0] = "changed"
        body["tag"] = altered
        service.RegisterFamily("other", body)
        service.Family("features")!!.Tag.Fields[0] = "changed"
        let question = JsonObject()
        question["type"] = "IndexApply"
        question["family"] = "features"
        question["options"] = Options()
        question["instructions_vec"] = Js.FromVector([]float32{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f})
        let questions = JsonObject()
        questions["q"] = Js.Clone(question)
        let request = JsonObject()
        request["state"] = Js.Parse("{\"index_ref\":\"$handle\"}")
        request["questions"] = questions
        Assert.Equal(3, service.Decide(request)["answers"]!!["q"]!!["rows"]!!.AsArray().Count)
        Assert.NotEmpty(List[string](service.StreamIndex(handle, question)))
        question["family"] = "other"
        questions["q"] = Js.Clone(question)
        Assert.Equal("vector_tag_mismatch", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
        Assert.Equal(
            "vector_tag_mismatch",
            Assert.Throws[ContractError](() -> List[string](service.StreamIndex(handle, question))).Code
        )

        let regressionHead = RegressionHead(
            "ridge",
            false,
            [8]float64,
            0.0,
            nil,
            nil,
            nil,
            nil,
            nil,
            nil,
            nil,
            []string{},
            []float64{-1, 1},
            false
        )
        let goodTag = VectorTag.Parse(original)
        let badTag = VectorTag.Parse(altered)
        service.CommitFamily(RegressionFamily("regression", goodTag, regressionHead, JsonObject()))
        service.CommitFamily(RegressionFamily("regression-other", badTag, regressionHead, JsonObject()))
        goodTag.Fields[0] = "changed"
        question["family"] = "regression"
        questions["q"] = Js.Clone(question)
        Assert.Equal(3, service.Decide(request)["answers"]!!["q"]!!["rows"]!!.AsArray().Count)
        Assert.NotEmpty(List[string](service.StreamIndex(handle, question)))
        question["family"] = "regression-other"
        questions["q"] = Js.Clone(question)
        Assert.Equal("vector_tag_mismatch", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
        Assert.Equal(
            "vector_tag_mismatch",
            Assert.Throws[ContractError](() -> List[string](service.StreamIndex(handle, question))).Code
        )
    }

    @Fact
    public func FeaturesTrainAndServeAcrossFormsAndReload() {
        let home = Fixture.TempDir()
        try {
            let service = Service(home)
            let tag = VectorTag(service.Profile.Id, service.Revision, "features", 8, []string{"flag", "count", "time"})
            let rows = JsonArray()
            let examples = JsonArray()
            let ids = JsonArray()
            let outcomes = JsonArray()
            for i in 0 ... 60 {
                let v = [8]float32
                if i > 0 {
                    v[0] = float32(i % 2)
                    v[1] = float32(1000 + (i % 3) * 100)
                    v[2] = float32(i)
                }
                Js.Add(rows, Js.FromVector(v))
                ids.Add("r$i")
                outcomes.Add(float64(i % 3))
                let example = JsonObject()
                example["state"] = Js.FromVector(v)
                example["label"] = labels[i % 3]
                example["price"] = float64(i % 3)
                Js.Add(examples, example)
            }
            let wrapped = JsonObject()
            wrapped["vectors"] = Js.Clone(rows)
            wrapped["tag"] = tag.ToJson()
            let handle = service.RegisterIndex(wrapped, ids, outcomes)
            let choice = ChoiceBody("linear")
            choice["tag"] = tag.ToJson()
            choice["examples"] = Js.Clone(examples)
            for row in choice["examples"]!!.AsArray() {
                row.AsObject().Remove("price")
            }
            let identity = Js.Str(service.RegisterFamily("linear-features", choice)["identity"])!!
            let otherTag = VectorTag(
                service.Profile.Id,
                service.Revision,
                "features",
                8,
                []string{"count", "flag", "time"}
            )
            choice["tag"] = otherTag.ToJson()
            Assert.NotEqual(identity, Js.Str(service.RegisterFamily("other-schema", choice)["identity"]))
            choice["tag"] = tag.ToJson()
            choice["form"] = "residual"
            choice["cv"] = Js.Parse("{\"folds\":2,\"max_epochs\":1}")
            service.RegisterFamily("residual-features", choice)
            let regression = JsonObject()
            regression["objective"] = "regress"
            regression["tag"] = tag.ToJson()
            regression["examples"] = Js.Clone(examples)
            for row in regression["examples"]!!.AsArray() {
                row.AsObject().Remove("label")
            }
            regression["target"] = "price"
            regression["cv"] = Js.Parse("{\"folds\":2,\"repeats\":1}")
            regression["alphas"] = Js.Parse("[1]")
            service.RegisterFamily("ridge-features", regression)
            regression["form"] = "kernel_ridge"
            regression["gammas"] = Js.Parse("[1]")
            service.RegisterFamily("kernel-features", regression)
            regression.Remove("examples")
            regression["from_store"] = handle
            service.RegisterFamily("index-features", regression)
            let store = InMemoryOutcomeStore(tag)
            for i in 0 ... rows.Count {
                store.Add("r$i", "price", Js.Vector(rows[i])!!, float64(i % 3))
            }
            regression["from_store"] = service.Outcomes.RegisterStore(store)
            service.RegisterFamily("store-features", regression)
            regression["tag"] = otherTag.ToJson()
            Assert.Throws[ContractError](() -> service.RegisterFamily("wrong-store", regression))
            let reloaded = Service(home)
            for name in[]string{
                "linear-features",
                "residual-features",
                "ridge-features",
                "kernel-features",
                "index-features",
                "store-features"
            } {
                let family = reloaded.Family(name)!!
                Assert.True(tag.Equals(family.Tag))
                Assert.Equal(service.Family(name)!!.Identity, family.Identity)
            }
            let question = JsonObject()
            question["type"] = "IndexApply"
            question["family"] = "linear-features"
            question["options"] = Options()
            question["instructions_vec"] = Js.FromVector([]float32{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f})
            question["batch_size"] = 1
            let questions = JsonObject()
            questions["q"] = Js.Clone(question)
            let request = JsonObject()
            request["questions"] = questions
            request["state"] = Js.Clone(wrapped)
            let inline = reloaded.Decide(request)["answers"]!!["q"]!!["rows"]!!
            Assert.Equal(identity, Js.Str(inline[0]!!["family_identity"]))
            request["state"] = Js.Parse("{\"index_ref\":\"$handle\"}")
            let indexed = service.Decide(request)["answers"]!!["q"]!!["rows"]!!
            AssertSameChoice(inline[0]!!, indexed[0]!!)
            let stream = List[string](service.StreamIndex(handle, question))
            AssertSameChoice(inline[0]!!, Js.Parse(stream[0])!!["rows"]!![0]!!)
            let wrongIndex = JsonObject()
            wrongIndex["vectors"] = Js.Clone(rows)
            wrongIndex["tag"] = otherTag.ToJson()
            let wrongHandle = service.RegisterIndex(wrongIndex, ids, outcomes)
            Assert.NotEqual(handle, wrongHandle)
            Assert.Throws[ContractError](() -> List[string](service.StreamIndex(wrongHandle, question)))
            let single = JsonObject()
            single["vector"] = Js.Clone(rows[0])
            single["tag"] = tag.ToJson()
            question["type"] = "Choice"
            questions["q"] = Js.Clone(question)
            request["state"] = single
            let result = reloaded.Decide(request)
            Assert.True(tag.Equals(VectorTag.Parse(result["vector_tag"])))
            AssertSameChoice(inline[0]!!, result["answers"]!!["q"]!!)
            single["vector"] = Js.Clone(rows[1])
            let mixedAnswer = reloaded.Decide(request)["answers"]!!["q"]!!
            let scaled = [8]float32
            let mixed = Js.Vector(rows[1])!!
            for i in 0 ... scaled.Length {
                scaled[i] = mixed[i] * 2.0f
            }
            single["vector"] = Js.FromVector(scaled)
            AssertSameChoice(mixedAnswer, reloaded.Decide(request)["answers"]!!["q"]!!)
            AssertSameChoice(inline[1]!!, mixedAnswer)
            single["vector"] = Js.Clone(rows[0])
            for name in[]string{
                "residual-features",
                "ridge-features",
                "kernel-features",
                "index-features",
                "store-features"
            } {
                question["family"] = name
                question["type"] = if name == "residual-features" {
                    "Choice"
                } else {
                    "Score"
                }
                questions["q"] = Js.Clone(question)
                let before = service.Decide(request)["answers"]!!["q"]!!
                let after = reloaded.Decide(request)["answers"]!!["q"]!!
                Assert.Equal(Js.Str(before["family_identity"]), Js.Str(after["family_identity"]))
                if name == "residual-features" {
                    AssertSameChoice(before, after)
                } else {
                    Assert.Equal(Js.Num(before["score"])!!, Js.Num(after["score"])!!, 8)
                }
            }
            question["family"] = "linear-features"
            questions["q"] = Js.Clone(question)
            request["state"] = Js.Clone(rows[1])
            Assert.Equal("vector_tag", Assert.Throws[ContractError](() -> reloaded.Decide(request)).Code)
            let wrong = VectorTag(service.Profile.Id, service.Revision, "features", 8, []string{"other"})
            single["tag"] = wrong.ToJson()
            request["state"] = single
            Assert.Throws[ContractError](() -> reloaded.Decide(request))
            Assert.Equal("zero_vector", Assert.Throws[ContractError](() -> service.Vector(rows[0])).Code)
            let a = service.Vector(Js.Parse("{\"vector\":[1,1000,0,0,0,0,0,0],\"tag\":" + Js.Write(tag.ToJson()) + "}"))
            let b = VectorMath.Normalize(a.Rows[0])
            Assert.InRange(float64(b[0]), 0.0009, 0.0011)
            Assert.InRange(float64(b[1]), 0.999, 1.001)
            Assert.Equal(
                "invalid_vector",
                Assert.Throws[ContractError](
                    () -> service.Vector(
                        Js.Parse("{\"vector\":[1e-14,0,0,0,0,0,0,0],\"tag\":" + Js.Write(tag.ToJson()) + "}")
                    )
                )
                    .Code
            )
            let geom = JsonObject()
            geom["type"] = "SetMembership"
            geom["members"] = Js.Clone(wrapped)
            questions["q"] = geom
            single["tag"] = tag.ToJson()
            request["state"] = single
            Assert.NotNull(service.Decide(request)["answers"]!!["q"]!!["distance"])
            geom["members"] = Js.Clone(wrongIndex)
            Assert.Throws[ContractError](() -> service.Decide(request))
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public async func ResidualFamilyRegistersDecidesAndPersists() {
        await ChoiceRoundTrip("residual")
    }

    @Fact
    public func RegressionFamilyFromExamplesAndIndex() {
        let random = Random(11)
        let examples = JsonArray()
        let vectors = JsonArray()
        let ids = JsonArray()
        let outcomes = JsonArray()
        for n in 0 ... 40 {
            let v = Noisy(n % 3, random)
            let e = JsonObject()
            e["state"] = Js.FromVector(v)
            e["price"] = float64(n % 3) * 10.0
            examples.Add(e)
            vectors.Add(Js.FromVector(v))
            ids.Add("r$n")
            outcomes.Add(float64(n % 3) * 10.0)
        }
        let service = Service()
        let body = JsonObject()
        body["objective"] = "regress"
        body["examples"] = examples
        body["target"] = "price"
        let report = service.RegisterFamily("price", body)
        Assert.Equal("examples", Js.Str(Js.Get(Js.Obj(report["source"])!!, "kind")))
        let answer = Decide(service, "price", Option(2), "Score")
        Assert.InRange(Js.Num(answer["score"])!!, 15.0, 25.0)
        Assert.Equal("family_head", Js.Str(answer["source"]))

        let handle = service.RegisterIndex(vectors, ids, outcomes)
        let fromIndex = JsonObject()
        fromIndex["objective"] = "regress"
        fromIndex["from_store"] = handle
        let indexReport = service.RegisterFamily("price-index", fromIndex)
        Assert.Equal("index", Js.Str(Js.Get(Js.Obj(indexReport["source"])!!, "kind")))
        Assert.InRange(Js.Num(Decide(service, "price-index", Option(0), "Score")["score"])!!, -5.0, 5.0)
    }

    @Fact
    public func RegistrationValidatesBodies() {
        let service = Service()
        let missing = Assert.Throws[ContractError](() -> service.RegisterFamily("x", JsonObject()))
        Assert.Equal("family_fields", missing.Code)
        let badForm = ChoiceBody("linear")
        badForm["form"] = "tree"
        Assert.Equal("family_form", Assert.Throws[ContractError](() -> service.RegisterFamily("x", badForm)).Code)
        let unknown = ChoiceBody("linear")
        unknown["examples"]!![0]!!["label"] = "purple"
        Assert.Equal("family_examples", Assert.Throws[ContractError](() -> service.RegisterFamily("x", unknown)).Code)
        let badCv = ChoiceBody("residual")
        badCv["cv"] = Js.Parse("{\"folds\": 1}")
        Assert.Equal("family_cv", Assert.Throws[ContractError](() -> service.RegisterFamily("x", badCv)).Code)
        let both = JsonObject()
        both["objective"] = "regress"
        Assert.Equal("family_examples", Assert.Throws[ContractError](() -> service.RegisterFamily("x", both)).Code)
        let store = JsonObject()
        store["objective"] = "regress"
        store["from_store"] = "missing"
        let notFound = Assert.Throws[ContractError](() -> service.RegisterFamily("x", store))
        Assert.Equal(404, notFound.Status)
        Assert.Null(service.Family("x"))
    }
}
