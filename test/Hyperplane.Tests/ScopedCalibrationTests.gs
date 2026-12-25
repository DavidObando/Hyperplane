package Hyperplane.Tests

import Hyperplane
import Hyperplane.Server
import System
import System.Collections.Generic
import System.IO
import System.Text.Json.Nodes
import System.Threading
import Xunit

public class ScopedCalibrationTests {
    @Fact
    public func TypedDecisionUsesTheCurrentScopedCalibration() {
        let service = DecisionService(embedder: DeterministicEmbedder(2))
        service.CommitFamily(Family(service))
        let handle = service.RegisterQuestion(Question())
        let state = []float32{1, 0}
        let before = service.DecideVector(state, handle)
        Assert.Null(before.CalibrationMethod)
        service.RegisterScopedCalibration("binary", Body("platt"))
        let typed = service.DecideVector(state, handle)
        let wire = service.Decide(state, handle)["answers"]!!["q"]!!
        Assert.Equal("platt", typed.CalibrationMethod)
        Assert.Equal(Js.Str(wire["scorer_identity"]), typed.ScorerIdentity)
        Assert.Equal(Js.Num(wire["probabilities"]!!["a"])!!, typed.Probabilities[0])
        Assert.Equal(Js.Bool(wire["calibrated"])!!, typed.Calibrated)
        Assert.True(service.DecideVector(state, handle, 1.0).Abstained)
        service.DeleteCalibration("binary")
        Assert.Equal(before.ScorerIdentity, service.DecideVector(state, handle).ScorerIdentity)
    }

    @Fact
    public func IncompleteReaderScopedCalibrationDoesNotSurviveRestart() {
        let home = Path.Combine(
            Directory.GetCurrentDirectory(),
            "incomplete-reader-calibration-" + Guid.NewGuid().ToString("N")
        )
        try {
            let identity = ReaderIdentity("digest", "last", 8, nil, "cpu", 2048, 2048, "truncate", "", true)
            let service = DecisionService(HeadBundle.Heuristic(8), IdentifiedReader(identity), home)
            let question = JsonObject()
            question["family"] = "binary"
            question["type"] = "Choice"
            question["instructions_vec"] = Js.FromVector([]float32{1, 0, 0, 0, 0, 0, 0, 0})
            let options = JsonArray()
            let first = JsonObject()
            first["label"] = "a"
            first["vector"] = Js.FromVector([]float32{1, 0, 0, 0, 0, 0, 0, 0})
            Js.Add(options, first)
            let second = JsonObject()
            second["label"] = "b"
            second["vector"] = Js.FromVector([]float32{0, 1, 0, 0, 0, 0, 0, 0})
            Js.Add(options, second)
            question["options"] = options
            let texts = JsonArray()
            let targets = JsonArray()
            for i in 0 ... 200 {
                Js.Add(texts, JsonValue.Create("state-$i"))
                Js.Add(targets, JsonValue.Create(i % 2))
            }
            let states = JsonObject()
            states["texts"] = texts
            let body = JsonObject()
            body["question"] = question
            body["method"] = "none"
            body["states"] = states
            body["targets"] = targets
            let report = service.RegisterScopedCalibration("binary", body)
            Assert.True(Js.Bool(report["installed"])!!)
            Assert.NotNull(service.ScopedCalibrationReport("binary"))

            let reopened = DecisionService(HeadBundle.Heuristic(8), IdentifiedReader(identity), home)
            Assert.Null(reopened.ScopedCalibrationReport("binary"))
        } finally {
            if Directory.Exists(home) {
                Directory.Delete(home, true)
            }
        }
    }

    @Fact
    public func DiagnosticsReportActualCalibrationApplicability() {
        let events = List[DecisionDiagnostic]()
        let service = DecisionService(
            HeadBundle.Heuristic(2),
            DeterministicEmbedder(2),
            diagnostics: e -> events.Add(e)
        )
        service.CommitFamily(Family(service))
        Answer(service, Question(), Js.Parse("[1,0]"))
        Assert.Equal("inactive", events.FindLast(e -> e.Kind == "calibration")!!.Status)
        service.RegisterScopedCalibration("binary", Body("platt"))
        Assert.Equal("installed", events.FindLast(e -> e.Kind == "calibration_change")!!.Status)
        let answer = Answer(service, Question(), Js.Parse("[1,0]"))
        let active = events.FindLast(e -> e.Kind == "calibration")!!
        Assert.Equal("active", active.Status)
        Assert.Equal(Js.Str(answer["scorer_identity"]), active.ScorerIdentity)
        let changed = Question()
        changed["instructions_vec"] = Js.Parse("[0,1]")
        Answer(service, changed, Js.Parse("[1,0]"))
        Assert.Equal("inactive", events.FindLast(e -> e.Kind == "calibration")!!.Status)
    }

    private func Question() JsonObject -> Js.Parse(
        "{\"family\":\"binary\",\"type\":\"Choice\",\"instructions_vec\":[1,0],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}"
    )!!.AsObject()

    private func Body(method string) JsonObject {
        let body = JsonObject()
        body["question"] = Question()
        body["method"] = method
        let states = JsonArray()
        let targets = JsonArray()
        for i in 0 ... 240 {
            let angle = float64(i) * 0.173
            let x = Math.Cos(angle)
            let y = Math.Sin(angle)
            Js.Add(states, Js.FromVector([]float32{float32(x), float32(y)}))
            let label = if y > x {
                1
            } else {
                0
            }
            Js.Add(
                targets,
                JsonValue.Create(
                    if i % 4 == 0 {
                        1 - label
                    } else {
                        label
                    }
                )
            )
        }
        body["states"] = states
        body["targets"] = targets
        body["target_accuracy"] = 0.0
        let held = JsonArray()
        let truth = JsonArray()
        for i in 0 ... 24 {
            let angle = Math.PI * 0.013 + float64(i) * 0.271
            Js.Add(held, Js.FromVector([]float32{float32(Math.Cos(angle)), float32(Math.Sin(angle))}))
            Js.Add(truth, JsonValue.Create(i % 2))
        }
        body["report_states"] = held
        body["report_targets"] = truth
        body["calibration_minimum_report_rows"] = 24
        body["calibration_error_bar"] = 1.0
        return body
    }

    private func Family(service DecisionService, scale float64 = 1.0) LinearChoiceFamily {
        return LinearChoiceFamily(
            "binary",
            service.TextTag,
            []string{"a", "b"},
            [][]float32{[]float32{1, 0}, []float32{0, 1}},
            [][]float64{[]float64{scale, 0}, []float64{0, scale}},
            []float64{0, 0},
            1.0,
            false,
            JsonObject()
        )
    }

    private func Answer(service DecisionService, q JsonObject, state JsonNode?) JsonNode {
        let questions = JsonObject()
        questions["q"] = Js.Clone(q)
        let request = JsonObject()
        request["state"] = Js.Clone(state)
        request["questions"] = questions
        return service.Decide(request)["answers"]!!["q"]!!
    }

    @Fact
    public func PlattIsBoundPersistedAndServedAcrossChoiceAndStreams() {
        let home = Fixture.TempDir()
        try {
            let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), home)
            service.CommitFamily(Family(service))
            let question = Question()
            let state = Js.Parse("[1,0]")
            let baseline = Answer(service, question, state)
            let body = Body("platt")
            using let server = HyperplaneServer(service)
            let response = server.Handle(
                ServerRequest("PUT", "/calibrations/binary", Js.Write(body)).With("Host", "localhost")
            )
            Assert.Equal(200, response.Status)
            let report = Js.Parse(response.Body)!!
            Assert.True(Js.Bool(report["installed"])!!)
            Assert.True(Js.Bool(report["calibrated"])!!)
            Assert.Equal(1.0, Js.Num(report["coverage"])!!, 9)
            let fetched = server.Handle(ServerRequest("GET", "/calibrations/binary").With("Host", "localhost"))
            Assert.Equal(200, fetched.Status)
            Assert.Equal("platt", Js.Str(Js.Parse(fetched.Body)!!["method"]))
            let answer = Answer(service, question, state)
            Assert.Equal("platt", Js.Str(answer["calibration_method"]))
            let strictQuestion = Js.Clone(question)!!.AsObject()
            strictQuestion["require_family_scorer"] = true
            let strictAnswer = Answer(service, strictQuestion, state)
            Assert.Equal("family", Js.Str(strictAnswer["scorer_type"]))
            Assert.Equal(Js.Str(answer["scorer_identity"]), Js.Str(strictAnswer["scorer_identity"]))
            Assert.Equal("platt", Js.Str(strictAnswer["calibration_method"]))
            Assert.True(Js.Bool(answer["calibrated"])!!)
            Assert.NotEqual(Js.Num(baseline["probabilities"]!!["a"]), Js.Num(answer["probabilities"]!!["a"]))
            Assert.Equal(Js.Num(baseline["probabilities"]!!["none"])!!, Js.Num(answer["probabilities"]!!["none"])!!, 12)
            let reopened = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), home)
            let reloaded = Answer(reopened, question, state)
            Assert.Equal("platt", Js.Str(reloaded["calibration_method"]))
            Assert.Equal(Js.Num(answer["probabilities"]!!["a"])!!, Js.Num(reloaded["probabilities"]!!["a"])!!, 12)
            Assert.Equal(Js.Str(answer["scorer_identity"]), Js.Str(reloaded["scorer_identity"]))
            let reference = reopened.RegisterQuestion(question)
            let byReference = JsonObject()
            byReference["question_ref"] = reference
            byReference["require_family_scorer"] = true
            Assert.Equal("platt", Js.Str(Answer(reopened, byReference, state)["calibration_method"]))

            let index = reopened.RegisterIndex(Js.Parse("[[1,0],[0,1]]"), Js.Parse("[\"x\",\"y\"]"))
            let streamQuestion = Question()
            streamQuestion["type"] = "IndexApply"
            let first = Js.Parse(List[string](reopened.StreamIndex(index, streamQuestion))[0])!!["rows"]!![0]!!
            Assert.Equal("platt", Js.Str(first["calibration_method"]))
            Assert.Equal(Js.Num(answer["probabilities"]!!["a"])!!, Js.Num(first["probabilities"]!!["a"])!!, 12)
            streamQuestion["threshold"] = 1.0
            let overridden = Js.Parse(List[string](reopened.StreamIndex(index, streamQuestion))[0])!!["rows"]!![0]!!
            Assert.Equal("none", Js.Str(overridden["answer"]))
            let invalidReference = JsonObject()
            invalidReference["question_ref"] = reference
            invalidReference["family"] = "other"
            Assert.Equal(
                "prewarm_override",
                Assert.Throws[ContractError](() -> List[string](reopened.StreamIndex(index, invalidReference))).Code
            )
            invalidReference.Remove("family")
            invalidReference["type"] = "IndexApply"
            let referenced = Js.Parse(List[string](reopened.StreamIndex(index, invalidReference))[0])!!["rows"]!![0]!!
            Assert.Equal("platt", Js.Str(referenced["calibration_method"]))

            let changed = Question()
            changed["instructions_vec"] = Js.Parse("[0,1]")
            Assert.Null(Answer(reopened, changed, state)["calibration_method"])
            let reordered = Question()
            let options = reordered["options"]!!.AsArray()
            let a = Js.Clone(options[0])
            options[0] = Js.Clone(options[1])
            options[1] = a
            Assert.Null(Answer(reopened, reordered, state)["calibration_method"])
            let noul = Question()
            noul["type"] = "Noul"
            Assert.Null(Answer(reopened, noul, state)["calibration_method"])
            let translatedNoul = Question()
            translatedNoul["calibration_purpose"] = "noul"
            Assert.Null(Answer(reopened, translatedNoul, state)["calibration_method"])
            reopened.CommitFamily(Family(reopened, 2.0))
            Assert.Null(Answer(reopened, question, state)["calibration_method"])
            Assert.Null(reopened.ScopedCalibrationReport("binary"))
            Assert.Null(
                Answer(DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), home), question, state)[
                    "calibration_method"
                ]
            )
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func TemperatureThresholdUnattainableAndCancellationAreSafe() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        service.CommitFamily(Family(service))
        let body = Body("temperature")
        let report = service.RegisterScopedCalibration("binary", body)
        Assert.True(Js.Bool(report["installed"])!!)
        Assert.Equal("temperature", Js.Str(Answer(service, Question(), Js.Parse("[1,0]"))["calibration_method"]))
        body["method"] = "none"
        body["target_accuracy"] = 1.0
        for i in 0 ... body["targets"]!!.AsArray().Count {
            body["targets"]!![i] = 2
        }
        let unattainable = service.RegisterScopedCalibration("binary", body)
        Assert.False(Js.Bool(unattainable["attainable"])!!)
        Assert.False(Js.Bool(unattainable["installed"])!!)
        Assert.Equal("temperature", Js.Str(Answer(service, Question(), Js.Parse("[1,0]"))["calibration_method"]))
        Assert.ThrowsAny[OperationCanceledException](
            () -> service.RegisterScopedCalibration("binary", Body("platt"), CancellationToken(true))
        )
        Assert.Equal("temperature", Js.Str(Answer(service, Question(), Js.Parse("[1,0]"))["calibration_method"]))
        let overlap = Body("none")
        let repeated = JsonArray()
        Js.Add(repeated, Js.Clone(overlap["states"]!![0]))
        Js.Add(repeated, Js.Clone(overlap["states"]!![1]))
        overlap["report_states"] = repeated
        overlap["report_targets"] = Js.Parse("[0,1]")
        Assert.Equal(
            "calibration_report",
            Assert.Throws[ContractError](() -> service.RegisterScopedCalibration("binary", overlap)).Code
        )
        service.DeleteCalibration("binary")
        Assert.Null(Answer(service, Question(), Js.Parse("[1,0]"))["calibration_method"])
    }

    @Fact
    public func InvalidCalibrationInputsAreRejected() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        service.CommitFamily(Family(service))
        let body = Body("temperature")
        for i in 0 ... body["targets"]!!.AsArray().Count {
            body["targets"]!![i] = 0
        }
        Assert.Equal(
            "calibration_labels",
            Assert.Throws[ContractError](() -> service.RegisterScopedCalibration("binary", body)).Code
        )
        body["method"] = "platt"
        Assert.Equal(
            "calibration_labels",
            Assert.Throws[ContractError](() -> service.RegisterScopedCalibration("binary", body)).Code
        )
        body["method"] = 2
        Assert.Equal(
            "calibration_method",
            Assert.Throws[ContractError](() -> service.RegisterScopedCalibration("binary", body)).Code
        )
        body["method"] = "none"
        body["question"]!!["type"] = "Noul"
        Assert.Equal(
            "calibration_question",
            Assert.Throws[ContractError](() -> service.RegisterScopedCalibration("binary", body)).Code
        )
        Assert.Null(Answer(service, Question(), Js.Parse("[1,0]"))["calibration_method"])
    }

    @Fact
    public func ScopedCalibrationRejectsUnknownFieldsAndCountsDistinctNormalizedStates() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let unknown = Body("none")
        unknown["weights"] = Js.Parse("[1]")
        let unknownError = Assert.Throws[ContractError](() -> service.RegisterScopedCalibration("binary", unknown))
        Assert.Equal("calibration_field", unknownError.Code)
        Assert.Contains("weights", unknownError.Message)

        let repeated = Body("none")
        repeated.Remove("target_accuracy")
        repeated.Remove("report_states")
        repeated.Remove("report_targets")
        let states = JsonArray()
        let targets = JsonArray()
        for i in 0 ... 150 {
            let x = float32(i + 1)
            let state = Js.FromVector([]float32{x, 1.0F})
            Js.Add(states, state)
            Js.Add(
                states,
                if i < 75 {
                    Js.Clone(state)
                } else {
                    Js.FromVector([]float32{x * 2.0F, 2.0F})
                }
            )
            Js.Add(targets, JsonValue.Create(0))
            Js.Add(targets, JsonValue.Create(0))
        }
        repeated["states"] = states
        repeated["targets"] = targets
        Assert.Equal(
            "calibration_size",
            Assert.Throws[ContractError](() -> service.RegisterScopedCalibration("binary", repeated)).Code
        )

        let enough = Body("none")
        enough.Remove("target_accuracy")
        enough.Remove("report_states")
        enough.Remove("report_targets")
        let report = service.RegisterScopedCalibration("binary", enough)
        Assert.True(Js.Bool(report["installed"])!!)
        Assert.Equal(240, Js.Int(report["fit_rows"]))
        Assert.True(Js.Int(report["distinct_fit_states"])!!>= 200)
    }

    @Fact
    public func SignedZeroVariantsDoNotInflateScopedCalibrationStateMinimum() {
        let service = DecisionService(HeadBundle.Heuristic(64), DeterministicEmbedder(64))
        let question = JsonObject()
        question["family"] = "binary"
        question["type"] = "Choice"
        let instruction = [64]float32
        instruction[0] = 1.0F
        question["instructions_vec"] = Js.FromVector(instruction)
        let options = JsonArray()
        let first = JsonObject()
        first["label"] = "a"
        first["vector"] = Js.FromVector(instruction)
        Js.Add(options, first)
        let second = JsonObject()
        second["label"] = "b"
        let secondVector = [64]float32
        secondVector[1] = 1.0F
        second["vector"] = Js.FromVector(secondVector)
        Js.Add(options, second)
        question["options"] = options

        let states = JsonArray()
        let targets = JsonArray()
        for i in 0 ... 256 {
            let state = [64]float32
            state[0] = 1.0F
            var bitValue = 1
            for bit in 0 ... 8 {
                state[bit + 1] = if i / bitValue % 2 == 1 {
                    BitConverter.Int32BitsToSingle(int32.MinValue)
                } else {
                    0.0F
                }
                bitValue *= 2
            }
            Js.Add(states, Js.FromVector(state))
            Js.Add(targets, JsonValue.Create(0))
        }
        let body = JsonObject()
        body["question"] = question
        body["method"] = "none"
        body["states"] = states
        body["targets"] = targets
        Assert.Equal(
            "calibration_size",
            Assert.Throws[ContractError](() -> service.RegisterScopedCalibration("binary", body)).Code
        )
    }

    @Fact
    public func ReplacementDuringFittingDoesNotPublishStaleCalibration() {
        let reader = BlockingEmbedder()
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        service.CommitFamily(Family(service))
        let body = Body("none")
        body.Remove("target_accuracy")
        body.Remove("report_states")
        body.Remove("report_targets")
        let texts = JsonArray()
        for i in 0 ... 240 {
            Js.Add(
                texts,
                JsonValue.Create(
                    if i == 0 {
                        "block"
                    } else {
                        "item $i"
                    }
                )
            )
        }
        let states = JsonObject()
        states["texts"] = texts
        body["states"] = states
        let pending = TestWorker.Run(() -> service.RegisterScopedCalibration("binary", body))
        try {
            Assert.True(reader.Started.Wait(TimeSpan.FromSeconds(5)))
            service.CommitFamily(Family(service, 2.0))
        } finally {
            reader.Resume.Set()
        }
        let error = Assert.Throws[ContractError](() -> pending.GetAwaiter().GetResult())
        Assert.Equal("calibration_family_changed", error.Code)
        Assert.Null(Answer(service, Question(), Js.Parse("[1,0]"))["calibration_method"])
    }

    @Fact
    public func CancellationDuringEmbeddingDoesNotPublish() {
        let reader = BlockingEmbedder()
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        service.CommitFamily(Family(service))
        let body = Body("none")
        body.Remove("target_accuracy")
        body.Remove("report_states")
        body.Remove("report_targets")
        let texts = JsonArray()
        for i in 0 ... 240 {
            Js.Add(
                texts,
                JsonValue.Create(
                    if i == 0 {
                        "block"
                    } else {
                        "item $i"
                    }
                )
            )
        }
        let states = JsonObject()
        states["texts"] = texts
        body["states"] = states
        using let cancel = CancellationTokenSource()
        let pending = TestWorker.Run(() -> service.RegisterScopedCalibration("binary", body, cancel.Token))
        try {
            Assert.True(reader.Started.Wait(TimeSpan.FromSeconds(5)))
            cancel.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> pending.GetAwaiter().GetResult())
            Assert.Null(Answer(service, Question(), Js.Parse("[1,0]"))["calibration_method"])
        } finally {
            reader.Resume.Set()
        }
    }

    @Fact
    public func ScopedPersistenceRollsBackAndRejectsInvalidReport() {
        let home = Fixture.TempDir()
        try {
            let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), home)
            service.CommitFamily(Family(service))
            service.RegisterScopedCalibration("binary", Body("platt"))
            let path = Path.Combine(home, "registry", "calibrations.json")
            File.Move(path, path + ".saved")
            Directory.CreateDirectory(path)
            Assert.ThrowsAny[IOException](() -> service.RegisterScopedCalibration("binary", Body("temperature")))
            Assert.Equal("platt", Js.Str(Answer(service, Question(), Js.Parse("[1,0]"))["calibration_method"]))
            Directory.Delete(path)
            let saved = Js.Parse(File.ReadAllText(path + ".saved"))!!.AsObject()
            let records = saved["scoped"]!!.AsObject()
            for entry in records {
                entry.Value["report"]!!["report_rows"] = 0
            }
            File.WriteAllText(path, Js.Write(saved))
            let reopened = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), home)
            Assert.Null(Answer(reopened, Question(), Js.Parse("[1,0]"))["calibration_method"])
            Assert.Single(Directory.GetFiles(Path.Combine(home, "registry"), "*.invalid"))

            // Legacy Platt records without center/centered_intercept still load cleanly,
            // while inconsistent centering parameters are quarantined.
            let legacy = Js.Parse(File.ReadAllText(path + ".saved"))!!.AsObject()
            for entry in legacy["scoped"]!!.AsObject() {
                let rec = entry.Value.AsObject()
                rec.Remove("center")
                rec.Remove("centered_intercept")
            }
            File.WriteAllText(path, Js.Write(legacy))
            let legacyReopened = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), home)
            Assert.Equal("platt", Js.Str(Answer(legacyReopened, Question(), Js.Parse("[1,0]"))["calibration_method"]))

            let tampered = Js.Parse(File.ReadAllText(path + ".saved"))!!.AsObject()
            for entry in tampered["scoped"]!!.AsObject() {
                let rec = entry.Value.AsObject()
                rec["center"] = 0.0
                rec["centered_intercept"] = 42.0
            }
            File.WriteAllText(path, Js.Write(tampered))
            let tamperedReopened = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), home)
            Assert.Null(Answer(tamperedReopened, Question(), Js.Parse("[1,0]"))["calibration_method"])
            Assert.Equal(2, Directory.GetFiles(Path.Combine(home, "registry"), "*.invalid").Length)
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func GenericCalibrationRejectsChangedHeadScorerAndInputTag() {
        let home = Fixture.TempDir()
        try {
            let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), home)
            let body = Body("none")
            body.Remove("report_states")
            body.Remove("report_targets")
            let taggedStates = JsonObject()
            taggedStates["vectors"] = Js.Clone(body["states"])
            let tag = VectorTag(service.Profile.Id, service.Revision, "features", 2)
            taggedStates["tag"] = tag.ToJson()
            body["states"] = taggedStates
            let report = service.RegisterScopedCalibration("binary", body)
            Assert.False(Js.Bool(report["calibrated"])!!)
            let tagged = JsonObject()
            tagged["vector"] = Js.Parse("[1,0]")
            tagged["tag"] = tag.ToJson()
            Assert.Equal("none", Js.Str(Answer(service, Question(), tagged)["calibration_method"]))
            Assert.Null(Answer(service, Question(), Js.Parse("[1,0]"))["calibration_method"])
            let original = HeadBundle.Heuristic(2)
            let changed = HeadBundle(
                nil,
                original.Head,
                original.ChoiceTemperature * 2.0,
                original.BaselineTemperature,
                original.BaselineNoneLogit,
                true
            )
            let changedHead = DecisionService(changed, DeterministicEmbedder(2), home)
            Assert.Null(Answer(changedHead, Question(), tagged)["calibration_method"])
            service.CommitFamily(Family(service))
            Assert.Null(Answer(service, Question(), Js.Parse("[1,0]"))["calibration_method"])
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func LegacyUnboundTemperatureIsIgnoredUnlessExplicitlyEnabled() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let before = Answer(service, Question(), Js.Parse("[1,0]"))
        service.SetCalibration("binary", "Choice", 4.0)
        let after = Answer(service, Question(), Js.Parse("[1,0]"))
        Assert.Equal(Js.Num(before["probabilities"]!!["a"])!!, Js.Num(after["probabilities"]!!["a"])!!, 12)
        let legacy = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2), allowUnboundCalibration: true)
        legacy.SetCalibration("binary", "Choice", 4.0)
        let optedIn = Answer(legacy, Question(), Js.Parse("[1,0]"))
        Assert.NotEqual(Js.Num(before["probabilities"]!!["a"]), Js.Num(optedIn["probabilities"]!!["a"]))
        Assert.Equal("unbound legacy temperature", Js.Str(optedIn["calibration_warning"]))
    }

    @Fact
    public func TextAndVectorInputsRemainDistinctAcrossIndexes() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let body = Body("none")
        body.Remove("target_accuracy")
        body.Remove("report_states")
        body.Remove("report_targets")
        let texts = JsonArray()
        for i in 0 ... 240 {
            Js.Add(texts, JsonValue.Create("item $i"))
        }

        let states = JsonObject()
        states["texts"] = texts
        body["states"] = states
        service.RegisterScopedCalibration("binary", body)
        Assert.Equal("none", Js.Str(Answer(service, Question(), JsonValue.Create("item 0"))["calibration_method"]))
        let vector = service.Vector(JsonValue.Create("item 0")).Rows[0]
        Assert.Null(Answer(service, Question(), Js.FromVector(vector))["calibration_method"])
        let textIndex = service.RegisterIndex(Js.Parse("{\"texts\":[\"item 0\"]}"), Js.Parse("[\"x\"]"))
        let vectorIndex = service.RegisterIndex(Js.FromMatrix([][]float32{vector}), Js.Parse("[\"x\"]"))
        Assert.NotEqual(textIndex, vectorIndex)
        let stream = Question()
        stream["type"] = "IndexApply"
        let fromText = Js.Parse(List[string](service.StreamIndex(textIndex, stream))[0])!!["rows"]!![0]!!
        let fromVector = Js.Parse(List[string](service.StreamIndex(vectorIndex, stream))[0])!!["rows"]!![0]!!
        Assert.Equal("none", Js.Str(fromText["calibration_method"]))
        Assert.Null(fromVector["calibration_method"])
    }

    @Fact
    public func IdenticalVectorsWithDifferentOptionDescriptionsDoNotShareCalibration() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let body = Body("none")
        body.Remove("target_accuracy")
        body.Remove("report_states")
        body.Remove("report_targets")
        body["question"]!!["options"]!![0]!!["text"] = "first meaning"
        body["question"]!!["instructions"] = "original instruction"
        service.RegisterScopedCalibration("binary", body)
        let same = Js.Clone(body["question"])!!.AsObject()
        Assert.Equal("none", Js.Str(Answer(service, same, Js.Parse("[1,0]"))["calibration_method"]))
        let reference = service.RegisterQuestion(same)
        let byReference = JsonObject()
        byReference["question_ref"] = reference
        Assert.Equal("none", Js.Str(Answer(service, byReference, Js.Parse("[1,0]"))["calibration_method"]))
        same["options"]!![0]!!["text"] = "different meaning"
        Assert.Null(Answer(service, same, Js.Parse("[1,0]"))["calibration_method"])
        same["options"]!![0]!!["text"] = "first meaning"
        same["instructions"] = "different instruction"
        Assert.Null(Answer(service, same, Js.Parse("[1,0]"))["calibration_method"])
    }

    @Fact
    public func NormalizedQuestionsRetainTextSemanticsWithoutReembedding() {
        let reader = CountingReader()
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        let body = Body("none")
        body.Remove("target_accuracy")
        body.Remove("report_states")
        body.Remove("report_targets")
        let question = Js.Parse(
            "{\"type\":\"Choice\",\"family\":\"binary\",\"instructions_vec\":{\"text\":\"instruction\"},\"options\":[\"a\",\"b\"]}"
        )!!.AsObject()
        body["question"] = Js.Clone(question)
        service.RegisterScopedCalibration("binary", body)
        Assert.Equal(1, reader.SyncCalls)
        let reference = service.RegisterQuestion(question)
        Assert.Equal(2, reader.SyncCalls)
        let definition = service.Question(reference)!!.Definition
        Assert.Equal("instruction", Js.Str(definition["instructions"]))
        Assert.Equal(reference, service.RegisterQuestion(definition))
        Assert.Equal(2, reader.SyncCalls)
        let byReference = JsonObject()
        byReference["question_ref"] = reference
        Assert.Equal("none", Js.Str(Answer(service, byReference, Js.Parse("[1,0]"))["calibration_method"]))
        Assert.Equal("none", Js.Str(Answer(service, definition, Js.Parse("[1,0]"))["calibration_method"]))
        let index = service.RegisterIndex(Js.Parse("[[1,0]]"), Js.Parse("[\"x\"]"))
        byReference["type"] = "IndexApply"
        let row = Js.Parse(List[string](service.StreamIndex(index, byReference))[0])!!["rows"]!![0]!!
        Assert.Equal("none", Js.Str(row["calibration_method"]))
        Assert.Equal(2, reader.SyncCalls)
        definition["instructions"] = "different instruction"
        Assert.Null(Answer(service, definition, Js.Parse("[1,0]"))["calibration_method"])
        Assert.Equal(2, reader.SyncCalls)
        Assert.Equal("none", Js.Str(Answer(service, question, Js.Parse("[1,0]"))["calibration_method"]))
        Assert.Equal("none", Js.Str(Answer(service, question, Js.Parse("[1,0]"))["calibration_method"]))
        Assert.Equal(4, reader.SyncCalls)
        let vectors = [][]float32{
            Js.Vector(definition["options"]!![0]!!["vector"])!!,
            Js.Vector(definition["options"]!![1]!!["vector"])!!
        }
        service.CommitFamily(
            LinearChoiceFamily(
                "binary",
                service.TextTag,
                []string{"a", "b"},
                vectors,
                [][]float64{[]float64{1, 0}, []float64{0, 1}},
                []float64{0, 0},
                1.0,
                false,
                JsonObject()
            )
        )
        Assert.Equal(4, reader.SyncCalls)
    }

    @Fact
    public func OptionVectorTakesPrecedenceOverDescriptiveText() {
        let reader = CountingReader()
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        let question = Question()
        question["options"]!![0]!!["text"] = "description"
        let withText = Answer(service, question, Js.Parse("[1,0]"))
        Assert.Equal(0, reader.SyncCalls)
        question["options"]!![0]!!.AsObject().Remove("text")
        let withoutText = Answer(service, question, Js.Parse("[1,0]"))
        Assert.Equal(Js.Num(withoutText["probabilities"]!!["a"])!!, Js.Num(withText["probabilities"]!!["a"])!!, 12)
        Assert.Equal(0, reader.SyncCalls)
        question["options"]!![0]!!["text"] = "description"
        question["options"]!![0]!!["vector"] = Js.Parse("[0,0]")
        Assert.Equal(
            "zero_vector",
            Assert.Throws[ContractError](() -> Answer(service, question, Js.Parse("[1,0]"))).Code
        )
        question["options"]!![0]!!["vector"] = Js.Parse("[1,0]")
        question["options"]!![0]!!["revision"] = "incompatible"
        Assert.Equal(
            "embedder_revision",
            Assert.Throws[ContractError](() -> Answer(service, question, Js.Parse("[1,0]"))).Code
        )
        Assert.Equal(0, reader.SyncCalls)
    }

    @Fact
    public func DecisionsApiUsesScopedChoiceAndReportsAbstention() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let external = Js.Parse(
            "{\"type\":\"choice\",\"family\":\"binary\",\"instructions\":\"classify\",\"criteria\":{\"a\":\"first option\",\"b\":\"second option\"}}"
        )!!.AsObject()
        let (native, mapping) = DecisionsApi.TranslateQuestion(external)
        for item in native["options"]!!.AsArray() {
            let option = item.AsObject()
            option["vector"] = Js.FromVector(service.Vector(option["text"]).Rows[0])
        }
        let body = Body("none")
        body["question"] = native
        body.Remove("target_accuracy")
        body.Remove("report_states")
        body.Remove("report_targets")
        service.RegisterScopedCalibration("binary", body)
        external["threshold"] = 1.0
        let request = JsonObject()
        request["model"] = service.Profile.Id
        request["state"] = Js.Parse("{\"vector\":[1,0]}")
        let questions = JsonObject()
        questions["q"] = external
        request["questions"] = questions
        let answer = DecisionsApi.Decide(service, request)["answers"]!!["q"]!!
        Assert.Equal("none", Js.Str(answer["hyperplane"]!!["calibration_method"]))
        Assert.True(Js.Bool(answer["hyperplane"]!!["abstained"])!!)
        Assert.True(Js.IsNull(answer["choice"]))
        using let server = HyperplaneServer(service)
        let response = server.Handle(
            ServerRequest("POST", "/api/alpha/decisions", Js.Write(request)).With("Host", "localhost")
        )
        Assert.Equal(200, response.Status)
        Assert.Equal(
            "none",
            Js.Str(Js.Parse(response.Body)!!["answers"]!!["q"]!!["hyperplane"]!!["calibration_method"])
        )
    }

    @RealHeadFact
    public func RealHeadSupportsScopedPlattWhenAssetsAvailable() {
        let directory = Environment.GetEnvironmentVariable("HYPERPLANE_VENN1_DIR")
        let bundle = HeadBundle.Load(directory!!)
        let service = DecisionService(bundle, profile: Venn1.Profile)
        let vectors = [8][]float32
        for i in 0 ... vectors.Length {
            vectors[i] = [768]float32
            vectors[i][i] = 1.0f
        }
        let options = JsonArray()
        for i in 0 ... 2 {
            let option = JsonObject()
            option["label"] = if i == 0 {
                "a"
            } else {
                "b"
            }
            option["vector"] = Js.FromVector(vectors[i])
            Js.Add(options, option)
        }
        let question = JsonObject()
        question["family"] = "real"
        question["instructions_vec"] = Js.FromVector(vectors[0])
        question["options"] = options
        let states = JsonArray()
        let targets = JsonArray()
        for i in 0 ... 200 {
            let state = [768]float32
            state[i % 8] = 1.0F
            state[i + 8] = 0.001F
            Js.Add(states, Js.FromVector(state))
            Js.Add(states, Js.FromVector(state))
            Js.Add(targets, JsonValue.Create(0))
            Js.Add(targets, JsonValue.Create(1))
        }
        let body = JsonObject()
        body["question"] = Js.Clone(question)
        body["method"] = "platt"
        body["states"] = states
        body["targets"] = targets
        let before = Answer(service, question, Js.FromVector(vectors[0]))
        let report = service.RegisterScopedCalibration("real", body)
        Assert.False(Js.Bool(report["calibrated"])!!)
        let row = Answer(service, question, Js.FromVector(vectors[0]))
        Assert.Equal("platt", Js.Str(row["calibration_method"]))
        Assert.False(Js.Bool(row["calibrated"])!!)
        Assert.Equal(Js.Num(before["probabilities"]!!["none"])!!, Js.Num(row["probabilities"]!!["none"])!!, 12)
    }
}
