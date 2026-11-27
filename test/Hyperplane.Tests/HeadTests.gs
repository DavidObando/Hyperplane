package Hyperplane.Tests

import Hyperplane
import System
import System.IO
import System.Text.Json.Nodes
import Xunit

public class HeadTests {
    @Fact
    public func RealVenn1NativeAndDecisionsApiMatchGoldenAnswersWhenAvailable() {
        let directory = Environment.GetEnvironmentVariable("HYPERPLANE_VENN1_DIR")
        if directory == nil || !File.Exists(Path.Combine(directory!!, "universal.safetensors")) {
            return
        }
        let bundle = HeadBundle.Load(directory!!)
        let fixture = Fixture.Load("venn1_decisions.json")
        let labels = []string{"alpha","beta","gamma","delta","epsilon"}
        let vectors = fixture["options"]!!.AsArray()
        let options = JsonArray()
        let table = JsonObject()
        table["q"] = Js.Clone(fixture["question"])
        let criteria = JsonObject()
        let levels = JsonArray()
        for i in 0 ... labels.Length {
            let option = JsonObject()
            option["label"] = labels[i]
            option["vector"] = Js.Clone(vectors[i])
            Js.Add(options, option)
            table["opt-$i"] = Js.Clone(vectors[i])
            criteria[labels[i]] = "opt-$i"
            Js.Add(levels, "opt-$i")
        }
        criteria["none"] = nil
        let service = DecisionService(bundle, TableEmbedder(table, 768))
        let questions = JsonObject()
        for item in fixture["answers"]!!.AsObject() {
            let question = JsonObject()
            question["type"] = if item.Key.StartsWith("choice") { "Choice" } else if item.Key.StartsWith("score") { "Score" } else { "Noul" }
            question["instructions_vec"] = Js.Clone(fixture["question"])
            question["options"] = Js.Clone(options)
            if item.Key == "score_custom" { question["scores"] = Js.Parse("[-2,-0.5,0,1.5,4]") }
            if item.Key == "choice_thr" { question["threshold"] = 0.99 }
            if item.Key == "noul_thr" { question["threshold"] = 0.25 }
            questions[item.Key] = question
        }
        let state = JsonObject()
        state["vector"] = Js.Clone(fixture["state"])
        let request = JsonObject()
        request["state"] = state
        request["questions"] = questions
        let answers = service.Decide(request)["answers"]!!.AsObject()
        for item in fixture["answers"]!!.AsObject() {
            Fixture.JsonClose(
                item.Value,
                answers[item.Key],
                []string{"family_identity", "family_provenance", "scorer_type", "scorer_identity"},
                tolerance: 1e-6
            )
        }
        let apiQuestions = JsonObject()
        apiQuestions["choice"] = Js.Parse("{\"type\":\"choice\",\"instructions\":\"q\"}")
        apiQuestions["choice"]!!["criteria"] = criteria
        apiQuestions["score"] = Js.Parse("{\"type\":\"score\",\"instructions\":\"q\"}")
        apiQuestions["score"]!!["criteria"] = levels
        apiQuestions["noul"] = Js.Parse("{\"type\":\"noul\",\"instructions\":\"q\",\"criteria\":{\"false\":\"opt-0\",\"true\":\"opt-1\"}}")
        let api = JsonObject()
        api["model"] = "venn-1"
        api["state"] = Js.Clone(state)
        api["questions"] = apiQuestions
        let actual = DecisionsApi.Decide(service, api)["answers"]!!.AsObject()
        Fixture.JsonClose(fixture["answers"]!!["choice"]!!["probabilities"], actual["choice"]!!["probabilities"], []string{}, tolerance: 1e-6)
        Assert.Equal(Js.Num(fixture["answers"]!!["score_default"]!!["expected_score"])!!, Js.Num(actual["score"]!!["score"])!!, 6)
        Assert.Equal(Js.Num(fixture["api_noul_probability"])!!, Js.Num(actual["noul"]!!["noul"])!!, 6)
    }

    private func TinyHead() CosineAbstentionHead -> CosineAbstentionHead.FromTensors(SafeTensors.Read(Fixture.Path("tiny_head.safetensors")))

    @Fact
    public func PreparedQuestionMatchesTorchLogitsAndProbabilities() {
        let f = Fixture.Load("tiny_head.json")
        let head = TinyHead()
        Assert.Equal(8, head.Dimensions)
        Assert.Equal(6, head.Hidden)
        let prepared = head.Prepare(Fixture.Vec(f["question"]), Fixture.Mat(f["options"]), 1.3)
        let expectedOptions = Fixture.Mat64(f["prepared_options"])
        for i in 0 ... expectedOptions.Length {
            Fixture.Close(expectedOptions[i], VectorMath.ToFloat64(prepared.Options[i]), 1e-6)
        }
        let states = Fixture.Mat(f["states"])
        let logits = Fixture.Mat64(f["logits"])
        let probabilities = Fixture.Mat64(f["probabilities"])
        let actual = prepared.Probabilities(states)
        for r in 0 ... states.Length {
            Fixture.Close(logits[r], prepared.Logits(states[r]), 1e-5)
            Fixture.Close(probabilities[r], actual[r], 1e-5)
        }
    }

    @Fact
    public func TemperatureFitMatchesTorch() {
        let f = Fixture.Load("tiny_head.json")
        let targets = Js.Vector64(f["fit_targets"])!!
        let t = [targets.Length]int32
        for i in 0 ... t.Length {
            t[i] = int32(targets[i])
        }
        let fitted = TemperatureCalibration.Fit(Fixture.Mat64(f["logits"]), t)
        Assert.Equal(Js.Num(f["fit_temperature"])!!, fitted, 4)
    }

    @Fact
    public func SafeTensorsRoundTrip() {
        let head = TinyHead()
        let bytes = SafeTensors.Encode(head.ToTensors())
        let again = CosineAbstentionHead.FromTensors(SafeTensors.Parse(bytes))
        Assert.Equal(head.W1, again.W1)
        Assert.Equal(head.NoneIntercept, again.NoneIntercept, 6)
    }

    @Fact
    public func HeuristicHeadHasConstantNoneLogit() {
        let bundle = HeadBundle.Heuristic(4)
        Assert.True(bundle.IsHeuristic)
        let prepared = bundle.Head.Prepare([]float32{1, 0, 0, 0}, []([]float32){[]float32{1, 0, 0, 0}, []float32{0, 1, 0, 0}})
        let logits = prepared.Logits([]float32{1, 0, 0, 0})
        Assert.Equal(HeadBundle.BaselineNoneLogitDefault / HeadBundle.BaselineTemperatureDefault, logits[2], 9)
        Assert.True(logits[0] > logits[1])
    }

    @Fact
    public func HeadBundleRejectsTamperedArtifacts() {
        let dir = Fixture.TempDir()
        File.WriteAllText(Path.Combine(dir, "config.json"), "{}")
        File.WriteAllText(Path.Combine(dir, "manifest.json"), "{\"sha256\":{\"config.json\":\"00\"}}")
        Assert.Throws[InvalidDataException](() -> HeadBundle.Verify(dir))
        File.WriteAllText(Path.Combine(dir, "manifest.json"), "{\"sha256\":{\"../x\":\"00\"}}")
        Assert.Throws[InvalidDataException](() -> HeadBundle.Verify(dir))
        Directory.Delete(dir, true)
    }

    @Fact
    public func RealVenn1HeadLoadsWhenAvailable() {
        let dir = Environment.GetEnvironmentVariable("HYPERPLANE_VENN1_DIR")
        if dir == nil || !File.Exists(Path.Combine(dir!!, "universal.safetensors")) {
            return
        }
        let bundle = HeadBundle.Load(dir!!)
        Assert.Equal(768, bundle.Head.Dimensions)
        Assert.Equal(512, bundle.Head.Hidden)
        Assert.False(bundle.IsHeuristic)
        Assert.Equal(HeadBundle.ChoiceTemperatureDefault, bundle.ChoiceTemperature, 12)
        let f = Fixture.Load("venn1_head.json")
        let prepared = bundle.Head.Prepare(Fixture.Vec(f["question"]), Fixture.Mat(f["options"]))
        let states = Fixture.Mat(f["states"])
        let logits = Fixture.Mat64(f["logits"])
        for r in 0 ... states.Length {
            Fixture.Close(logits[r], prepared.Logits(states[r]), 1e-4)
        }
    }
}
