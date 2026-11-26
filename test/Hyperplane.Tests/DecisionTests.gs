package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.IO
import System.Threading
import System.Text.Json.Nodes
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

    public func Embed(texts []string, cancellationToken CancellationToken = default(CancellationToken)) [][]float32 {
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
    private func Service(f JsonObject, home string? = nil) DecisionService {
        let head = CosineAbstentionHead.FromTensors(SafeTensors.Read(Fixture.Path("tiny_head.safetensors")))
        let bundle = HeadBundle(nil, head, Js.Num(f["generic_temperature"])!!, head.Temperature, head.NoneIntercept, false)
        let service = DecisionService(bundle, TableEmbedder(f["table"]!!.AsObject(), Js.Int(f["dimensions"])!!), home)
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

    private func Substitute(node JsonNode?, handle string) JsonNode? -> Js.Parse(Js.Write(node).Replace(char(36).ToString() + "INDEX", handle))

    @Fact
    public func DecideMatchesReference() {
        let f = Fixture.Load("decisions.json")
        let service = Service(f)
        let handle = Index(service, f)
        for item in Js.Arr(f["cases"])!! {
            let request = Substitute(item!!["request"], handle)
            let response = service.Decide(request)
            let expected = Substitute(item!!["response"], handle)
            // The reference permutes with numpy, so permutation p-values differ; its text tag pins 768 dimensions.
            Fixture.JsonClose(expected, Js.Parse(Js.Write(response)), []string{"p_value", "vector_tag"})
        }
    }

    @Fact
    public func DecisionsApiMatchesReference() {
        let f = Fixture.Load("decisions.json")
        let service = Service(f)
        for item in Js.Arr(f["api_cases"])!! {
            let response = DecisionsApi.Decide(service, Js.Clone(item!!["request"]))
            Assert.StartsWith("hyperplane-", Js.Str(response["id"])!!)
            Assert.Equal("Hyperplane", Js.Str(response["provider"]))
            let expected = Js.Clone(item!!["response"])!!.AsObject()
            expected.Remove("provider")
            response.Remove("id")
            response.Remove("provider")
            Fixture.JsonClose(expected, Js.Parse(Js.Write(response)), []string{"vector_tag", "hyperplane"})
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
        check("embedder_revision", "{\"state\": {\"vector\": [1,2,3,4,5,6,7,8], \"revision\": \"old\"}, \"questions\": {\"a\": {}}}")
        check("invalid_vector", "{\"state\": [1,2,3], \"questions\": {\"a\": {}}}")
        check("zero_vector", "{\"state\": [0,0,0,0,0,0,0,0], \"questions\": {\"a\": {}}}")
        check("threshold", "{\"state\": [1,2,3,4,5,6,7,8], \"questions\": {\"a\": {\"options\": [[1,0,0,0,0,0,0,0]], \"threshold\": 2}}}")
        check("option_labels", "{\"state\": [1,2,3,4,5,6,7,8], \"questions\": {\"a\": {\"instructions_vec\": [1,1,1,1,1,1,1,1], \"options\": [{\"label\": \"none\", \"vector\": [1,0,0,0,0,0,0,0]}]}}}")
        check("question_type", "{\"state\": [1,2,3,4,5,6,7,8], \"questions\": {\"a\": {\"type\": \"Bogus\"}}}")
        check("unsupported_input", "{\"state\": [[1,2,3,4,5,6,7,8],[1,1,1,1,1,1,1,1]], \"questions\": {\"a\": {\"instructions_vec\": [1,1,1,1,1,1,1,1], \"options\": [[1,0,0,0,0,0,0,0]]}}}")
        check("index_handle", "{\"state\": {\"index_ref\": \"missing\"}, \"questions\": {\"a\": {}}}")
        let e = Assert.Throws[ContractError](() -> DecisionsApi.Decide(service, Js.Parse("{\"model\": \"gpt\", \"state\": \"x\", \"questions\": {\"a\": {}}}")))
        Assert.Equal("decision_model", e.Code)
        Assert.Equal(400, e.Status)
        let nulls = Assert.Throws[ContractError](() -> DecisionsApi.TranslateQuestion(Js.Parse("{\"type\": \"score\", \"instructions\": \"x\", \"criteria\": [\"a\", null]}")))
        Assert.Equal("criteria", nulls.Code)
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
                    row.Add(rng.NextNormal() + if j == target {
                        2.0
                    } else {
                        0.0
                    })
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
}
