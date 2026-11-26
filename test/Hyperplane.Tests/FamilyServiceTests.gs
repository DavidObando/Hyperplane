package Hyperplane.Tests

import Hyperplane
import System
import System.IO
import System.Text.Json.Nodes
import Xunit

// Family registration through DecisionService: JSON bodies, decide with `family`, persistence and deletion.
public class FamilyServiceTests {
    private let labels []string = []string{"red", "green", "blue"}

    private func Service(home string? = nil) DecisionService {
        let f = Fixture.Load("decisions.json")
        let head = CosineAbstentionHead.FromTensors(SafeTensors.Read(Fixture.Path("tiny_head.safetensors")))
        let bundle = HeadBundle(nil, head, Js.Num(f["generic_temperature"])!!, head.Temperature, head.NoneIntercept, false)
        return DecisionService(bundle, TableEmbedder(f["table"]!!.AsObject(), Js.Int(f["dimensions"])!!), home)
    }

    private func Option(i int32) []float32 {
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

    private func Noisy(i int32, random Random) []float32 {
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

    private func Decide(service DecisionService, family string, state []float32, kind string = "Choice") JsonObject {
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

    private func ChoiceRoundTrip(form string) {
        let home = Home()
        defer Directory.Delete(home, true)
        let service = Service(home)
        let report = service.RegisterFamily("colors", ChoiceBody(form))
        Assert.False(report.ContainsKey("split_hashes"))
        Assert.NotNull(service.Family("colors"))
        let first = Decide(service, "colors", Option(2))
        Assert.Equal("blue", Js.Str(first["answer"]))
        let reloaded = Service(home)
        Assert.NotNull(reloaded.Family("colors"))
        let second = Decide(reloaded, "colors", Option(2))
        Assert.Equal("blue", Js.Str(second["answer"]))
        Assert.Equal(Js.Num(first["confidence"])!!, Js.Num(second["confidence"])!!, 9)
        reloaded.DeleteFamily("colors")
        Assert.Null(reloaded.Family("colors"))
        Assert.Null(Service(home).Family("colors"))
    }

    @Fact
    public func LinearFamilyRegistersDecidesAndPersists() {
        ChoiceRoundTrip("linear")
    }

    @Fact
    public func ResidualFamilyRegistersDecidesAndPersists() {
        ChoiceRoundTrip("residual")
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
