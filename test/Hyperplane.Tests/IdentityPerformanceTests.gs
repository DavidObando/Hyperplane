package Hyperplane.Tests

import Hyperplane
import System
import System.Text.Json.Nodes
import Xunit

public class IdentityPerformanceTests {
    @Fact
    public func RebindingQuestionsDoesNotRehashTheFamilyPerQuestion() {
        let dimensions = 768
        let head = CosineAbstentionHead(1.0, 0.0, dimensions, 512)
        let service = DecisionService(HeadBundle(nil, head, 1.0, 1.0, 0.0, false))
        let labels = []string{"a", "b", "c"}
        let options = [3][]float32
        for i in 0 ... 3 {
            options[i] = [dimensions]float32
            options[i][i] = 1.0f
        }
        let family = ResidualChoiceFamily(
            "residual",
            service.TextTag,
            ResidualChoiceScorer(true, dimensions, 4, 8),
            head,
            options[0],
            labels,
            options,
            1.0,
            false,
            false,
            JsonObject()
        )
        service.CommitFamily(family)
        let baselineStart = GC.GetAllocatedBytesForCurrentThread()
        service.CommitFamily(family)
        let baseline = GC.GetAllocatedBytesForCurrentThread() - baselineStart
        for i in 0 ... 10 {
            let question = JsonObject()
            question["type"] = "Choice"
            question["family"] = "residual"
            let direction = [dimensions]float32
            direction[0] = 1.0f
            direction[1] = float32(i) / 10.0f
            question["instructions_vec"] = Js.FromVector(direction)
            let choices = JsonArray()
            for j in 0 ... 3 {
                let option = JsonObject()
                option["label"] = labels[j]
                option["vector"] = Js.FromVector(options[j])
                Js.Add(choices, option)
            }
            question["options"] = choices
            service.RegisterQuestion(question)
        }
        let reboundStart = GC.GetAllocatedBytesForCurrentThread()
        service.CommitFamily(family)
        let added = GC.GetAllocatedBytesForCurrentThread() - reboundStart - baseline
        Assert.True(added < 6000000L, "Rebinding allocated $added additional bytes for ten questions")
    }

    @Fact
    public func RegisteredRegressionDecisionsDoNotCopyOrRehashTheModel() {
        let dimensions = 768
        let service = DecisionService(HeadBundle.Heuristic(dimensions))
        let basis = [512][]float64
        for i in 0 ... basis.Length {
            basis[i] = [dimensions]float64
            basis[i][i] = 1.0
        }
        let head = RegressionHead(
            "kernel_ridge",
            true,
            nil,
            nil,
            basis,
            [512]float64,
            0.0,
            1.0,
            nil,
            nil,
            nil,
            []string{},
            []float64{-1, 1},
            false
        )
        service.CommitFamily(RegressionFamily("regression", service.TextTag, head, JsonObject()))
        let vector = [dimensions]float32
        vector[0] = 1.0f
        let question = JsonObject()
        question["type"] = "Score"
        question["family"] = "regression"
        let questions = JsonObject()
        questions["q"] = question
        let request = JsonObject()
        request["state"] = Js.FromVector(vector)
        request["questions"] = questions
        service.Decide(request)
        service.Decide(request)
        let start = GC.GetAllocatedBytesForCurrentThread()
        for i in 0 ... 6 {
            service.Decide(request)
        }
        let bytes = (GC.GetAllocatedBytesForCurrentThread() - start) / 6
        Assert.True(bytes < 1500000L, "Registry regression allocated $bytes bytes per decision")
    }

    @Fact
    public func GenericDecisionsDoNotRehashTheHead() {
        CheckAllocations(false)
    }

    @Fact
    public func LinearDecisionsDoNotRehashTheFamilyOrHead() {
        CheckAllocations(true)
    }

    @Fact
    public func CalibratedPointwiseRankDoesNotRehashOrAllocateFeatureMatrix() {
        let dimensions = 768
        let service = DecisionService(HeadBundle.Heuristic(dimensions))
        let weights = [3 * dimensions]float64
        for i in 0 ... weights.Length {
            weights[i] = float64(i % 7 - 3) * 0.01
        }
        let report = JsonObject()
        report["calibrated"] = true
        let family = PointwiseFamily("pw", service.TextTag, weights, 0.1, 1.0, true, report)
        family.MarkFitted()
        service.CommitFamily(family)
        let rows = [64][]float32
        let ids = [64]string
        for i in 0 ... rows.Length {
            rows[i] = [dimensions]float32
            rows[i][i % dimensions] = 1.0f
            ids[i] = "c$i"
        }
        let indexHandle = service.RegisterIndex(Js.FromMatrix(rows), Js.FromStrings(ids))
        let context = [dimensions]float32
        context[0] = 1.0f
        let question = JsonObject()
        question["type"] = "Rank"
        question["family"] = "pw"
        question["context"] = Js.FromVector(context)
        let questions = JsonObject()
        questions["q"] = question
        let state = JsonObject()
        state["index_ref"] = indexHandle
        let request = JsonObject()
        request["state"] = state
        request["questions"] = questions
        let first = service.Decide(request)
        Assert.Equal(true, Js.Bool(first["answers"]!!["q"]!!["calibrated"]))
        let expected = family.Probability(context, rows[0])
        let firstRows = Js.Arr(first["answers"]!!["q"]!!["rows"])!!
        var matched = false
        for item in firstRows {
            if let entry = Js.Obj(item) && Js.Str(entry["id"]) == "c0" {
                Assert.Equal(expected, Js.Num(entry["probability"])!!, 12)
                matched = true
            }
        }
        Assert.True(matched)
        let start = GC.GetAllocatedBytesForCurrentThread()
        for i in 0 ... 6 {
            service.Decide(request)
        }
        let bytes = (GC.GetAllocatedBytesForCurrentThread() - start) / 6
        // Previously 64 * 3 * 768 * 8 = ~1.18 MB for Assemble alone plus Identity rehashing.
        Assert.True(bytes < 500000L, "Pointwise Rank allocated $bytes bytes per call")
    }

    private func CheckAllocations(linear bool) {
        let dimensions = 768
        let head = CosineAbstentionHead(1.0, 0.0, dimensions, 512)
        let service = DecisionService(HeadBundle(nil, head, 1.0, 1.0, 0.0, false))
        let labels = [16]string
        let options = [16][]float32
        let weights = [16][]float64
        for i in 0 ... labels.Length {
            labels[i] = "label_$i"
            options[i] = [dimensions]float32
            options[i][i] = 1.0f
            weights[i] = [dimensions]float64
            weights[i][i] = 1.0
        }
        let family = LinearChoiceFamily(
            "linear",
            service.TextTag,
            labels,
            options,
            weights,
            [16]float64,
            1.0,
            false,
            JsonObject()
        )
        service.CommitFamily(family)
        let request = Request(
            options,
            labels,
            if linear {
                "linear"
            } else {
                nil
            }
        )
        service.Decide(request)
        service.Decide(request)
        let start = GC.GetAllocatedBytesForCurrentThread()
        for i in 0 ... 6 {
            service.Decide(request)
        }
        let bytes = (GC.GetAllocatedBytesForCurrentThread() - start) / 6
        Assert.True(bytes < 1500000L, "Decision allocated $bytes bytes; model hashing should not occur per request")
    }

    private func Request(options[][]float32, labels[]string, family string?) JsonObject {
        let choices = JsonArray()
        for i in 0 ... 3 {
            let option = JsonObject()
            option["label"] = labels[i]
            option["vector"] = Js.FromVector(options[i])
            choices.Add(option)
        }
        let question = JsonObject()
        question["type"] = "Choice"
        question["options"] = choices
        question["instructions_vec"] = Js.FromVector(options[0])
        if let name = family {
            question["family"] = name
        }
        let questions = JsonObject()
        questions["q"] = question
        let request = JsonObject()
        request["state"] = Js.FromVector(options[0])
        request["questions"] = questions
        return request
    }
}
