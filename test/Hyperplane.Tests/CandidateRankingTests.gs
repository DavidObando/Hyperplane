package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.Linq
import System.Text.Json.Nodes
import System.Threading
import Xunit

public class CandidateRankingTests {
    @Fact
    public func CandidatesAsRowsRankByOneOptionAcrossInlineIndexAndStream() {
        let profile = EmbedderProfile(
            "experimental:demo",
            "demo-reader",
            "0123456789abcdef0123456789abcdef01234567",
            4,
            "Classification"
        )
        let service = DecisionService(HeadBundle.Heuristic(4), nil, nil, profile, allowUnboundCalibration: true)
        let vectors = Js.Parse("[[0,1,0,0],[1,0,0,0],[1,1,0,0],[2,0,0,0]]")
        let ids = Js.Parse("[\"weak\",\"strong\",\"middle\",\"strong-tie\"]")
        let question = Js.Parse(
            "{\"type\":\"IndexApply\",\"instructions_vec\":[0.5,0.5,0.5,0.5],"
            + "\"options\":[{\"label\":\"accept\",\"vector\":[1,0,0,0]},"
            + "{\"label\":\"reject\",\"vector\":[0,1,0,0]}],\"batch_size\":2}"
        )!!.AsObject()
        let handle = service.RegisterIndex(vectors, ids)
        let rows = List[JsonNode]()
        var offset = 0
        for line in service.StreamIndex(handle, question) {
            let batch = Js.Parse(line)!!
            Assert.Equal(offset, Js.Int(batch["offset"])!!)
            for row in batch["rows"]!!.AsArray() {
                rows.Add(row)
                offset += 1
            }
        }
        let ranked = rows
            .OrderByDescending(row -> Js.Num(row["probabilities"]!!["accept"])!!)
            .ThenBy(row -> Js.Str(row["id"])!!, StringComparer.Ordinal)
            .ToArray()
        Assert.Equal(
            []string{"strong", "strong-tie", "middle", "weak"},
            ranked.Select(row -> Js.Str(row["id"])!!).ToArray()
        )

        let request = JsonObject()
        let questions = JsonObject()
        questions["rank"] = Js.Clone(question)
        request["questions"] = questions
        request["state"] = Js.Parse("{\"index_ref\":\"$handle\"}")
        let indexed = service.Decide(request)["answers"]!!["rank"]!!["rows"]!!.AsArray()
        request["state"] = Js.Clone(vectors)
        let inline = service.Decide(request)["answers"]!!["rank"]!!["rows"]!!.AsArray()
        for i in 0 ... rows.Count {
            Assert.Equal(i, Js.Int(inline[i]!!["id"])!!)
            Assert.Equal(Js.Str(rows[i]["id"]), Js.Str(indexed[i]!!["id"]))
            for label in[]string{"accept", "reject", "none"} {
                Assert.Equal(
                    Js.Num(rows[i]["probabilities"]!![label])!!,
                    Js.Num(indexed[i]!!["probabilities"]!![label])!!,
                    9
                )
                Assert.Equal(
                    Js.Num(rows[i]["probabilities"]!![label])!!,
                    Js.Num(inline[i]!!["probabilities"]!![label])!!,
                    9
                )
            }
            let p = rows[i]["probabilities"]!!
            Assert.Equal(1.0, Js.Num(p["accept"])!!+ Js.Num(p["reject"])!!+ Js.Num(p["none"])!!, 9)
            Assert.False(Js.Bool(rows[i]["calibrated"])!!)
        }
        Assert.Equal(Js.Num(rows[1]["probabilities"]!!["accept"])!!, Js.Num(rows[3]["probabilities"]!!["accept"])!!, 9)
        Assert.True(Js.Num(rows[1]["probabilities"]!!["accept"])!!+ Js.Num(rows[3]["probabilities"]!!["accept"])!!> 1.0)
        Assert.Equal("none", Js.Str(rows[2]["answer"]))
        Assert.Equal(Js.Num(rows[2]["probabilities"]!!["none"])!!, Js.Num(rows[2]["confidence"])!!, 9)
        question["threshold"] = 1.0
        let thresholdRows = List[string](service.StreamIndex(handle, question))
        let thresholdFirst = Js.Parse(thresholdRows[0])!!["rows"]!![0]!!
        Assert.Equal("none", Js.Str(thresholdFirst["answer"]))
        Assert.Equal(
            Js.Num(rows[0]["probabilities"]!!["accept"])!!,
            Js.Num(thresholdFirst["probabilities"]!!["accept"])!!,
            9
        )
        Assert.Equal(Js.Num(rows[0]["confidence"])!!, Js.Num(thresholdFirst["confidence"])!!, 9)

        using let source = CancellationTokenSource()
        using let stream = service.StreamIndex(handle, question, source.Token).GetEnumerator()
        Assert.True(stream.MoveNext())
        source.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> stream.MoveNext())

        service.SetCalibration("", "Choice", 2.0)
        let changed = Js.Parse(List[string](service.StreamIndex(handle, question))[0])!!["rows"]!![1]!!
        Assert.False(Js.Bool(changed["calibrated"])!!)
        Assert.NotEqual(Js.Num(rows[1]["probabilities"]!!["accept"]), Js.Num(changed["probabilities"]!!["accept"]))
    }

    @Fact
    public func FamilyRanksNewStatesButRejectsUnregisteredOptions() {
        let profile = EmbedderProfile(
            "experimental:demo",
            "demo-reader",
            "0123456789abcdef0123456789abcdef01234567",
            4,
            "Classification"
        )
        let service = DecisionService(HeadBundle.Heuristic(4), nil, nil, profile)
        let family = LinearChoiceFamily(
            "quality",
            service.TextTag,
            []string{"accept", "reject"},
            [][]float32{[]float32{1, 0, 0, 0}, []float32{0, 1, 0, 0}},
            [][]float64{[]float64{2, 0, 0, 0}, []float64{0, 2, 0, 0}},
            []float64{0, 0},
            1.0,
            false,
            JsonObject()
        )
        service.CommitFamily(family)
        let request = Js.Parse(
            "{\"state\":[[0.2,0.8,0,0],[0.8,0.2,0,0]],"
            + "\"questions\":{\"rank\":{\"type\":\"IndexApply\",\"family\":\"quality\","
            + "\"instructions_vec\":[0.5,0.5,0.5,0.5],\"options\":["
            + "{\"label\":\"accept\",\"vector\":[1,0,0,0]},"
            + "{\"label\":\"reject\",\"vector\":[0,1,0,0]}]}}}"
        )!!
        let rows = service.Decide(request)["answers"]!!["rank"]!!["rows"]!!
        Assert.True(
            Js.Num(rows[1]!!["probabilities"]!!["accept"])!!>
            Js.Num(rows[0]!!["probabilities"]!!["accept"])!!
        )
        Assert.Equal("family", Js.Str(rows[0]!!["scorer_type"]))
        request["questions"]!!["rank"]!!["options"]!![0]!!["vector"] = Js.Parse("[0,0,1,0]")
        Assert.Equal("family_options", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
        request["questions"]!!["rank"]!!["options"]!![0]!!["vector"] = Js.Parse("[1,0,0,0]")
        request["questions"]!!["rank"]!!["options"]!![0]!!["label"] = "new-candidate"
        Assert.Equal("family_options", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
    }
}
