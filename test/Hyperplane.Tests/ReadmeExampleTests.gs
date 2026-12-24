package Hyperplane.Tests

import Hyperplane
import System.Text.Json.Nodes
import Xunit

// Keeps the README's library example compiling and answering as documented.
public class ReadmeExampleTests {
    @Fact
    public func TypedReadmeExampleAnswersBilling() {
        let profile = EmbedderProfile(
            "experimental:tickets",
            "demo",
            "0123456789abcdef0123456789abcdef01234567",
            2,
            "none"
        )
        let service = DecisionService(profile: profile)
        let question = service.RegisterVectorQuestion(
            []float32{1, 1},
            []VectorOption{VectorOption("billing", []float32{1, 0}), VectorOption("support", []float32{0, 1})}
        )
        let result = service.DecideVector([]float32{0.9F, 0.1F}, question, 0.8)
        Assert.Equal("billing", result.Answer)
        Assert.False(result.Calibrated)
    }

    @Fact
    public func ReadmeExampleAnswersBilling() {
        // Vector-native: no reader and the uncalibrated head; the caller supplies 4-d vectors.
        let profile = EmbedderProfile(
            "experimental:demo",
            "demo-reader",
            "0123456789abcdef0123456789abcdef01234567",
            4,
            "Classification"
        )
        let service = DecisionService(HeadBundle.Heuristic(4), nil, nil, profile)
        let request = Js.Parse(
            "{\"state\": [0.9, 0.1, 0.0, 0.1], \"questions\": {\"team\": {\"type\": \"Choice\","
            + " \"instructions_vec\": [0.5, 0.5, 0.5, 0.5],"
            +
                " \"options\": [{\"label\": \"billing\", \"vector\": [1, 0, 0, 0]}, {\"label\": \"support\", \"vector\": [0, 1, 0, 0]}]}}}"
        )
        let answer = service.Decide(request)["answers"]!!["team"]!!
        Assert.Equal("billing", Js.Str(answer["answer"]))
        Assert.False(Js.Bool(answer["calibrated"])!!)
    }
}
