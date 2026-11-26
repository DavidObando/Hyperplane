package Hyperplane.Tests

import Hyperplane
import System.Text.Json.Nodes
import Xunit

// Keeps the README's library example compiling and answering as documented.
public class ReadmeExampleTests {
    @Fact
    public func ReadmeExampleAnswersBilling() {
        // Vector-native: no reader and the uncalibrated head; the caller supplies 4-d vectors.
        let profile = EmbedderProfile("experimental:demo", "demo-reader", "0123456789abcdef0123456789abcdef01234567", 4, "Classification")
        let service = DecisionService(HeadBundle.Heuristic(4), nil, nil, profile)
        let request = Js.Parse("{\"state\": [0.9, 0.1, 0.0, 0.1], \"questions\": {\"team\": {\"type\": \"Choice\","
            + " \"instructions_vec\": [0.5, 0.5, 0.5, 0.5],"
            + " \"options\": [{\"label\": \"billing\", \"vector\": [1, 0, 0, 0]}, {\"label\": \"support\", \"vector\": [0, 1, 0, 0]}]}}}")
        let answer = service.Decide(request)["answers"]!!["team"]!!
        Assert.Equal("billing", Js.Str(answer["answer"]))
        Assert.False(Js.Bool(answer["calibrated"])!!)
    }
}
