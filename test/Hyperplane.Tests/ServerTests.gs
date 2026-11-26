package Hyperplane.Tests

import Hyperplane
import Hyperplane.Server
import System
import System.IO
import System.Text.Json.Nodes
import Xunit

public class ServerTests {
    private func Server() HyperplaneServer -> HyperplaneServer(DecisionService(HeadBundle.Heuristic(16), DeterministicEmbedder(16)))

    private func Local(method string, path string, body string = "") ServerRequest -> ServerRequest(method, path, body).With("Host", "127.0.0.1:8000")

    @Fact
    public func GuardRejectsForeignHostsAndOrigins() {
        let server = Server()
        Assert.Equal(200, server.Handle(Local("GET", "/health")).Status)
        Assert.Equal(200, server.Handle(ServerRequest("GET", "/health").With("Host", "localhost")).Status)
        Assert.Equal(400, server.Handle(ServerRequest("GET", "/health")).Status)
        Assert.Equal(400, server.Handle(ServerRequest("GET", "/health").With("Host", "example.com")).Status)
        Assert.Equal(400, server.Handle(Local("GET", "/health").With("Host", "localhost")).Status)
        Assert.Equal(200, server.Handle(Local("GET", "/health").With("Origin", "http://127.0.0.1:8000")).Status)
        Assert.Equal(403, server.Handle(Local("GET", "/health").With("Origin", "http://127.0.0.1:9000")).Status)
        Assert.Equal(403, server.Handle(Local("GET", "/health").With("Origin", "http://evil.example")).Status)
        Assert.Equal(403, server.Handle(Local("GET", "/health").With("Origin", "null")).Status)
        let custom = HyperplaneServer(DecisionService(HeadBundle.Heuristic(16), DeterministicEmbedder(16)), []string{"hyperplane.internal"})
        Assert.Equal(200, custom.Handle(ServerRequest("GET", "/health").With("Host", "hyperplane.internal:80")).Status)
        Assert.Equal(400, custom.Handle(Local("GET", "/health")).Status)
        Assert.Throws[ArgumentException](() -> HyperplaneServer(DecisionService(HeadBundle.Heuristic(16)), []string{"*"}))
    }

    @Fact
    public func ErrorsAreTypedJson() {
        let server = Server()
        let check = (status int32, code string, response ServerResponse) -> {
            Assert.Equal(status, response.Status)
            Assert.Equal(code, Js.Str(Js.Parse(response.Body)!!["error"]!!["code"]))
        }
        check(404, "not_found", server.Handle(Local("GET", "/nope")))
        check(405, "method_not_allowed", server.Handle(Local("GET", "/indexes")))
        check(422, "request_json", server.Handle(Local("POST", "/indexes", "{")))
        check(422, "request_shape", server.Handle(Local("POST", "/indexes", "[1]")))
        check(422, "index_fields", server.Handle(Local("POST", "/indexes", "{}")))
        check(404, "index_handle", server.Handle(Local("DELETE", "/indexes/missing")))
        check(422, "question_type", server.Handle(Local("POST", "/questions/x", "{\"type\": \"choice\"}")))
        check(400, "decision_model", server.Handle(Local("POST", "/api/alpha/decisions", "{\"model\": \"other\", \"state\": \"x\", \"questions\": {}}")))
        check(415, "media_unsupported", server.Handle(Local("POST", "/decide-batch", "").With("Content-Type", "application/octet-stream")))
        check(413, "request_size", server.Handle(Local("POST", "/indexes", String(' ', 8000001))))
    }

    @Fact
    public func DecisionsOmitVectorUnlessRequested() {
        let server = Server()
        let body = "{\"model\": \"experimental:deterministic\", \"state\": \"hello\", \"questions\": {\"q\": {\"type\": \"noul\", \"instructions\": \"Greeting?\"}}}"
        let plain = Js.Parse(server.Handle(Local("POST", "/api/alpha/decisions", body)).Body)!!.AsObject()
        Assert.False(plain["hyperplane"]!!.AsObject().ContainsKey("vector"))
        Assert.False(plain["venn"]!!.AsObject().ContainsKey("vector"))
        let full = Js.Parse(server.Handle(Local("POST", "/api/alpha/decisions", body).With("X-Venn-Return-Vector", "1")).Body)!!.AsObject()
        Assert.Equal(16, full["hyperplane"]!!["vector"]!!.AsArray().Count)
    }

    @Fact
    public func SelfTestPassesOverHttp() {
        let output = StringWriter()
        Assert.True(SelfTest.Run(output) == 0, output.ToString())
    }

    @Fact
    public func QuickstartRoutesToTheBetterTeam() {
        let result = Quickstart.Run()
        Assert.Equal("account", Js.Str(result["answer"]))
        Assert.Equal(0.9, Js.Num(result["options"]!!["account"]!!["mean"])!!, 6)
    }
}
