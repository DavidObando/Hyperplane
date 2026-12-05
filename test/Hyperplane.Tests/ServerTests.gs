package Hyperplane.Tests

import Hyperplane
import Hyperplane.Server
import System
import System.IO
import System.Net.Http
import System.Text
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks
import Xunit

public class ServerTests {
    @Fact
    public func QuestionRegistrationAcceptsReferencesWithoutSemanticOverrides() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        using let server = HyperplaneServer(service)
        let body = "{\"type\":\"index_apply\",\"instructions_vec\":[1,0],\"options\":[[1,0],[0,1]]}"
        let created = server.Handle(Local("POST", "/questions/first", body))
        Assert.Equal(200, created.Status)
        let handle = Js.Str(Js.Parse(created.Body)!!["question_ref"])!!
        let again = server.Handle(Local("POST", "/questions/second", "{\"question_ref\":\"$handle\"}"))
        Assert.Equal(200, again.Status)
        Assert.Equal(handle, Js.Str(Js.Parse(again.Body)!!["question_ref"]))
        let explicit = server.Handle(
            Local("POST", "/questions/third", "{\"type\":\"index_apply\",\"question_ref\":\"$handle\"}")
        )
        Assert.Equal(200, explicit.Status)
        Assert.Equal(handle, Js.Str(Js.Parse(explicit.Body)!!["question_ref"]))
        let invalid = server.Handle(
            Local("POST", "/questions/bad", "{\"question_ref\":\"$handle\",\"options\":[[1,0]]}")
        )
        Assert.Equal(422, invalid.Status)
        Assert.Equal("prewarm_override", Js.Str(Js.Parse(invalid.Body)!!["error"]!!["code"]))
        let wrongType = server.Handle(
            Local("POST", "/questions/bad", "{\"type\":\"choice\",\"question_ref\":\"$handle\"}")
        )
        Assert.Equal("question_type", Js.Str(Js.Parse(wrongType.Body)!!["error"]!!["code"]))
        let choice = Js.Parse("{\"type\":\"Choice\",\"instructions_vec\":[1,0],\"options\":[[1,0],[0,1]]}")!!.AsObject()
        let choiceHandle = service.RegisterQuestion(choice)
        let choiceRef = server.Handle(Local("POST", "/questions/choice", "{\"question_ref\":\"$choiceHandle\"}"))
        Assert.Equal(200, choiceRef.Status)
        Assert.Equal(choiceHandle, Js.Str(Js.Parse(choiceRef.Body)!!["question_ref"]))
        Assert.Equal("Choice", Js.Str(service.Question(choiceHandle)!!.Definition["type"]))
        let port = server.Start()
        using let client = HttpClient()
        using let content = StringContent("{\"question_ref\":\"$handle\"}", Encoding.UTF8, "application/json")
        using let http = client.PostAsync("http://127.0.0.1:$port/questions/http", content).GetAwaiter().GetResult()
        Assert.Equal(200, int32(http.StatusCode))
        let httpBody = http.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        Assert.Equal(handle, Js.Str(Js.Parse(httpBody)!!["question_ref"]))
    }

    @Fact
    public func ScorerRequirementFailsBeforeStreamingHeaders() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let handle = service.RegisterIndex(Js.Parse("[[1,0]]"), Js.Parse("[\"a\"]"))
        using let server = HyperplaneServer(service)
        let body = "{\"type\":\"index_apply\",\"family\":\"missing\",\"instructions_vec\":[1,0],\"options\":[[1,0],[0,1]],\"require_family_scorer\":true}"
        let response = server.Handle(ServerRequest("POST", "/index-apply/$handle", body).With("Host", "localhost"))
        Assert.Equal(422, response.Status)
        Assert.Equal("scorer_unavailable", Js.Str(Js.Parse(response.Body)!!["error"]!!["code"]))
    }

    @Fact
    public async func StoppingTheListenerCancelsAnInFlightEmbedding() {
        await TestWorker.Run(() -> CheckStoppingTheListener())
    }

    private func CheckStoppingTheListener() {
        let reader = BlockingEmbedder()
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        service.CommitFamily(ProbeRegressionFamily(service.TextTag))
        using let server = HyperplaneServer(service)
        let port = server.Start()
        using let client = HttpClient()
        client.Timeout = TimeSpan.FromSeconds(5)
        let body = JsonObject()
        body["model"] = service.Profile.Id
        body["state"] = "block"
        body["questions"] = Js.Parse("{\"q\":{\"type\":\"score\",\"family\":\"probe\"}}")
        let response = client.PostAsync(
            "http://127.0.0.1:$port/api/alpha/decisions",
            StringContent(Js.Write(body), Encoding.UTF8, "application/json")
        )
        try {
            if !reader.Started.Wait(TimeSpan.FromSeconds(3)) {
                var detail = "HTTP request is still pending"
                if response.IsCompletedSuccessfully {
                    let early = response.GetAwaiter().GetResult()
                    detail = "HTTP ${int32(early.StatusCode)}: ${early.Content.ReadAsStringAsync().GetAwaiter().GetResult()}"
                } else if response.IsFaulted {
                    detail = response.Exception!!.ToString()
                } else if response.IsCanceled {
                    detail = "HTTP request was canceled"
                }
                Assert.Fail("Embedding did not start: $detail")
            }
            server.Stop()
            Assert.True(reader.Completed.Wait(TimeSpan.FromSeconds(3)))
            Assert.Equal(0L, service.EmbedCount)
        } finally {
            reader.Resume.Set()
            try {
                response.GetAwaiter().GetResult().Dispose()
            } catch (e HttpRequestException) { } catch (e OperationCanceledException) { }
        }
    }

    @Fact
    public func StreamFailuresSignalFailureAndLogUnexpectedExceptions() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let family = ProbeRegressionFamily(service.TextTag)
        family.FailAfter = 1
        service.CommitFamily(family)
        let handle = service.RegisterIndex(Js.Parse("[[1,0],[0,1]]"), Js.Parse("[\"a\",\"b\"]"))
        using let server = HyperplaneServer(service)
        let port = server.Start()
        using let client = HttpClient()
        client.Timeout = TimeSpan.FromSeconds(10)
        using let request = HttpRequestMessage(HttpMethod.Post, "http://127.0.0.1:$port/index-apply/$handle")
        request.Content = StringContent(
            "{\"type\":\"index_apply\",\"family\":\"probe\",\"batch_size\":1,\"private\":\"do-not-log-this\"}",
            Encoding.UTF8,
            "application/json"
        )
        let previous = Console.Error
        let log = StringWriter()
        Console.SetError(log)
        try {
            family.FailAfter = 0
            using let earlyRequest = HttpRequestMessage(HttpMethod.Post, "http://127.0.0.1:$port/index-apply/$handle")
            earlyRequest.Content = StringContent(
                "{\"type\":\"index_apply\",\"family\":\"probe\",\"batch_size\":1}",
                Encoding.UTF8,
                "application/json"
            )
            using let earlyResponse = client.Send(earlyRequest)
            Assert.Equal(500, int32(earlyResponse.StatusCode))
            let earlyBody = earlyResponse.Content.ReadAsStringAsync().GetAwaiter().GetResult()
            Assert.Equal("internal_error", Js.Str(Js.Parse(earlyBody)!!["error"]!!["code"]))
            family.Calls = 0
            family.FailAfter = 1
            using let response = client.Send(request, HttpCompletionOption.ResponseHeadersRead)
            Assert.Equal(200, int32(response.StatusCode))
            var broken = false
            var body = ""
            try {
                body = response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
            } catch (e HttpRequestException) {
                broken = true
            } catch (e IOException) {
                broken = true
            }
            if !broken {
                let lines = body.Trim().Split('\n')
                Assert.Equal(2, lines.Length)
                Assert.Equal("internal_error", Js.Str(Js.Parse(lines[1])!!["error"]!!["code"]))
            }
            Assert.Contains("InvalidOperationException: probe scoring failure", log.ToString())
            Assert.Contains("ProbeRegressionFamily.Answers", log.ToString())
            Assert.DoesNotContain("do-not-log-this", log.ToString())
        } finally {
            Console.SetError(previous)
        }
    }

    @Fact
    public func TrainingDoesNotBlockOtherServerOperations() {
        let embedder = BlockingEmbedder()
        let service = DecisionService(HeadBundle.Heuristic(2), embedder)
        let server = HyperplaneServer(service)
        let body = JsonObject()
        body["objective"] = "regress"
        body["target"] = "value"
        body["inputs"] = Js.Parse("[\"log_words\"]")
        body["alphas"] = Js.Parse("[1]")
        body["cv"] = Js.Parse("{\"folds\":2,\"repeats\":1}")
        let examples = JsonArray()
        for i in 0 ... 30 {
            let item = JsonObject()
            item["state"] = if i == 0 {
                "block"
            } else {
                "training row $i"
            }
            item["value"] = i
            Js.Add(examples, item)
        }
        body["examples"] = examples
        let training = TestWorker.Run(() -> server.Handle(Local("PUT", "/families/nonblocking", Js.Write(body))))
        try {
            Assert.True(embedder.Started.Wait(TimeSpan.FromSeconds(5)))
            let index = TestWorker.Run(
                () -> server.Handle(Local("POST", "/indexes", "{\"vectors\":[[1,0]],\"ids\":[\"a\"]}"))
            )
            Assert.True(index.Wait(TimeSpan.FromSeconds(2)), "Training held the server work lock")
            Assert.Equal(200, index.Result.Status)
        } finally {
            embedder.Resume.Set()
            training.GetAwaiter().GetResult()
        }
        Assert.Equal(200, training.Result.Status)
    }

    private func Server() HyperplaneServer -> HyperplaneServer(
        DecisionService(HeadBundle.Heuristic(16), DeterministicEmbedder(16))
    )

    private func Local(method string, path string, body string = "") ServerRequest -> ServerRequest(
        method,
        path,
        body
    ).With("Host", "127.0.0.1:8000")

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
        let custom = HyperplaneServer(
            DecisionService(HeadBundle.Heuristic(16), DeterministicEmbedder(16)),
            []string{"hyperplane.internal"}
        )
        Assert.Equal(200, custom.Handle(ServerRequest("GET", "/health").With("Host", "hyperplane.internal:80")).Status)
        Assert.Equal(400, custom.Handle(Local("GET", "/health")).Status)
        Assert.Throws[ArgumentException](
            () -> HyperplaneServer(DecisionService(HeadBundle.Heuristic(16)), []string{"*"})
        )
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
        check(
            400,
            "decision_model",
            server.Handle(
                Local("POST", "/api/alpha/decisions", "{\"model\": \"other\", \"state\": \"x\", \"questions\": {}}")
            )
        )
        check(
            415,
            "media_unsupported",
            server.Handle(Local("POST", "/decide-batch", "").With("Content-Type", "application/octet-stream"))
        )
        check(413, "request_size", server.Handle(Local("POST", "/indexes", String(' ', 8000001))))
    }

    @Fact
    public func DecisionsOmitVectorUnlessRequested() {
        let server = Server()
        let body = "{\"model\": \"experimental:deterministic\", \"state\": \"hello\", \"questions\": {\"q\": {\"type\": \"noul\", \"instructions\": \"Greeting?\"}}}"
        let plain = Js.Parse(server.Handle(Local("POST", "/api/alpha/decisions", body)).Body)!!.AsObject()
        Assert.False(plain["hyperplane"]!!.AsObject().ContainsKey("vector"))
        Assert.False(plain["venn"]!!.AsObject().ContainsKey("vector"))
        let full = Js.Parse(
            server.Handle(Local("POST", "/api/alpha/decisions", body).With("X-Venn-Return-Vector", "1")).Body
        )!!.AsObject()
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

    @Fact
    public func EmptyHeadDirFallsBackAndServerLifecycleHandlesEarlyStreamErrors() {
        let previous = Environment.GetEnvironmentVariable("HYPERPLANE_HEAD_DIR")
        try {
            Environment.SetEnvironmentVariable("HYPERPLANE_HEAD_DIR", "")
            let options = ServerOptions()
            options.HeadDir = ""
            let service = Launcher.Service(options, StringWriter())
            Assert.NotNull(service)
        } finally {
            Environment.SetEnvironmentVariable("HYPERPLANE_HEAD_DIR", previous)
        }

        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let family = ProbeRegressionFamily(service.TextTag)
        family.FailAfter = 0
        service.CommitFamily(family)
        let handle = service.RegisterIndex(Js.Parse("[[1,0]]"), Js.Parse("[\"a\"]"))
        using let server = HyperplaneServer(service)
        let port = server.Start()
        Assert.Throws[InvalidOperationException](() -> server.Start())
        using let client = HttpClient()
        using let request = HttpRequestMessage(HttpMethod.Post, "http://127.0.0.1:$port/index-apply/$handle")
        request.Content = StringContent(
            "{\"type\":\"index_apply\",\"family\":\"probe\",\"batch_size\":1}",
            Encoding.UTF8,
            "application/json"
        )
        using let response = client.Send(request)
        Assert.Equal(500, int32(response.StatusCode))
        Assert.False(response.Headers.TransferEncodingChunked == true)
        Assert.NotNull(response.Content.Headers.ContentLength)
        server.Stop()
        server.Wait()
    }
}
