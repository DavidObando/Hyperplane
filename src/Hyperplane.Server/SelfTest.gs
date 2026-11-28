package Hyperplane.Server

import Hyperplane
import System
import System.IO
import System.Net.Http
import System.Text
import System.Text.Json.Nodes

// Starts a server on a free loopback port with a deterministic reader, exercises every route over HTTP,
// and returns 0 when all checks pass.
public shared class SelfTest {
    public func Run(output TextWriter) int32 {
        let home = Path.Combine(Path.GetTempPath(), "hyperplane-selftest-" + Guid.NewGuid().ToString("N"))
        let embedder = DeterministicEmbedder(64)
        let service = DecisionService(HeadBundle.Heuristic(64), embedder, home)
        let server = HyperplaneServer(service)
        var failures = 0
        try {
            let port = server.Start("127.0.0.1", 0)
            let client = HttpClient()
            client.BaseAddress = Uri("http://127.0.0.1:$port/")
            let check = (name string, ok bool) -> {
                output.WriteLine(
                    (
                        if ok {
                            "  ok    "
                        } else {
                            "  FAIL  "
                        }
                    ) +
                        name
                )
                if !ok {
                    failures += 1
                }
            }
            let send = (method string, path string, body string?) -> {
                let request = HttpRequestMessage(HttpMethod(method), path)
                if let b = body {
                    request.Content = StringContent(b, Encoding.UTF8, "application/json")
                }
                let response = client.Send(request)
                let text = response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
                return (int32(response.StatusCode), text)
            }
            let health = send("GET", "health", nil)
            check("GET /health", health.Item1 == 200 && Js.Str(Js.Parse(health.Item2)!!["status"]) == "ok")

            let model = service.Profile.Id
            let decision = send(
                "POST",
                "api/alpha/decisions",
                "{\"model\": \"$model\", \"state\": \"The invoice is overdue\", \"questions\": {"
                +
                    "\"kind\": {\"type\": \"choice\", \"instructions\": \"Topic?\", \"criteria\": {\"billing\": \"Money\", \"support\": \"Help\", \"other\": null}},"
                +
                    "\"urgency\": {\"type\": \"score\", \"instructions\": \"How urgent?\", \"criteria\": [\"low\", \"high\"]},"
                + "\"late\": {\"type\": \"noul\", \"instructions\": \"Is it late?\"}}}"
            )
            let answers = if decision.Item1 == 200 {
                Js.Obj(Js.Parse(decision.Item2)!!["answers"])
            } else {
                nil
            }
            check("POST /api/alpha/decisions", answers != nil && answers.Count == 3)

            let rows = embedder.Embed([]string{"alpha", "beta", "gamma", "delta"})
            let index = JsonObject()
            index["vectors"] = Js.FromMatrix(rows)
            index["ids"] = Js.FromStrings([]string{"a", "b", "c", "d"})
            let registered = send("POST", "indexes", Js.Write(index))
            let handle = if registered.Item1 == 200 {
                Js.Str(Js.Parse(registered.Item2)!!["index_ref"]) ?? ""
            } else {
                ""
            }
            check("POST /indexes", handle.Length == 64)

            let question = send(
                "POST",
                "questions/triage",
                "{\"type\": \"index_apply\", \"instructions\": \"Which group?\", \"options\": [\"first\", \"second\"]}"
            )
            let reference = if question.Item1 == 200 {
                Js.Str(Js.Parse(question.Item2)!!["question_ref"]) ?? ""
            } else {
                ""
            }
            check("POST /questions/{name}", reference.Length == 64)

            let stream = send("POST", "index-apply/$handle", "{\"question_ref\": \"$reference\", \"batch_size\": 3}")
            var streamed = 0
            if stream.Item1 == 200 {
                for line in stream.Item2.Split('\n', StringSplitOptions.RemoveEmptyEntries) {
                    streamed += Js.Arr(Js.Parse(line)!!["rows"])!!.Count
                }
            }
            check("POST /index-apply/{handle} (NDJSON)", streamed == 4)

            let logits = StringBuilder("{\"logits\": [")
            let targets = StringBuilder("\"targets\": [")
            let rng = Rng(5)
            for i in 0 ... 200 {
                let target = rng.NextInt(2)
                let sep = if i > 0 {
                    ", "
                } else {
                    ""
                }
                logits.Append("$sep[${rng.NextNormal() + if target == 0 {
                    1.5
                } else {
                    0.0
                }}, ${rng.NextNormal()}]")
                targets.Append("$sep$target")
            }
            let calibration = send("PUT", "calibrations/triage", logits.ToString() + "], " + targets.ToString() + "]}")
            check(
                "PUT /calibrations/{family}",
                calibration.Item1 == 200 && (Js.Num(Js.Parse(calibration.Item2)!!["temperature"]) ?? 0.0) > 0
            )
            let scoped = JsonObject()
            let scopedQuestion = JsonObject()
            scopedQuestion["family"] = "triage"
            scopedQuestion["instructions_vec"] = Js.FromVector(rows[0])
            scopedQuestion["instructions"] = "Choose a triage option"
            let scopedOptions = JsonArray()
            for i in 0 ... 2 {
                let option = JsonObject()
                option["label"] = "$i"
                option["text"] = "Triage option $i"
                option["vector"] = Js.FromVector(rows[i])
                Js.Add(scopedOptions, option)
            }
            scopedQuestion["options"] = scopedOptions
            let scopedStates = JsonArray()
            let scopedTargets = JsonArray()
            for i in 0 ... 200 {
                let state = [64]float32
                state[0] = 1.0F
                state[1] = float32(i + 1)
                Js.Add(scopedStates, Js.FromVector(state))
                Js.Add(scopedTargets, JsonValue.Create(i % 2))
            }
            scoped["question"] = Js.Clone(scopedQuestion)
            scoped["states"] = scopedStates
            scoped["targets"] = scopedTargets
            scoped["method"] = "none"
            let scopedFit = send("PUT", "calibrations/triage", Js.Write(scoped))
            check(
                "PUT scoped calibration",
                scopedFit.Item1 == 200 && Js.Bool(Js.Parse(scopedFit.Item2)!!["installed"]) == true
            )
            check("GET scoped calibration", send("GET", "calibrations/triage", nil).Item1 == 200)
            scopedQuestion["type"] = "index_apply"
            let scopedStream = send("POST", "index-apply/$handle", Js.Write(scopedQuestion))
            let firstLine = scopedStream.Item2.Split('\n', StringSplitOptions.RemoveEmptyEntries)
            check(
                "scoped index stream",
                scopedStream.Item1 == 200 && firstLine.Length > 0 && Js.Str(
                    Js.Parse(firstLine[0])!!["rows"]!![0]!!["calibration_method"]
                ) == "none"
            )
            check("DELETE /calibrations/{family}", send("DELETE", "calibrations/triage", nil).Item1 == 200)

            let batch = send("POST", "decide-batch", "{\"states\": [], \"questions\": {}}")
            check("POST /decide-batch rejects empty input", batch.Item1 == 422 && batch.Item2.Contains("\"code\""))
            check("PUT /families/{name} validates input", send("PUT", "families/topics", "{}").Item1 >= 400)
            check("DELETE /indexes/{handle}", send("DELETE", "indexes/$handle", nil).Item1 == 200)
            check("DELETE /indexes/{handle} again is 404", send("DELETE", "indexes/$handle", nil).Item1 == 404)
            check("invalid JSON is rejected", send("POST", "indexes", "{").Item2.Contains("request_json"))

            let origin = HttpRequestMessage(HttpMethod.Get, "health")
            origin.Headers.Add("Origin", "http://evil.example")
            let originStatus = int32(client.Send(origin).StatusCode)
            check("foreign Origin is rejected", originStatus == 403)
            // HttpListener answers unmatched Host headers itself; close that connection so it is not reused.
            let foreign = HttpRequestMessage(HttpMethod.Get, "health")
            foreign.Headers.Host = "example.com"
            foreign.Headers.ConnectionClose = true
            let foreignStatus = int32(client.Send(foreign).StatusCode)
            check("foreign Host is rejected", foreignStatus == 400 || foreignStatus == 404)

            check("quickstart", Js.Str(Quickstart.Run()["answer"]) == "account")
        } catch (e Exception) {
            output.WriteLine("  FAIL  ${e.GetType().Name}: ${e.Message}")
            failures += 1
        } finally {
            server.Stop()
            if Directory.Exists(home) {
                Directory.Delete(home, true)
            }
        }
        output.WriteLine(
            if failures == 0 {
                "self-test passed"
            } else {
                "self-test failed: $failures check(s)"
            }
        )
        return if failures == 0 {
            0
        } else {
            1
        }
    }
}
