using System.Diagnostics;
using System.Text.Json.Nodes;
using Cider.Native;
using Hyperplane;
using Hyperplane.Cider;

if (args.Length != 2)
    throw new ArgumentException("Usage: DecisionThroughput <gguf> <device-name>");

using var inner = CiderEmbedder.FromGguf(args[0], LlamaDeviceOptions.ExplicitGpu(args[1]), nCtx: 2048);
using var batch = new CoalescingEmbedder(inner, 4, 32, 5);
var serialized = new DecisionService(HeadBundle.Heuristic(inner.Profile.Dimensions), inner);
var coalesced = new DecisionService(HeadBundle.Heuristic(inner.Profile.Dimensions), batch);
var d = inner.Profile.Dimensions;
float[] vector(int index) { var v = new float[d]; v[index] = 1; return v; }
var q = new JsonObject
{
    ["instructions_vec"] = Js.FromVector(vector(0)),
    ["options"] = new JsonArray(
        new JsonObject { ["label"] = "a", ["vector"] = Js.FromVector(vector(0)) },
        new JsonObject { ["label"] = "b", ["vector"] = Js.FromVector(vector(1)) })
};
var reference = serialized.RegisterQuestion(q);
if (reference != coalesced.RegisterQuestion(q)) throw new Exception("Question identities differ");
var texts = new[] { "A quiet walk near the river.", "A small bird flew across the park.",
    "The team finished its work today.", "The weather is cold and rainy." }
    .Select(text => string.Concat(Enumerable.Repeat(text + " ", 8))).ToArray();
JsonObject request(int i) => new()
{
    ["state"] = texts[i],
    ["questions"] = new JsonObject { ["q"] = new JsonObject { ["question_ref"] = reference } }
};

void run(string label, DecisionService service)
{
    const int workers = 4, perWorker = 50;
    using var ready = new CountdownEvent(workers);
    using var go = new ManualResetEventSlim();
    var jobs = Enumerable.Range(0, workers).Select(i => Task.Factory.StartNew(() =>
    {
        var input = request(i);
        ready.Signal();
        go.Wait();
        for (int j = 0; j < perWorker; j++)
        {
            var answer = service.Decide(input)["answers"]!["q"]!;
            if (answer["token_count"] is null) throw new Exception("Missing token metadata");
        }
    }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();
    ready.Wait();
    var clock = Stopwatch.StartNew();
    go.Set();
    Task.WaitAll(jobs);
    clock.Stop();
    Console.WriteLine($"{label}: {workers * perWorker} decisions, {clock.Elapsed.TotalSeconds:F3} s, " +
                      $"{workers * perWorker / clock.Elapsed.TotalSeconds:F2} decisions/s");
}

Console.WriteLine($"profile={inner.Profile.Id}, reader={inner.ReaderIdentity?.Backend}, device={inner.ReaderIdentity?.Device}, dimensions={d}");
serialized.Decide(request(0));
coalesced.Decide(request(0));
run("warmup-serialized", serialized);
run("warmup-coalesced", coalesced);
run("serialized-1", serialized);
run("coalesced-1", coalesced);
run("coalesced-2", coalesced);
run("serialized-2", serialized);
