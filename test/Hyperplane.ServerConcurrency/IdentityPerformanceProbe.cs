using System.Diagnostics;
using System.Text.Json.Nodes;
using Hyperplane;

internal static class IdentityPerformanceProbe
{
    public static void Run(string headDirectory)
    {
        var bundle = HeadBundle.Load(headDirectory);
        var service = new DecisionService(bundle);
        int d = service.Dimensions;
        var vectors = Enumerable.Range(0, 3).Select(i =>
        {
            var vector = new float[d];
            vector[i] = 1;
            return vector;
        }).ToArray();
        var labels = new[] { "red", "green", "blue" };
        var family = new LinearChoiceFamily(
            "linear", service.TextTag, labels, vectors,
            vectors.Select(v => v.Select(x => (double)x).ToArray()).ToArray(),
            new double[labels.Length], 1, false, new JsonObject());
        service.CommitFamily(family);

        JsonObject Request(string? name)
        {
            var options = new JsonArray();
            for (var i = 0; i < labels.Length; i++)
                options.Add(new JsonObject { ["label"] = labels[i], ["vector"] = Js.FromVector(vectors[i]) });
            var question = new JsonObject
            {
                ["type"] = "Choice", ["options"] = options, ["instructions_vec"] = Js.FromVector(vectors[0])
            };
            if (name is not null) question["family"] = name;
            return new JsonObject
            {
                ["state"] = Js.FromVector(vectors[0]),
                ["questions"] = new JsonObject { ["q"] = question }
            };
        }

        foreach (var (name, request) in new[]
                 {
                     ("generic", Request(null)), ("generic-calibrated", Request(null)), ("linear", Request("linear"))
                 })
        {
            if (name == "generic-calibrated") service.SetCalibration("", "Choice", 1.0);
            for (var i = 0; i < 100; i++) service.Decide(request);
            const int iterations = 500;
            var allocated = GC.GetAllocatedBytesForCurrentThread();
            var watch = Stopwatch.StartNew();
            for (var i = 0; i < iterations; i++) service.Decide(request);
            watch.Stop();
            Console.WriteLine($"{name}: {watch.Elapsed.TotalMilliseconds / iterations:F3} ms/decision, " +
                              $"{(GC.GetAllocatedBytesForCurrentThread() - allocated) / iterations} bytes/decision");
            watch.Restart();
            Parallel.For(0, 4, _ => { for (var i = 0; i < 125; i++) service.Decide(request); });
            watch.Stop();
            Console.WriteLine($"{name}: {500_000.0 / watch.Elapsed.TotalMilliseconds:F1} decisions/s, 4 workers");
        }
    }
}
