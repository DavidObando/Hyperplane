using System.Diagnostics;
using System.Globalization;
using System.Text.Json.Nodes;
using Cider.Native;
using Hyperplane;
using Hyperplane.Cider;

if (args.Length is < 2 or > 7)
    throw new ArgumentException("Usage: DecisionThroughput <gguf> <device-name> [pairs=4] [decisions-per-worker=20] [words] [workers] [batch:delay-ms]");
int pairs = args.Length > 2 ? int.Parse(args[2], CultureInfo.InvariantCulture) : 4;
int perWorker = args.Length > 3 ? int.Parse(args[3], CultureInfo.InvariantCulture) : 20;
int[] wordSizes = args.Length > 4 ? [int.Parse(args[4], CultureInfo.InvariantCulture)] : [8, 32, 96];
int[] workerCounts = args.Length > 5 ? [int.Parse(args[5], CultureInfo.InvariantCulture)] : [4, 8];
var settings = args.Length > 6 ? [args[6].Split(':').Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToArray()] :
    new[] { new[] { 4, 1 }, new[] { 8, 5 } };
if (pairs < 1 || perWorker < 1 || wordSizes.Any(n => n < 1) || workerCounts.Any(n => n < 1) ||
    settings.Any(s => s.Length != 2 || s[0] is < 1 or > 64 || s[1] is < 0 or > 1000))
    throw new ArgumentOutOfRangeException(nameof(args));

var device = args[1] == "cpu" ? LlamaDeviceOptions.ExplicitCpu() : LlamaDeviceOptions.ExplicitGpu(args[1]);
using var inner = CiderEmbedder.FromGguf(args[0], device);
using var packed = new CiderEmbedder(inner.Backend, null, false, null, null, null, new Cider.EmbeddingOptions
{
    TruncateToContext = true, MaxSequencesPerBatch = 16
}, false, 2048);
var measured = new CountingReader(inner);
var bulkMeasured = new CountingReader(packed);
var serialized = new DecisionService(HeadBundle.Heuristic(inner.Profile.Dimensions), measured);
int d = inner.Profile.Dimensions;
float[] vector(int index) { var v = new float[d]; v[index] = 1; return v; }
var q = new JsonObject
{
    ["instructions_vec"] = Js.FromVector(vector(0)),
    ["options"] = new JsonArray(
        new JsonObject { ["label"] = "a", ["vector"] = Js.FromVector(vector(0)) },
        new JsonObject { ["label"] = "b", ["vector"] = Js.FromVector(vector(1)) })
};
var reference = serialized.RegisterQuestion(q);

// Four overlapping excerpts from a fixed, ordinary prose corpus. There is no embedding cache.
var corpus = """
The project team met on Monday to review the next release and agree on the remaining work. Several tasks
were completed ahead of schedule, while the documentation still needs a careful review before it is shared.
The manager asked everyone to note any risks and to give clear estimates for the final round of testing.
A customer wrote to explain that a recent delivery arrived later than expected, although the package was
undamaged and all of the items were present. The support team offered an apology and checked the tracking
history before suggesting a practical way to prevent the same problem on future orders.
The community garden is preparing for the spring planting season. Volunteers have cleared the paths,
repaired several raised beds, and collected seeds for vegetables and herbs. Anyone who wants to help can
join the group on Saturday morning, when tools and instructions will be available at the entrance.
Researchers compared several ways to measure air quality around busy streets and residential neighborhoods.
Their report describes the equipment, the time of each observation, and the limitations of a small sample.
They recommend collecting more measurements across different seasons before drawing wider conclusions.
The library has announced a series of evening workshops for people who want to learn basic digital skills.
Sessions will cover finding reliable information, protecting online accounts, and using common office tools.
Registration is free, and participants can borrow a computer for the duration of each workshop.
The maintenance crew inspected the bridge after a week of heavy rain. They found no immediate safety issue
but recommended replacing several worn components and checking the drainage channels again next month.
Local officials plan to publish a detailed schedule before any lanes are closed for the repair work.
""".Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);

string[] textsFor(int words) => Enumerable.Range(0, 4)
    .Select(i => string.Join(" ", Enumerable.Range(0, words).Select(j => corpus[(i * 43 + j) % corpus.Length])))
    .ToArray();
JsonObject request(string text, string questionReference) => new()
{
    ["state"] = text,
    ["questions"] = new JsonObject { ["q"] = new JsonObject { ["question_ref"] = questionReference } }
};

Measurement run(DecisionService service, CountingReader counter, string[] texts, int workers, string questionReference,
    int[] expectedTokens)
{
    counter.Reset();
    using var ready = new CountdownEvent(workers);
    using var go = new ManualResetEventSlim();
    var jobs = Enumerable.Range(0, workers).Select(i => Task.Factory.StartNew(() =>
    {
        var input = request(texts[i % texts.Length], questionReference);
        ready.Signal();
        go.Wait();
        for (int j = 0; j < perWorker; j++)
        {
            var answer = service.Decide(input)["answers"]!["q"]!;
            if (Js.Int(answer["token_count"]) != expectedTokens[i % texts.Length] ||
                Js.Bool(answer["truncated"]) != false)
                throw new Exception("Incorrect per-waiter token metadata");
        }
    }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();
    ready.Wait();
    var clock = Stopwatch.StartNew();
    go.Set();
    Task.WaitAll(jobs);
    clock.Stop();
    return counter.Snapshot(workers * perWorker, clock.Elapsed.TotalSeconds);
}

Console.WriteLine($"profile={inner.Profile.Id}; packed_profile={packed.Profile.Id}; prompt={inner.Profile.Prompt}; reader={inner.ReaderIdentity?.Backend}; device={inner.ReaderIdentity?.Device}; dimensions={d}");
Console.WriteLine($"pairs={pairs}; decisions/worker={perWorker}; four fixed prose excerpts; each run uses fresh dedicated workers; order alternates AB/BA; model load, question preparation, worker creation excluded; no cache");
Console.WriteLine($"native packing opt-in=16; runtime supports packing={((LlamaEmbedder)inner.Backend).SupportsMultiSequenceEvaluation}; identical native backend used sequentially by both services");
foreach (int words in wordSizes)
{
    string[] texts = textsFor(words);
    int[] tokenCounts = texts.Select(t =>
        Js.Int(serialized.Decide(request(t, reference))["answers"]!["q"]!["token_count"])!.Value).ToArray();
    foreach (int workers in workerCounts)
    foreach (var setting in settings)
    {
        int batchSize = setting[0], delay = setting[1];
        using var batch = new CoalescingEmbedder(bulkMeasured, batchSize, 64, delay);
        var coalesced = new DecisionService(HeadBundle.Heuristic(d), batch);
        var packedReference = coalesced.RegisterQuestion(q);
        var expected = inner.EmbedWithInfo(texts);
        var actual = packed.EmbedWithInfo(texts);
        double minimumCosine = expected.Zip(actual).Min(p => Cider.EmbeddingMath.CosineSimilarity(p.First.Vector, p.Second.Vector));
        for (int i = 0; i < texts.Length; i++)
            if (expected[i].Info != actual[i].Info || minimumCosine < 0.995)
                throw new Exception("Packed metadata or vectors differ beyond the supported tolerance");
        run(serialized, measured, texts, workers, reference, tokenCounts);
        run(coalesced, bulkMeasured, texts, workers, packedReference, tokenCounts);
        var a = new List<Measurement>();
        var b = new List<Measurement>();
        for (int i = 0; i < pairs; i++)
        {
            if (i % 2 == 0) { a.Add(run(serialized, measured, texts, workers, reference, tokenCounts)); b.Add(run(coalesced, bulkMeasured, texts, workers, packedReference, tokenCounts)); }
            else { b.Add(run(coalesced, bulkMeasured, texts, workers, packedReference, tokenCounts)); a.Add(run(serialized, measured, texts, workers, reference, tokenCounts)); }
        }
        string rates(List<Measurement> xs) => string.Join(",", xs.Select(x => x.Rate.ToString("F1", CultureInfo.InvariantCulture)));
        double averageRows(List<Measurement> xs) => (double)xs.Sum(x => x.Rows) / xs.Sum(x => x.Calls);
        double readerMs(List<Measurement> xs) => xs.Sum(x => x.ReaderSeconds) * 1000 / xs.Sum(x => x.Rows);
        double nativeRows(List<Measurement> xs) => (double)xs.Sum(x => x.Rows) / xs.Sum(x => x.NativeEvaluations);
        Console.WriteLine($"words={words}; tokens={string.Join(",", tokenCounts)}; workers={workers}; batch={batchSize}; delay_ms={delay}; " +
            $"serialized=[{rates(a)}]; coalesced=[{rates(b)}]; rows/call={averageRows(a):F2}/{averageRows(b):F2}; " +
            $"rows/native={nativeRows(a):F2}/{nativeRows(b):F2}; min_cosine={minimumCosine:F8}; " +
            $"reader_ms/row={readerMs(a):F2}/{readerMs(b):F2}; coalesced_batch_hist={string.Join(",", Enumerable.Range(1, batchSize).Select(n => $"{n}:{b.Sum(x => x.Histogram[n])}"))}");
    }
}

record Measurement(double Rate, long Rows, long Calls, double ReaderSeconds, long[] Histogram, long NativeEvaluations);

sealed class CountingReader(CiderEmbedder inner) : IEmbedderWithInfo, IEmbeddingInfoAvailability,
    IReaderIdentity, IReaderValidation
{
    long rows, calls, ticks, initialNativeEvaluations;
    readonly long[] histogram = new long[65];
    public EmbedderProfile Profile => inner.Profile;
    public ReaderIdentity? ReaderIdentity => (inner as IReaderIdentity)?.ReaderIdentity;
    public bool MayProvideEmbeddingInfo => (inner as IEmbeddingInfoAvailability)?.MayProvideEmbeddingInfo ?? true;
    public void ValidateReader() => inner.ValidateReader();

    T Measure<T>(string[] texts, Func<T> read)
    {
        Interlocked.Increment(ref calls);
        Interlocked.Add(ref rows, texts.Length);
        Interlocked.Increment(ref histogram[Math.Min(texts.Length, histogram.Length - 1)]);
        long start = Stopwatch.GetTimestamp();
        try { return read(); }
        finally { Interlocked.Add(ref ticks, Stopwatch.GetTimestamp() - start); }
    }

    public float[][] Embed(string[] texts, CancellationToken token = default) =>
        Measure(texts, () => inner.Embed(texts, token));
    public Task<float[][]> EmbedAsync(string[] texts, CancellationToken token = default) =>
        Task.Run(() => Embed(texts, token), token);
    public EmbeddingRow[] EmbedWithInfo(string[] texts, CancellationToken token = default) =>
        Measure(texts, () => inner.EmbedWithInfo(texts, token));
    public Task<EmbeddingRow[]> EmbedWithInfoAsync(string[] texts, CancellationToken token = default) =>
        Task.Run(() => EmbedWithInfo(texts, token), token);
    public void Reset() { rows = calls = ticks = 0; initialNativeEvaluations = inner.NativeEvaluations; Array.Clear(histogram); }
    public Measurement Snapshot(int decisions, double seconds) =>
        new(decisions / seconds, rows, calls, (double)ticks / Stopwatch.Frequency, (long[])histogram.Clone(),
            inner.NativeEvaluations - initialNativeEvaluations);
}
