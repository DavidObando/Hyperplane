// NativeAOT parity smoke for Hyperplane. Exercises the core library without downloads and prints a
// deterministic summary; CI diffs the `dotnet run` (JIT) output against the NativeAOT binary's output.
using System.Globalization;
using System.Reflection;
using System.Text.Json.Nodes;
using Hyperplane;

if (args is ["--native-reader-identity", var modelPath, var runtimePath])
{
    var device = Cider.Native.LlamaDeviceOptions.ExplicitCpu();
    device.NativeLibraryPath = Path.GetFullPath(runtimePath);
    using var reader = Hyperplane.Cider.CiderEmbedder.FromGguf(Path.GetFullPath(modelPath), device: device, nCtx: 128);
    var identity = reader.ReaderIdentity!;
    Console.WriteLine(Js.Write(identity.ToJson()));
    return identity.Complete ? 0 : 1;
}

if (args.Length > 0)
{
    if (args[0] is "--help" or "-h")
    {
        Console.WriteLine("Usage: Hyperplane.AotSmoke [--native-reader-identity <model> <runtime>]");
        return 0;
    }
    Console.Error.WriteLine($"Unknown argument: {args[0]}");
    return 2;
}

const int Dims = 64;
var failures = 0;

void Line(string name, string value) => Console.WriteLine($"{name}: {value}");

void Check(string name, bool ok)
{
    Console.WriteLine($"check {name}: {(ok ? "ok" : "FAIL")}");
    if (!ok)
    {
        failures++;
    }
}

string F(double v) => v.ToString("0.000000", CultureInfo.InvariantCulture);

string Canon(JsonNode? node) => CanonicalJson.Serialize(node);

// Removes wall-clock fields so reports can be compared between runs.
JsonNode? Stable(JsonNode? node)
{
    var copy = Js.Clone(node);
    void Strip(JsonNode? n)
    {
        if (n is JsonObject o)
        {
            foreach (var key in o.Select(kv => kv.Key).ToArray())
            {
                if (key is "seconds" or "elapsed" or "elapsed_seconds" or "fit_seconds")
                {
                    o.Remove(key);
                }
                else
                {
                    Strip(o[key]);
                }
            }
        }
        else if (n is JsonArray a)
        {
            foreach (var item in a)
            {
                Strip(item);
            }
        }
    }
    Strip(copy);
    return copy;
}

float[] Cluster(Rng rng, int center, double noise)
{
    var v = new float[Dims];
    for (var j = 0; j < Dims; j++)
    {
        v[j] = (float)(rng.NextNormal() * noise);
    }
    v[center] += 1f;
    v[(center + 7) % Dims] += 0.5f;
    return VectorMath.Normalize(v);
}

Console.WriteLine("hyperplane aot smoke");

// 1. Canonical JSON (sorted keys, Python float repr, unicode) and its SHA-256.
var canonical = Js.Parse("{\"b\": [1, 2.5, 1e-7, 1e21], \"a\": {\"z\": null, \"y\": true, \"x\": \"caf\\u00e9 \\u2603\"}, \"c\": -0.0}");
Line("canonical", Canon(canonical));
Line("canonical.sha256", CanonicalJson.Sha256(canonical));
Line("canonical.spaced", CanonicalJson.Serialize(Js.Parse("{\"k\": [1, {\"j\": 2}]}"), true));
var exactNumbers = Js.Parse("{\"seed\":9007199254740993,\"zero\":-0.0}")!;
var exactRoundTrip = Js.Parse(Canon(exactNumbers))!;
Check("canonical numbers retain int64 and signed zero",
    Js.Int64(exactRoundTrip["seed"]) == 9007199254740993L &&
    double.IsNegative(Js.Num(exactRoundTrip["zero"])!.Value));
var exactWritten = Js.Parse(Js.Write(exactNumbers))!;
Check("JSON writer retains exact parsed numbers",
    Js.Int64(exactWritten["seed"]) == 9007199254740993L &&
    double.IsNegative(Js.Num(exactWritten["zero"])!.Value) &&
    Js.Int64(Js.Parse("9007199254740993.0")) == 9007199254740993L);

// 2. Deterministic embedder.
var embedder = new DeterministicEmbedder(Dims);
using (var coalescing = new CoalescingEmbedder(embedder, 2, 4, 0))
{
    var vectors = coalescing.Embed(new[] { "one", "two", "three" });
    Check("coalescing reader", vectors.Length == 3 && vectors.All(v => v.Length == Dims));
}
var embedded = embedder.Embed(new[] { "alpha", "beta", "The invoice is overdue" });
Line("embed.profile", embedder.Profile.Id);
Line("embed.sha256", Hashing.Sha256Hex(Hashing.Float32Bytes(embedded)));
Line("embed.norms", string.Join(",", embedded.Select(r => F(VectorMath.Norm(r)))));
Line("embed.cos(alpha,beta)", F(VectorMath.Dot(embedded[0], embedded[1])));

var fakeBackend = new AotEmbeddingBackend();
using var cider = new Hyperplane.Cider.CiderEmbedder(fakeBackend, fakeBackend.Provenance);
var cachedCider = new CachedEmbedder(cider);
var ciderRows = cachedCider.EmbedWithInfo(new[] { "one", "two", "one" });
Check("Cider unknown token info and cache", ciderRows.Length == 3 && ciderRows[0].Info == null &&
    ciderRows[0].Vector.SequenceEqual(ciderRows[2].Vector) && cachedCider.Hits == 1);
var metadataBackend = new AotEmbeddingBackend(true);
using var packedCider = new Hyperplane.Cider.CiderEmbedder(metadataBackend, metadataBackend.Provenance,
    promptPrefix: "q: ", options: new Cider.EmbeddingOptions { MaxSequencesPerBatch = 8 });
using (var packedBatch = new CoalescingEmbedder(packedCider, 2, 8, 1000))
{
    var first = packedBatch.EmbedWithInfoAsync(new[] { "one" });
    var second = packedBatch.EmbedWithInfoAsync(new[] { "two" });
    Check("Cider packed metadata", first.GetAwaiter().GetResult()[0].Info == new EmbeddingInfo(6, true) &&
        second.GetAwaiter().GetResult()[0].Info == new EmbeddingInfo(6, true) &&
        packedCider.Profile != cider.Profile &&
        EmbeddingKeys.Key(packedCider.Profile, "one") != EmbeddingKeys.Key(cider.Profile, "one"));
    var liveCache = new CachedEmbedder(packedBatch);
    liveCache.EmbedWithInfo(new[] { "one" });
    packedCider.Dispose();
    bool invalidHitRejected = false;
    try { liveCache.Embed(new[] { "one" }); }
    catch (ObjectDisposedException) { invalidHitRejected = true; }
    Check("Cider cached live validation", invalidHitRejected);
}
var explicitPathRejected = false;
try
{
    using var invalid = Hyperplane.Cider.CiderEmbedder.FromGguf(
        "relative.gguf", device: Cider.Native.LlamaDeviceOptions.ExplicitCpu());
}
catch (ArgumentException)
{
    explicitPathRejected = true;
}
Check("Cider explicit factory", explicitPathRejected);
string? positionalParameter = null;
try
{
    // Compiles only while the positional integer binds to the packing overload, not the threads one.
    using var invalid = Hyperplane.Cider.CiderEmbedder.FromGguf("missing.gguf", 0);
}
catch (ArgumentOutOfRangeException e)
{
    positionalParameter = e.ParamName;
}
Check("Cider positional packing", positionalParameter == "maxSequencesPerBatch");

// 3. Synthetic CosineAbstentionHead and a safetensors round trip.
var head = new CosineAbstentionHead(0.0625, 0.125, Dims, 8);
var headRng = new Rng(11);
for (var i = 0; i < head.W1.Length; i++)
{
    head.W1[i] = (float)(headRng.NextNormal() * 0.05);
}
for (var i = 0; i < head.Hidden; i++)
{
    head.B1[i] = (float)(headRng.NextNormal() * 0.05);
    head.W2[i] = (float)(headRng.NextNormal() * 0.05);
}
head.B2 = 0.01f;
var encoded = SafeTensors.Encode(head.ToTensors());
var decoded = CosineAbstentionHead.FromTensors(SafeTensors.Parse(encoded));
Line("safetensors.bytes", encoded.Length.ToString(CultureInfo.InvariantCulture));
Line("safetensors.sha256", Hashing.Sha256Hex(encoded));
var question = embedder.Embed(new[] { "Which team?" })[0];
var options = embedder.Embed(new[] { "billing", "support", "sales" });
var direct = head.Logits(embedded[2], question, options);
var reloaded = decoded.Logits(embedded[2], question, options);
Line("head.logits", string.Join(",", direct.Select(F)));
Check("safetensors round trip preserves logits", direct.SequenceEqual(reloaded) && decoded.HasNoneMlp);
var prepared = head.Prepare(question, options);
Line("head.probabilities", string.Join(",", prepared.Probabilities(new[] { embedded[0], embedded[2] })[1].Select(F)));
var heuristic = HeadBundle.Heuristic(Dims);
Check("heuristic head has no MLP", heuristic.IsHeuristic && !heuristic.Head.HasNoneMlp);

var headDir = Path.Combine(Directory.GetCurrentDirectory(), "aot-head-" + Guid.NewGuid().ToString("N"));
Directory.CreateDirectory(headDir);
try
{
    var configBytes = System.Text.Encoding.UTF8.GetBytes(
        $"{{\"reader\":{{\"id\":\"{Venn1.ReaderId}\",\"revision\":\"{Venn1.ReaderRevision}\",\"dimensions\":768}},\"baseline\":{{\"temperature\":0.5,\"none_logit\":0.1}},\"choice_temperature\":1.2}}");
    var weightBytes = SafeTensors.Encode(new CosineAbstentionHead(0.5, 0.1, 768, 2).ToTensors());
    var configHash = Hashing.Sha256Hex(configBytes);
    var weightHash = Hashing.Sha256Hex(weightBytes);
    File.WriteAllBytes(Path.Combine(headDir, "config.json"), configBytes);
    File.WriteAllBytes(Path.Combine(headDir, "universal.safetensors"), weightBytes);
    File.WriteAllText(Path.Combine(headDir, "manifest.json"),
        $"{{\"sha256\":{{\"config.json\":\"{configHash}\",\"universal.safetensors\":\"{weightHash}\"}}}}");
    var loaded = HeadBundle.Load(headDir);
    var loadedService = new DecisionService(loaded);
    Check("loaded head provenance", loadedService.HeadDirectory == headDir &&
        loadedService.HeadConfigSha256 == configHash && loadedService.HeadWeightsSha256 == weightHash);
    loaded.Head.W2[0] = 1;
    Check("loaded head provenance snapshots mutation", loadedService.HeadWeightsSha256 == weightHash &&
        new DecisionService(loaded).HeadWeightsSha256 is null);
}
finally
{
    Directory.Delete(headDir, true);
}

// 4. Decisions API (`/api/alpha/decisions` shape) through DecisionService.
var bundle = new HeadBundle(null, head, HeadBundle.ChoiceTemperatureDefault, head.Temperature, head.NoneIntercept, false);
var diagnostics = new List<DecisionDiagnostic>();
var service = new DecisionService(bundle, embedder, diagnostics: diagnostics.Add);
var featureTag = new VectorTag(service.Profile.Id, service.Revision, "features", Dims, new[] { "host" });
var featureState = new JsonObject
{
    ["vector"] = Js.FromVector(new float[Dims]),
    ["tag"] = featureTag.ToJson(),
};
var featureValue = service.Vector(featureState);
Check("tagged zero feature", featureValue.Tag!.Equals(featureTag) && VectorMath.Norm(featureValue.Rows[0]) == 0);
var featureIndex = service.RegisterIndex(
    new JsonObject { ["vectors"] = Js.FromMatrix(new[] { new float[Dims] }), ["tag"] = featureTag.ToJson() },
    Js.Parse("[\"zero\"]"));
service.Index(featureIndex).Tag!.Fields[0] = "changed";
var featureStore = new InMemoryOutcomeStore(featureTag);
featureTag.Fields[0] = "changed";
Check("feature tags detached", service.Index(featureIndex).Tag!.Fields[0] == "host"
    && featureStore.Tag.Fields[0] == "host");
using (var cancel = new CancellationTokenSource())
using (var started = new ManualResetEventSlim())
using (var finished = new ManualResetEventSlim())
using (var release = new ManualResetEventSlim())
{
    var gate = typeof(DecisionService).GetField("gate", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(service)!;
    Exception? failure = null;
    var worker = new Thread(() =>
    {
        started.Set();
        try { service.DeleteIndex(featureIndex, cancel.Token); }
        catch (Exception e) { failure = e; }
        finished.Set();
        release.Wait();
    }) { IsBackground = true };
    bool blocked;
    Monitor.Enter(gate);
    try
    {
        worker.Start();
        blocked = started.Wait(TimeSpan.FromSeconds(5)) &&
            SpinWait.SpinUntil(() => (worker.ThreadState & System.Threading.ThreadState.WaitSleepJoin) != 0,
                TimeSpan.FromSeconds(5));
        cancel.Cancel();
    }
    finally { Monitor.Exit(gate); }
    try
    {
        var canceled = finished.Wait(TimeSpan.FromSeconds(5)) && failure is OperationCanceledException;
        var read = Task.Run(() => service.IndexCount);
        var released = read.Wait(TimeSpan.FromSeconds(5)) && read.Result == 1;
        Check("defer releases lock on cancellation", blocked && canceled && released);
        if (!released) throw new InvalidOperationException("The index lock was not released.");
    }
    finally
    {
        release.Set();
        worker.Join(TimeSpan.FromSeconds(5));
    }
}
Check("packaged index lock cleanup", service.IndexCount == 1 && service.DeleteIndex(featureIndex)
    && service.IndexCount == 0 && !service.DeleteIndex(featureIndex));
var request = Js.Parse(
    "{\"model\": \"" + service.Profile.Id + "\", \"state\": \"The invoice is overdue\", \"questions\": {"
    + "\"kind\": {\"type\": \"choice\", \"instructions\": \"Topic?\", \"criteria\": {\"billing\": \"Money\", \"support\": \"Help\", \"other\": null}},"
    + "\"urgency\": {\"type\": \"score\", \"instructions\": \"How urgent?\", \"criteria\": [\"low\", \"high\"]},"
    + "\"late\": {\"type\": \"noul\", \"instructions\": \"Is it late?\"}}}");
var api = DecisionsApi.Decide(service, request);
Line("decisions.answers", Canon(api["answers"]));

// 5. Native decide: Choice over vector options plus an IndexApply stream over a registered index.
var stateRng = new Rng(5);
var choice = new JsonObject
{
    ["type"] = "Choice",
    ["instructions_vec"] = Js.FromVector(question),
    ["options"] = new JsonArray(
        new JsonObject { ["label"] = "billing", ["vector"] = Js.FromVector(options[0]) },
        new JsonObject { ["label"] = "support", ["vector"] = Js.FromVector(options[1]) },
        new JsonObject { ["label"] = "sales", ["vector"] = Js.FromVector(options[2]) }),
};
var native = service.Decide(new JsonObject
{
    ["state"] = new JsonObject { ["vector"] = Js.FromVector(options[0]) },
    ["questions"] = new JsonObject { ["q"] = Js.Clone(choice) },
});
Line("decide.choice", Canon(native["answers"]));
var diagnostic = diagnostics.Last(e => e.Kind == "calibration");
Check("diagnostics scorer identity", diagnostic.Status == "inactive" &&
    diagnostic.ScorerIdentity == Js.Str(native["answers"]!["q"]!["scorer_identity"]));
Line("diagnostics.head", diagnostics.First(e => e.Kind == "head").ScorerIdentity!);

var rows = new float[40][];
var ids = new string[rows.Length];
var labels = new JsonArray();
for (var i = 0; i < rows.Length; i++)
{
    rows[i] = Cluster(stateRng, i % 2 == 0 ? 3 : 20, 0.05);
    ids[i] = $"row-{i:D2}";
    labels.Add((JsonNode?)JsonValue.Create(i % 2 == 0 ? "east" : "west"));
}
var handle = service.RegisterIndex(Js.FromMatrix(rows), Js.FromStrings(ids), labels);
Line("index.handle", handle);
var questionRef = service.RegisterQuestion(new JsonObject
{
    ["type"] = "IndexApply",
    ["instructions_vec"] = Js.FromVector(question),
    ["options"] = Js.Clone(choice["options"]),
});
Line("question.handle", questionRef);
var typedRef = service.RegisterQuestion(new JsonObject
{
    ["type"] = "Choice",
    ["instructions_vec"] = Js.FromVector(question),
    ["options"] = Js.Clone(choice["options"]),
});
var typedRequest = new JsonObject
{
    ["state"] = Js.FromVector(rows[0]),
    ["questions"] = new JsonObject { ["q"] = new JsonObject { ["question_ref"] = typedRef } },
};
Check("typed decision matches JSON", Canon(service.Decide(rows[0], typedRef)) == Canon(service.Decide(typedRequest)));
var streamed = service.StreamIndex(handle, new JsonObject { ["question_ref"] = questionRef, ["batch_size"] = 16 }).ToArray();
var streamedRows = streamed.Sum(l => Js.Arr(Js.Parse(l)!["rows"])!.Count);
Line("index_apply.lines", streamed.Length.ToString(CultureInfo.InvariantCulture));
Line("index_apply.sha256", Hashing.Sha256Hex(string.Concat(streamed)));
Check("index_apply streams every row", streamedRows == rows.Length);
using (var cancellation = new CancellationTokenSource())
{
    using var chunks = service.StreamIndex(handle,
        new JsonObject { ["question_ref"] = questionRef, ["batch_size"] = 1 }, cancellation.Token).GetEnumerator();
    Check("cancelable stream starts", chunks.MoveNext());
    cancellation.Cancel();
    var stopped = false;
    try { chunks.MoveNext(); }
    catch (OperationCanceledException) { stopped = true; }
    Check("stream honors cancellation", stopped);
    Check("stream restores caller context", service.Embed(new[] { "unrelated" }).Length == 1);
}

var calibrationQuestion = new JsonObject
{
    ["family"] = "aot-cal",
    ["instructions_vec"] = Js.FromVector(question),
    ["options"] = new JsonArray(
        new JsonObject { ["label"] = "a", ["vector"] = Js.FromVector(options[0]) },
        new JsonObject { ["label"] = "b", ["vector"] = Js.FromVector(options[1]) }),
};
var calibrationStates = new float[400][];
var calibrationTargets = new JsonArray();
for (var i = 0; i < 200; i++)
{
    var calibrationState = Cluster(stateRng, i % 2 == 0 ? 3 : 20, 0.05);
    calibrationStates[2 * i] = calibrationState;
    calibrationStates[2 * i + 1] = calibrationState.ToArray();
    calibrationTargets.Add((JsonNode?)JsonValue.Create(0));
    calibrationTargets.Add((JsonNode?)JsonValue.Create(1));
}
var calibrationReport = service.RegisterScopedCalibration("aot-cal", new JsonObject
{
    ["question"] = Js.Clone(calibrationQuestion),
    ["method"] = "platt",
    ["states"] = Js.FromMatrix(calibrationStates),
    ["targets"] = calibrationTargets,
    ["target_accuracy"] = 0.0,
});
Check("scoped Platt installed", Js.Bool(calibrationReport["installed"]) == true);
Line("scoped.platt.slope", F(Js.Num(calibrationReport["slope"])!.Value));
var calibratedQuestion = (JsonObject)Js.Clone(calibrationQuestion)!;
calibratedQuestion["type"] = "IndexApply";
var calibratedFirst = Js.Parse(service.StreamIndex(handle, calibratedQuestion).First())!["rows"]![0]!;
Check("scoped calibration reaches stream", Js.Str(calibratedFirst["calibration_method"]) == "platt");
Line("scoped.probability", F(Js.Num(calibratedFirst["probabilities"]!["a"])!.Value));

// 6. Geometric questions: NearestReference, SetMembership, PopulationShift.
JsonObject Geometric(JsonNode state, JsonObject q) =>
    (JsonObject)service.Decide(new JsonObject { ["state"] = state, ["questions"] = new JsonObject { ["g"] = q } })["answers"]!["g"]!;

var probe = Cluster(new Rng(99), 3, 0.05);
var nearest = Geometric(new JsonObject { ["vector"] = Js.FromVector(probe) },
    new JsonObject { ["type"] = "NearestReference", ["index_ref"] = handle, ["k"] = 3 });
Line("nearest", Canon(nearest));
Check("nearest reference picks east", Js.Str(nearest["answer"]) == "east");

var members = Js.FromMatrix(rows.Where((_, i) => i % 2 == 0).ToArray());
var inside = Geometric(new JsonObject { ["vector"] = Js.FromVector(probe) },
    new JsonObject { ["type"] = "SetMembership", ["members"] = new JsonObject { ["vectors"] = members } });
var outside = Geometric(new JsonObject { ["vector"] = Js.FromVector(Cluster(new Rng(98), 40, 0.05)) },
    new JsonObject { ["type"] = "SetMembership", ["members"] = new JsonObject { ["vectors"] = Js.Clone(members) } });
Line("set_membership.inside", Canon(inside));
Line("set_membership.outside", Canon(outside));
Check("set membership separates clusters", Js.Bool(inside["answer"]) == true && Js.Bool(outside["answer"]) == false);

var popA = Enumerable.Range(0, 24).Select(_ => Cluster(stateRng, 3, 0.1)).ToArray();
var popB = Enumerable.Range(0, 24).Select(_ => Cluster(stateRng, 30, 0.1)).ToArray();
var shift = Geometric(new JsonObject { ["vectors"] = Js.FromMatrix(popA) },
    new JsonObject { ["type"] = "PopulationShift", ["batch_b"] = new JsonObject { ["vectors"] = Js.FromMatrix(popB) } });
Line("population_shift", Canon(shift));
Check("population shift detected", Js.Bool(shift["shifted"]) == true);
var membership = SpaceOps.Membership(probe, rows);
Line("space.membership", $"{membership.IsMember},{F(membership.Distance)},{F(membership.ReferenceCutoff)}");

// 7. Outcome store + OutcomeService decide batch.
var tag = new VectorTag("experimental:smoke", "0123456789abcdef0123456789abcdef01234567", "unit", 4);
var store = new InMemoryOutcomeStore(tag);
store.Add("a1", "a", new float[] { 1, 0, 0, 0 }, 1.0);
store.Add("a2", "a", new float[] { 0.9f, 0.1f, 0, 0 }, 3.0);
store.Add("b1", "b", new float[] { 1, 0.05f, 0, 0 }, 0.5);
store.Add("b2", "b", new float[] { 0, 1, 0, 0 }, 9.0);
var outcomes = new OutcomeService(1);
var storeHandle = outcomes.RegisterStore(store);
var batch = outcomes.DecideBatch(
    new JsonArray(new JsonObject { ["vector"] = Js.FromVector(new float[] { 1, 0, 0, 0 }), ["tag"] = tag.ToJson() }),
    new JsonObject
    {
        ["pick"] = new JsonObject
        {
            ["type"] = "nearest_outcome",
            ["store"] = storeHandle,
            ["options"] = Js.FromStrings(new[] { "a", "b" }),
            ["k"] = 2,
            ["min_support"] = 1,
        },
    },
    null,
    new Rng(3));
var pick = batch["results"]![0]!["answers"]!["pick"]!;
Line("outcomes.store.handle_length", storeHandle.Length.ToString(CultureInfo.InvariantCulture));
Line("outcomes.pick", Canon(Stable(pick)));
Check("outcome decide batch answers b", Js.Str(pick["answer"]) == "b");

// 8. Family fits: linear choice and ridge regression on small synthetic data.
var familyTag = new VectorTag("experimental:smoke", "0123456789abcdef0123456789abcdef01234567", "unit", Dims);
var fitRng = new Rng(17);
var centers = new[] { 2, 18, 33 };
var familyLabels = new[] { "red", "green", "blue" };
var familyOptions = centers.Select(c => Cluster(new Rng(c), c, 0.0)).ToArray();
var x = new double[60][];
var y = new int[x.Length];
var targets = new double[x.Length];
for (var i = 0; i < x.Length; i++)
{
    y[i] = i % 3;
    x[i] = Cluster(fitRng, centers[y[i]], 0.08).Select(v => (double)v).ToArray();
    targets[i] = 10.0 * y[i] + fitRng.NextNormal() * 0.1;
}
var linear = LinearChoiceFamily.Fit("colors", familyTag, x, y, familyLabels, familyOptions, 0, null, null, 3, null, null, new[] { 1.0 });
var scorer = linear.Bind(question, familyLabels, familyOptions);
var predicted = x.Select(r => r.Select(v => (float)v).ToArray())
    .Select(r => scorer.Logits(r))
    .Select(l => Array.IndexOf(l, l.Take(3).Max()))
    .ToArray();
var accuracy = predicted.Zip(y).Count(p => p.First == p.Second) / (double)y.Length;
Line("linear.labels", string.Join(",", linear.Labels));
Line("linear.train_accuracy", F(accuracy));
Line("linear.weights.sha256", Hashing.Sha256Hex(Hashing.Float64Bytes(linear.W.SelectMany(r => r).Concat(linear.B).ToArray())));
Line("linear.identity", linear.Identity ?? "<unavailable>");
Line("linear.training.sha256", Js.Str(linear.Report["training_sha256"]) ?? "<unavailable>");
Check("linear family separates clusters", accuracy == 1.0);

var trainingRows = new JsonArray();
for (var i = 0; i < x.Length; i++)
    Js.Add(trainingRows, new JsonObject { ["state"] = Js.FromVector(x[i].Select(v => (float)v).ToArray()), ["label"] = familyLabels[y[i]] });
var trainingOptions = new JsonArray();
for (var i = 0; i < familyLabels.Length; i++)
    Js.Add(trainingOptions, new JsonObject { ["label"] = familyLabels[i], ["vector"] = Js.FromVector(familyOptions[i]) });
var registered = service.RegisterFamily("colors", new JsonObject
{
    ["form"] = "linear",
    ["examples"] = trainingRows,
    ["options"] = Js.Clone(trainingOptions),
    ["instructions_vec"] = Js.FromVector(question),
    ["cv"] = Js.Parse("{\"folds\":2,\"max_epochs\":3}"),
});
Line("registered.training.sha256", Js.Str(registered["training_sha256"]) ?? "<unavailable>");
var registeredFamily = service.Family("colors")!;
Check("registered family binds reader and prompt",
    Js.Str(registeredFamily.Report["embedding_profile"]!["reader"]) == embedder.Profile.Reader &&
    Js.Str(registeredFamily.Report["embedding_profile"]!["prompt"]) == embedder.Profile.Prompt);
var hotter = new DecisionService(
    new HeadBundle(null, head, bundle.ChoiceTemperature * 4, head.Temperature, head.NoneIntercept, false), embedder);
hotter.CommitFamily(registeredFamily);
var noulRequest = new JsonObject
{
    ["state"] = Js.FromVector(x[0].Select(v => (float)v).ToArray()),
    ["questions"] = new JsonObject
    {
        ["q"] = new JsonObject
        {
            ["type"] = "Noul",
            ["family"] = "colors",
            ["instructions_vec"] = Js.FromVector(question),
            ["options"] = Js.Clone(trainingOptions),
        },
    },
};
var coldNoul = service.Decide(noulRequest)["answers"]!["q"]!;
var hotNoul = hotter.Decide(noulRequest)["answers"]!["q"]!;
Check("family Noul scorer binds choice temperature",
    Js.Str(coldNoul["family_identity"]) == Js.Str(hotNoul["family_identity"]) &&
    Js.Str(coldNoul["scorer_identity"]) != Js.Str(hotNoul["scorer_identity"]));

var regression = RegressionFamily.Fit("price", familyTag, x, targets, "ridge", 0, null, 3);
var prices = regression.Head.Predict(new[] { x[0], x[1], x[2] });
Line("regression.form", regression.Form);
Line("regression.checksum", regression.Head.Checksum());
Line("regression.identity", regression.Identity ?? "<unavailable>");
Line("regression.training.sha256", Js.Str(regression.Report["training_sha256"]) ?? "<unavailable>");
Line("regression.predict", string.Join(",", prices.Select(F)));
Check("regression recovers targets", Math.Abs(prices[2] - 20.0) < 2.0);
var regressionRows = new[] { x[0].Select(v => (float)v).ToArray() };
var fittedAnswer = service.RegressionAnswers(regression, regressionRows, null, default)[0];
regression.Head.Coef![0] += 0.5;
var editedAnswer = service.RegressionAnswers(regression, regressionRows, null, default)[0];
var fittedProvenance = Js.Str(fittedAnswer["family_provenance"]);
var editedProvenance = Js.Str(editedAnswer["family_provenance"]);
Line("regression.answer.provenance", $"{fittedProvenance},{editedProvenance}");
Check("edited regression loses fitted provenance",
    fittedProvenance == "fitted" && editedProvenance == "caller" &&
    Js.Str(fittedAnswer["family_identity"]) != Js.Str(editedAnswer["family_identity"]));

// Pointwise fit uses disjoint mixed-label context groups, then scores a new candidate.
var pointContexts = new List<float[]>();
var pointCandidates = new List<float[]>();
var pointLabels = new List<int>();
var pointGroups = new List<string>();
for (var g = 0; g < 24; g++)
{
    for (var label = 0; label < 2; label++)
    {
        var context = new float[Dims];
        context[0] = 1;
        context[1] = (g + 1) * 0.01f;
        var candidate = new float[Dims];
        candidate[0] = label == 1 ? 1 : -1;
        candidate[1] = (g + 1) * 0.01f;
        pointContexts.Add(context);
        pointCandidates.Add(candidate);
        pointLabels.Add(label);
        pointGroups.Add($"group-{g}");
    }
}
var pointwise = PointwiseFamily.Fit("pointwise", service.TextTag, pointContexts.ToArray(),
    pointCandidates.ToArray(), pointLabels.ToArray(), pointGroups.ToArray());
var newContext = (float[])pointContexts[0].Clone();
newContext[1] = 0.25f;
var newPositive = (float[])pointCandidates[1].Clone();
var newNegative = (float[])pointCandidates[0].Clone();
newPositive[1] = newNegative[1] = 0.25f;
var positiveProbability = pointwise.Probability(newContext, newPositive);
var negativeProbability = pointwise.Probability(newContext, newNegative);
Check("pointwise unseen scoring", positiveProbability > negativeProbability);
Line("pointwise.probabilities", $"{F(negativeProbability)},{F(positiveProbability)}");
service.CommitFamily(pointwise);
var pointQuestion = new JsonObject
{
    ["type"] = "Rank",
    ["family"] = "pointwise",
    ["context"] = Js.FromVector(newContext),
    ["ids"] = Js.FromStrings(new[] { "negative", "positive" })
};
var pointRequest = new JsonObject
{
    ["state"] = Js.FromMatrix(new[] { newNegative, newPositive }),
    ["questions"] = new JsonObject { ["q"] = pointQuestion }
};
var pointResult = service.Decide(pointRequest)["answers"]!["q"]!;
Check("pointwise rank order", Js.Str(pointResult["rows"]![0]!["id"]) == "positive" &&
    Js.Str(pointResult["family_identity"]) == pointwise.Identity);
var pointDir = Path.Combine(Directory.GetCurrentDirectory(), "aot-pointwise-" + Guid.NewGuid().ToString("N"));
Directory.CreateDirectory(pointDir);
try
{
    var path = Path.Combine(pointDir, "family");
    var manifest = pointwise.Save(path);
    var restored = PointwiseFamily.Load(manifest, path);
    Check("pointwise persistence", restored.Identity == pointwise.Identity &&
        restored.Probability(newContext, newPositive) == positiveProbability);
}
finally
{
    Directory.Delete(pointDir, true);
}

// 9. Event history/temperature calibration on synthetic logits.
var calRng = new Rng(5);
var calLogits = new double[200][];
var calTargets = new int[calLogits.Length];
for (var i = 0; i < calLogits.Length; i++)
{
    calTargets[i] = calRng.NextInt(2);
    calLogits[i] = new[] { calRng.NextNormal() + (calTargets[i] == 0 ? 1.5 : 0.0), calRng.NextNormal() };
}
Line("calibration.temperature", F(TemperatureCalibration.Fit(calLogits, calTargets)));

Console.WriteLine(failures == 0 ? "aot smoke passed" : $"aot smoke failed: {failures} check(s)");
return failures == 0 ? 0 : 1;

sealed class AotEmbeddingBackend(bool reportTokens = false) : Cider.IEmbeddingBackend
{
    public Cider.EmbeddingProvenance Provenance { get; } =
        new("aot", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            Cider.EmbeddingPooling.Mean, true, 2);

    public Cider.EmbeddingBatchResult Embed(string[] texts, Cider.EmbeddingOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new Cider.EmbeddingBatchResult
        {
            Embeddings = texts.Select(_ => new[] { 1f, 0f }).ToArray(),
            Dimensions = 2,
            Provenance = Provenance,
            RowTokens = reportTokens ? texts.Select(t => new Cider.EmbeddingRowTokens(t.Length, Math.Min(2, t.Length))).ToArray() : null,
            PromptTokens = reportTokens ? texts.Sum(t => Math.Min(2, t.Length)) : 0
        };
    }
}
