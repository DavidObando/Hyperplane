package Hyperplane.Tests

import Hyperplane
import Hyperplane.Cider
import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Text.Json.Nodes
import System.Threading
import Xunit

public class IdentifiedReader : IEmbedder, IReaderIdentity {
    private let inner DeterministicEmbedder = DeterministicEmbedder(8)
    public let Identity ReaderIdentity
    public var Calls int32 = 0

    public init(identity ReaderIdentity) {
        Identity = identity
    }
    public prop Profile EmbedderProfile -> inner.Profile
    public prop ReaderIdentity ReaderIdentity? -> Identity

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        Calls += 1
        return inner.Embed(texts, cancellationToken)
    }
}

public class ChangingIdentifiedReader : IEmbedder, IReaderIdentity {
    private let inner DeterministicEmbedder = DeterministicEmbedder(8)
    public var Identity ReaderIdentity
    public var Calls int32 = 0
    public var SwitchOnCall int32 = 0
    public var NextIdentity ReaderIdentity? = nil

    public init(identity ReaderIdentity) {
        Identity = identity
    }
    public prop Profile EmbedderProfile -> inner.Profile
    public prop ReaderIdentity ReaderIdentity? -> Identity

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        Calls += 1
        let vectors = inner.Embed(texts, cancellationToken)
        if Calls == SwitchOnCall {
            if let next = NextIdentity {
                Identity = next
            }
        }
        return vectors
    }
}

public class ReaderIdentityTests {
    private func ProcessKey(backend string) string {
        let start = ProcessStartInfo("dotnet")
        start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "Hyperplane.ServerConcurrency.dll"))
        start.ArgumentList.Add("--reader-key")
        start.ArgumentList.Add(backend)
        start.UseShellExecute = false
        start.RedirectStandardOutput = true
        start.RedirectStandardError = true
        using let process = Process.Start(start)!!
        try {
            let output = process.StandardOutput.ReadToEndAsync()
            let error = process.StandardError.ReadToEndAsync()
            Assert.True(process.WaitForExit(30000))
            Assert.True(process.ExitCode == 0, error.GetAwaiter().GetResult())
            return output.GetAwaiter().GetResult().Trim()
        } finally {
            if !process.HasExited {
                process.Kill(true)
            }
        }
    }

    private func Identity(
        backend string = "cpu",
        device string = "cpu",
        context int32 = 2048,
        truncation string = "truncate",
        prefix string = "query: ",
        batch int32 = 2048
    ) ReaderIdentity {
        return ReaderIdentity("0123456789abcdef", "last", 8, backend, device, context, batch, truncation, prefix, true)
    }

    @Fact
    public func IdentitySeparatesReaderConfigurationsAndNotPaths() {
        let cpu = Identity()
        let gpu = Identity("vulkan", "Vulkan1")
        let sameGpu = Identity("vulkan", "Vulkan1")
        Assert.Equal(EmbeddingKeys.ReaderKey(gpu, "hello"), EmbeddingKeys.ReaderKey(sameGpu, "hello"))
        Assert.Equal(EmbeddingKeys.ReaderKey(gpu, "hello"), ProcessKey("vulkan"))
        Assert.Equal(ProcessKey("vulkan"), ProcessKey("vulkan"))
        Assert.NotEqual(EmbeddingKeys.ReaderKey(cpu, "hello"), EmbeddingKeys.ReaderKey(gpu, "hello"))
        for variant in[]ReaderIdentity{
            Identity(context: 1024),
            Identity(truncation: "reject"),
            Identity(prefix: "other"),
            Identity(batch: 128)
        } {
            Assert.NotEqual(EmbeddingKeys.ReaderKey(cpu, "hello"), EmbeddingKeys.ReaderKey(variant, "hello"))
        }
        Assert.NotEqual(
            EmbeddingKeys.ReaderKey(cpu, "hello"),
            EmbeddingKeys.ReaderKey(
                ReaderIdentity("another", "last", 8, "cpu", "cpu", 2048, 2048, "truncate", "query: ", true),
                "hello"
            )
        )
        Assert.NotEqual(
            EmbeddingKeys.ReaderKey(cpu, "hello"),
            EmbeddingKeys.ReaderKey(
                ReaderIdentity("0123456789abcdef", "mean", 8, "cpu", "cpu", 2048, 2048, "truncate", "query: ", false),
                "hello"
            )
        )
        let runtimeV1 = Identity("cider-native-runtime/0.1.34/llama.cpp/cpu")
        let runtimeV2 = Identity("cider-native-runtime/0.1.35/llama.cpp/cpu")
        let legacyRuntime = Identity("cider-native-0.1.34/llama.cpp/cpu")
        Assert.NotEqual(runtimeV1, runtimeV2)
        Assert.NotEqual(EmbeddingKeys.ReaderKey(runtimeV1, "hello"), EmbeddingKeys.ReaderKey(runtimeV2, "hello"))
        Assert.False(legacyRuntime.Complete)
        let packed8 = ReaderIdentity(
            "0123456789abcdef",
            "last",
            8,
            nil,
            "cpu",
            2048,
            2048,
            "truncate",
            "",
            true,
            "packing=8/capability=True"
        )
        let packed16 = ReaderIdentity(
            "0123456789abcdef",
            "last",
            8,
            nil,
            "cpu",
            2048,
            2048,
            "truncate",
            "",
            true,
            "packing=16/capability=True"
        )
        Assert.False(packed8.Complete)
        Assert.NotEqual(EmbeddingKeys.ReaderKey(packed8, "hello"), EmbeddingKeys.ReaderKey(packed16, "hello"))
        Assert.Equal("packing=8/capability=True", Js.Str(packed8.ToJson()["backend_configuration"]))
        let a = CiderEmbedder(
            FakeCiderBackend(Cider.EmbeddingProvenance("/a/model.gguf", "digest", Cider.EmbeddingPooling.Last, true, 8))
        )
        let b = CiderEmbedder(
            FakeCiderBackend(
                Cider.EmbeddingProvenance("/b/renamed.gguf", "digest", Cider.EmbeddingPooling.Last, true, 8)
            )
        )
        Assert.Equal(a.Profile, b.Profile)
        Assert.Equal(Js.Write(a.ReaderIdentity!!.ToJson()), Js.Write(b.ReaderIdentity!!.ToJson()))
        Assert.False(a.ReaderIdentity!!.Complete)
        Assert.True(Js.IsNull(a.ReaderIdentity!!.ToJson()["backend"]))
        let asserted = CiderEmbedder(
            FakeCiderBackend(
                Cider.EmbeddingProvenance(
                    "/a/model.gguf",
                    "digest",
                    Cider.EmbeddingPooling.Last,
                    true,
                    Venn1.Dimensions
                )
            ),
            assertVenn1: true
        )
        Assert.Equal(Venn1.Profile, asserted.Profile)
        Assert.Equal(Hashing.Sha256Hex("digest"), asserted.ReaderIdentity!!.ModelDigest)
        Assert.Equal(CiderEmbedder.Venn1PromptPrefix, asserted.ReaderIdentity!!.PromptPrefix)
    }

    @Fact
    public func CompleteReadersShareDiskButUnknownReadersDoNot() {
        let directory = Path.Combine(Environment.CurrentDirectory, "identity-cache-" + Guid.NewGuid().ToString("N"))
        try {
            let a = IdentifiedReader(Identity("vulkan", "Vulkan1"))
            let b = IdentifiedReader(Identity("vulkan", "Vulkan1"))
            let cpu = IdentifiedReader(Identity())
            CachedEmbedder(a, directory: directory).Embed([]string{"hello"})
            CachedEmbedder(b, directory: directory).Embed([]string{"hello"})
            CachedEmbedder(cpu, directory: directory).Embed([]string{"hello"})
            Assert.Equal(1, a.Calls)
            Assert.Equal(0, b.Calls)
            Assert.Equal(1, cpu.Calls)
            let unknown = CountingReader()
            CachedEmbedder(unknown, directory: directory).Embed([]string{"hello"})
            CachedEmbedder(unknown, directory: directory).Embed([]string{"hello"})
            Assert.Equal(2, unknown.SyncCalls)
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func IncompleteReadersNeverCreateDiskCache() {
        let directory = Path.Combine(
            Environment.CurrentDirectory,
            "incomplete-identity-cache-" + Guid.NewGuid().ToString("N")
        )
        try {
            let incomplete = ReaderIdentity("0123456789abcdef", "last", 8, nil, "cpu", 2048, 2048, "truncate", "", true)
            let first = IdentifiedReader(incomplete)
            let second = IdentifiedReader(incomplete)
            CachedEmbedder(first, directory: directory).Embed([]string{"hello"})
            CachedEmbedder(second, directory: directory).Embed([]string{"hello"})
            Assert.Equal(1, first.Calls)
            Assert.Equal(1, second.Calls)
            Assert.False(Directory.Exists(directory))
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func RegressionFromTextIndexesKeepsOriginalReaderProvenance() {
        let cpu = IdentifiedReader(Identity())
        let gpu = IdentifiedReader(Identity("vulkan", "Vulkan1"))
        let first = DecisionService(HeadBundle.Heuristic(8), cpu)
        let second = DecisionService(HeadBundle.Heuristic(8), gpu)
        let texts = JsonArray()
        let ids = JsonArray()
        let outcomes = JsonArray()
        for i in 0 ... 30 {
            Js.Add(texts, JsonValue.Create("text $i"))
            Js.Add(ids, JsonValue.Create("id $i"))
            Js.Add(outcomes, JsonValue.Create(float64(i % 3)))
        }

        let state = JsonObject()
        state["texts"] = texts
        let firstIndex = first.RegisterIndex(state, ids, outcomes)
        let secondIndex = second.RegisterIndex(state, ids, outcomes)
        Assert.NotEqual(firstIndex, secondIndex)
        let body = Js.Parse(
            "{\"objective\":\"regress\",\"alphas\":[1],\"cv\":{\"folds\":2,\"repeats\":1}}"
        )!!.AsObject()
        body["from_store"] = firstIndex
        let cpuFamily = first.RegisterFamily("price", body)
        body["from_store"] = secondIndex
        let gpuFamily = second.RegisterFamily("price", body)
        Assert.Equal(Js.Str(cpuFamily["training_sha256"]), Js.Str(gpuFamily["training_sha256"]))
        Assert.NotEqual(Js.Str(cpuFamily["identity"]), Js.Str(gpuFamily["identity"]))
        Assert.Equal("cpu", Js.Str(cpuFamily["reader_identity"]!!["backend"]))
        Assert.Equal("vulkan", Js.Str(gpuFamily["reader_identity"]!!["backend"]))
        let indexedRequest = Js.Parse(
            "{\"state\":{\"index_ref\":\"$firstIndex\"},\"questions\":{\"q\":{\"type\":\"Score\",\"family\":\"price\"}}}"
        )
        Assert.Equal("cpu", Js.Str(first.Decide(indexedRequest)["answers"]!!["q"]!!["reader_identity"]!!["backend"]))
        let stream = List[string](
            first.StreamIndex(firstIndex, Js.Parse("{\"type\":\"Score\",\"family\":\"price\"}")!!.AsObject())
        )
        Assert.Equal("cpu", Js.Str(Js.Parse(stream[0])!!["rows"]!![0]!!["reader_identity"]!!["backend"]))
        let nearest = Js.Parse(
            "{\"state\":[1,0,0,0,0,0,0,0],\"questions\":{\"q\":{\"type\":\"NearestReference\",\"index_ref\":\"$firstIndex\"}}}"
        )
        Assert.Equal("cpu", Js.Str(first.Decide(nearest)["answers"]!!["q"]!!["reader_identity"]!!["backend"]))

        let withoutIdentity = DecisionService(HeadBundle.Heuristic(8), DeterministicEmbedder(8))
        body["from_store"] = withoutIdentity.RegisterIndex(state, ids, outcomes)
        Assert.True(Js.IsNull(withoutIdentity.RegisterFamily("unknown", body)["reader_identity"]))
        let vectors = Js.FromMatrix(
            cpu.Embed(
                []string{
                    "text 0",
                    "text 1",
                    "text 2",
                    "text 3",
                    "text 4",
                    "text 5",
                    "text 6",
                    "text 7",
                    "text 8",
                    "text 9",
                    "text 10",
                    "text 11",
                    "text 12",
                    "text 13",
                    "text 14",
                    "text 15",
                    "text 16",
                    "text 17",
                    "text 18",
                    "text 19",
                    "text 20",
                    "text 21",
                    "text 22",
                    "text 23",
                    "text 24",
                    "text 25",
                    "text 26",
                    "text 27",
                    "text 28",
                    "text 29"
                }
            )
        )
        let vectorOnly = DecisionService(HeadBundle.Heuristic(8), profile: cpu.Profile)
        body["from_store"] = vectorOnly.RegisterIndex(vectors, ids, outcomes)
        Assert.True(Js.IsNull(vectorOnly.RegisterFamily("vectors", body)["reader_identity"]))
        let apiRequest = Js.Parse(
            "{\"model\":\"${cpu.Profile.Id}\",\"state\":{\"vector\":[1,0,0,0,0,0,0,0]},\"questions\":{\"q\":{\"type\":\"score\",\"family\":\"vectors\"}}}"
        )
        let api = DecisionsApi.Decide(vectorOnly, apiRequest)["answers"]!!["q"]!!
        Assert.True(Js.IsNull(api["hyperplane"]!!["reader_identity"]))
        Assert.True(Js.IsNull(api["venn"]!!["reader_identity"]))
    }

    @Fact
    public func TextIndexKeepsItsReaderEvenIfProviderLaterChanges() {
        let reader = ChangingIdentifiedReader(Identity())
        let service = DecisionService(HeadBundle.Heuristic(8), reader)
        let texts = JsonArray()
        let ids = JsonArray()
        let outcomes = JsonArray()
        for i in 0 ... 30 {
            Js.Add(texts, JsonValue.Create("text $i"))
            Js.Add(ids, JsonValue.Create("id $i"))
            Js.Add(outcomes, JsonValue.Create(float64(i % 3)))
        }
        let state = JsonObject()
        state["texts"] = texts
        let cpuIndex = service.RegisterIndex(state, ids, outcomes)
        reader.Identity = Identity("vulkan", "Vulkan1")
        let gpuIndex = service.RegisterIndex(state, ids, outcomes)
        Assert.NotEqual(cpuIndex, gpuIndex)
        let body = Js.Parse(
            "{\"objective\":\"regress\",\"from_store\":\"$cpuIndex\",\"alphas\":[1],\"cv\":{\"folds\":2,\"repeats\":1}}"
        )!!.AsObject()
        let report = service.RegisterFamily("price", body)
        Assert.Equal("cpu", Js.Str(report["reader_identity"]!!["backend"]))
    }

    @Fact
    public func TextFamilyAndAnswersCarryReaderIdentityWithoutClaimingVectorProvenance() {
        let home = Path.Combine(Environment.CurrentDirectory, "identity-family-" + Guid.NewGuid().ToString("N"))
        try {
            let cpu = IdentifiedReader(Identity())
            let gpu = IdentifiedReader(Identity("vulkan", "Vulkan1"))
            let service = DecisionService(HeadBundle.Heuristic(8), cpu, home)
            let other = DecisionService(HeadBundle.Heuristic(8), gpu)
            let examples = JsonArray()
            for i in 0 ... 30 {
                let row = JsonObject()
                row["state"] = "text $i"
                row["price"] = float64(i % 3)
                Js.Add(examples, row)
            }
            let body = JsonObject()
            body["objective"] = "regress"
            body["target"] = "price"
            body["examples"] = examples
            body["alphas"] = Js.Parse("[1]")
            body["cv"] = Js.Parse("{\"folds\":2,\"repeats\":1}")
            let first = service.RegisterFamily("price", body)
            let second = other.RegisterFamily("price", body)
            Assert.Equal(Js.Str(first["training_sha256"]), Js.Str(second["training_sha256"]))
            Assert.NotEqual(Js.Str(first["identity"]), Js.Str(second["identity"]))
            Assert.Equal("cpu", Js.Str(first["reader_identity"]!!["backend"]))
            let reopened = DecisionService(HeadBundle.Heuristic(8), cpu, home)
            Assert.Equal(Js.Str(first["identity"]), reopened.Family("price")!!.Identity)
            let vectorOnly = DecisionService(HeadBundle.Heuristic(8), home: home, profile: cpu.Profile)
            Assert.Equal(Js.Str(first["identity"]), vectorOnly.Family("price")!!.Identity)
            let request = Js.Parse(
                "{\"state\":\"hello\",\"questions\":{\"q\":{\"type\":\"Score\",\"family\":\"price\"}}}"
            )!!.AsObject()
            let answer = reopened.Decide(request)
            Assert.Equal("cpu", Js.Str(answer["answers"]!!["q"]!!["reader_identity"]!!["backend"]))
            Assert.Equal("cpu", Js.Str(answer["model"]!!["reader_identity"]!!["backend"]))
            let apiRequest = Js.Parse(
                "{\"model\":\"${cpu.Profile.Id}\",\"state\":\"hello\",\"questions\":{\"q\":{\"type\":\"choice\",\"instructions\":\"topic\",\"criteria\":{\"a\":\"a\",\"b\":\"b\"}}}}"
            )
            let apiAnswer = DecisionsApi.Decide(reopened, apiRequest)["answers"]!!["q"]!!
            Assert.Equal("cpu", Js.Str(apiAnswer["hyperplane"]!!["reader_identity"]!!["backend"]))
            Assert.Equal("cpu", Js.Str(apiAnswer["venn"]!!["reader_identity"]!!["backend"]))
            let path = Path.Combine(home, "registry", "families", Hashing.Sha256Hex("price") + ".json")
            let manifest = Js.Parse(File.ReadAllText(path))!!
            Assert.Equal("hyperplane-family-identity-v3", Js.Str(manifest["identity_format"]))
            manifest["reader_identity"]!!["backend"] = "tampered"
            File.WriteAllText(path, Js.Write(manifest))
            let afterTampering = DecisionService(HeadBundle.Heuristic(8), cpu, home)
            Assert.Null(afterTampering.Family("price"))
            for i in 0 ... examples.Count {
                examples[i]!!["state"] = Js.FromVector(cpu.Embed([]string{"text $i"})[0])
            }
            let vectorReport = service.RegisterFamily("vectors", body)
            Assert.True(Js.IsNull(vectorReport["reader_identity"]))
        } finally {
            if Directory.Exists(home) {
                Directory.Delete(home, true)
            }
        }
    }
}
