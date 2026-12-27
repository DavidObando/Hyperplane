package Hyperplane.Tests

import Cider
import Cider.Native
import Hyperplane
import Hyperplane.Cider
import System
import System.Collections.Generic
import System.IO
import System.Text.Json.Nodes
import Xunit

@Collection("Cider environment")
public class CiderRuntimeIdentityTests {
    private func Cpu() LlamaPlacement -> LlamaPlacement("auto", nil, 0, [0]LlamaDeviceInfo, nil)

    private func Identity(fingerprint string, threads string = "2/4") ReaderIdentity -> ReaderIdentity(
        "digest",
        "last",
        8,
        fingerprint,
        "cpu",
        128,
        128,
        "truncate",
        "",
        true,
        "packing=1/threads=$threads"
    )

    @Fact
    public func PlacementRequiresAnExplicitRegisteredBackend() {
        let cpu = []NativeBackendFile{NativeBackendFile("CPU", nil)}
        let vulkan = []NativeBackendFile{NativeBackendFile("Vulkan", nil)}
        Assert.True(NativeRuntimeFingerprint.MatchesPlacement(Cpu(), cpu))
        Assert.False(NativeRuntimeFingerprint.MatchesPlacement(Cpu(), vulkan))
        let unknown = LlamaPlacement("auto", nil, -1, [0]LlamaDeviceInfo, nil, true)
        Assert.False(NativeRuntimeFingerprint.MatchesPlacement(unknown, cpu))
        let device = LlamaDeviceInfo("Vulkan1", "GPU", "Vulkan", LlamaDeviceKind.Gpu, 0L, 0L, IntPtr.Zero)
        let gpu = LlamaPlacement("auto", nil, -1, []LlamaDeviceInfo{device}, nil)
        Assert.True(NativeRuntimeFingerprint.MatchesPlacement(gpu, vulkan))
        Assert.False(NativeRuntimeFingerprint.MatchesPlacement(gpu, cpu))
    }

    @Fact
    public func LoadedRuntimeBindsDiskCachePersistedFamilyAndStrictIndexStream() {
        let home = Path.Combine(Environment.CurrentDirectory, "cider-runtime-" + Guid.NewGuid().ToString("N"))
        try {
            let runtime = "cider-native-runtime/v1/b13696/6530e17ae/" + Hashing.Sha256Hex("runtime")
            let otherRuntime = "cider-native-runtime/v1/b13696/6530e17ae/" + Hashing.Sha256Hex("other")
            let identity = Identity(runtime)
            Assert.True(identity.Complete)
            let directory = Path.Combine(home, "cache")
            let reader = IdentifiedReader(identity)
            let first = CachedEmbedder(reader, directory: directory)
            Assert.True(first.PersistsToDisk)
            first.Embed([]string{"query"})
            CachedEmbedder(reader, directory: directory).Embed([]string{"query"})
            Assert.Equal(1, reader.Calls)
            for changed in[]ReaderIdentity{Identity(otherRuntime), Identity(runtime, "4/4"), Identity(runtime, "2/8")} {
                let other = IdentifiedReader(changed)
                CachedEmbedder(other, directory: directory).Embed([]string{"query"})
                Assert.Equal(1, other.Calls)
            }
            let examples = JsonArray()
            for i in 0 ... 30 {
                let row = JsonObject()
                row["state"] = "text $i"
                row["price"] = float64(i % 3)
                Js.Add(examples, row)
            }
            let body = Js.Parse(
                `{"objective":"regress","target":"price","alphas":[1],"cv":{"folds":2,"repeats":1}}`
            )!!.AsObject()
            body["examples"] = examples
            let service = DecisionService(HeadBundle.Heuristic(8), reader, home)
            let report = service.RegisterFamily("price", body)
            let reopened = DecisionService(HeadBundle.Heuristic(8), reader, home)
            Assert.Equal(Js.Str(report["identity"]), reopened.Family("price")!!.Identity)
            let question = Js.Parse(`{"type":"Score","family":"price","require_reader_match":true}`)!!.AsObject()
            let state = Js.Parse(`{"texts":["query"]}`)
            let ids = Js.Parse(`["id"]`)
            let index = reopened.RegisterIndex(state, ids)
            let stream = List[string](reopened.StreamIndex(index, question))
            let actual = Js.Parse(stream[0])!!["rows"]!![0]!!["reader_identity"]
            Assert.True(JsonNode.DeepEquals(identity.ToJson(), actual))
            let changed = IdentifiedReader(Identity(otherRuntime))
            let mismatch = DecisionService(HeadBundle.Heuristic(8), changed, home)
            let otherIndex = mismatch.RegisterIndex(state, ids)
            Assert.Equal(
                "reader_identity_mismatch",
                Assert.Throws[ContractError](() -> List[string](mismatch.StreamIndex(otherIndex, question))).Code
            )
        } finally {
            if Directory.Exists(home) {
                Directory.Delete(home, true)
            }
        }
    }

    @GgufFact
    public func FactoryThreadCountsReachTheRuntimeAndIdentity() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let device = LlamaDeviceOptions.ExplicitCpu()
        using let single = CiderEmbedder.FromGguf(path, threads: 1, device: device, nCtx: 128U)
        Assert.EndsWith("/threads=1/1", single.ReaderIdentity!!.BackendConfiguration!!)
        using let packed = CiderEmbedder.FromGguf(
            path,
            threads: 1,
            threadsBatch: 2,
            device: device,
            maxSequencesPerBatch: 2,
            nCtx: 128U
        )
        Assert.EndsWith("/threads=1/2", packed.ReaderIdentity!!.BackendConfiguration!!)
        using let standard = CiderEmbedder.FromGguf(path, device: device, nCtx: 128U)
        using let zero = CiderEmbedder.FromGguf(path, threads: 0, device: device, nCtx: 128U)
        Assert.Equal(standard.ReaderIdentity, zero.ReaderIdentity)
    }

    @GgufFact
    public func NativeCpuSmoke() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let expected = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_CIDER_BUILD")
        let directory = Path.Combine(Environment.CurrentDirectory, "native-cache-" + Guid.NewGuid().ToString("N"))
        try {
            using let reader = CiderEmbedder.FromGguf(
                path,
                device: LlamaDeviceOptions.ExplicitCpu(),
                nCtx: 128U,
                pooling: EmbeddingPooling.Last
            )
            let identity = reader.ReaderIdentity!!
            Assert.Equal("cpu", identity.Device)
            Assert.DoesNotContain(path, Js.Write(identity.ToJson()))
            if let build = expected {
                Assert.True(identity.Complete, Js.Write(identity.ToJson()))
                Assert.StartsWith("cider-native-runtime/v1/$build/", identity.Backend!!)
                Assert.Contains("/capacity=", identity.BackendConfiguration!!)
                Assert.Contains("/threads=", identity.BackendConfiguration!!)
            }
            let cache = CachedEmbedder(reader, directory: directory)
            Assert.Equal(identity.Complete, cache.PersistsToDisk)
            let vector = cache.Embed([]string{"query"})[0]
            Assert.Equal(reader.Profile.Dimensions, vector.Length)
            let calls = reader.NativeEvaluations
            Assert.True(calls > 0L)
            let reopened = CachedEmbedder(reader, directory: directory)
            Assert.Equal(vector, reopened.Embed([]string{"query"})[0])
            Assert.Equal(identity.Complete, reader.NativeEvaluations == calls)
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }
}
