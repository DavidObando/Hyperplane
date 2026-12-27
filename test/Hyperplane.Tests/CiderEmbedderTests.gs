package Hyperplane.Tests

import Cider
import Cider.Native
import Hyperplane
import Hyperplane.Cider
import System
import System.Diagnostics
import System.Globalization
import System.IO
import System.Linq
import System.Text.Json.Nodes
import System.Threading
import Xunit

public class GgufFactAttribute : FactAttribute {
    public init() {
        if String.IsNullOrEmpty(Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")) {
            Skip = "Set HYPERPLANE_TEST_GGUF to run native embedding integration tests"
        }
    }
}

public class VulkanGgufFactAttribute : FactAttribute {
    public init() {
        if String.IsNullOrEmpty(Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")) || String.IsNullOrEmpty(
            Environment.GetEnvironmentVariable("HYPERPLANE_TEST_VULKAN_DEVICE")
        ) {
            Skip = "Set HYPERPLANE_TEST_GGUF and HYPERPLANE_TEST_VULKAN_DEVICE for native Vulkan tests"
        }
    }
}

public class NativeRuntimePairFactAttribute : FactAttribute {
    public init() {
        if String.IsNullOrEmpty(Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")) || String.IsNullOrEmpty(
            Environment.GetEnvironmentVariable("HYPERPLANE_TEST_RUNTIME_OLD")
        ) ||
            String.IsNullOrEmpty(Environment.GetEnvironmentVariable("HYPERPLANE_TEST_RUNTIME_NEW")) {
            Skip = "Set HYPERPLANE_TEST_GGUF and HYPERPLANE_TEST_RUNTIME_OLD/NEW for runtime comparison"
        }
    }
}

// A Cider embedding backend that serves vectors from a fixed table (or hash-seeded ones), with fixed provenance.
public class FakeCiderBackend : IEmbeddingBackend, ITokenCountingBackend, IDisposable {
    public let Table JsonObject?
    public var Provenance EmbeddingProvenance
    public var RowDimensions int32
    public var Calls int32 = 0
    public var LastTexts[]string = [0]string
    public var Disposed bool = false
    public var DisposeCount int32 = 0
    public var RowOverride[]?float32 = nil
    public var LastOptions EmbeddingOptions? = nil
    public var LastToken CancellationToken
    public var DuringEmbed Action? = nil
    public var RowTokens[]?EmbeddingRowTokens = nil
    public var PromptTokens int32 = 0
    public prop ContextWindowTokens int32 -> 1000
    public func CountTokens(text string, addSpecial bool = false, parseSpecial bool = true) int32 -> text.Length

    public init(provenance EmbeddingProvenance, table JsonObject? = nil) {
        Provenance = provenance
        Table = table
        RowDimensions = provenance.Dimensions
    }

    public func Embed(
        texts[]string,
        options EmbeddingOptions? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) EmbeddingBatchResult {
        Calls += 1
        LastToken = cancellationToken
        if let action = DuringEmbed {
            action()
        }
        LastTexts = texts
        LastOptions = options
        let rows = [texts.Length][]float32
        for i in 0 ... texts.Length {
            rows[i] = if let row = RowOverride {
                row
            } else if let t = Table && t.ContainsKey(texts[i]) {
                Js.Vector(t[texts[i]])!!
            } else {
                let v = [RowDimensions]float32
                for j in 0 ... v.Length {
                    v[j] = float32((texts[i].Length + j) % 7 + 1)
                }
                v
            }
        }
        let result = EmbeddingBatchResult()
        result.Embeddings = rows
        result.Dimensions = RowDimensions
        result.Provenance = Provenance
        result.RowTokens = RowTokens
        result.PromptTokens = PromptTokens
        return result
    }

    public func Dispose() {
        DisposeCount += 1
        Disposed = true
    }
}

@CollectionDefinition("Cider environment", DisableParallelization: true)
public class CiderEnvironmentCollection { }

@Collection("Cider environment")
public class CiderEmbedderTests {
    @Fact
    public func ExplicitFactoryRejectsRelativeModelPath() {
        Assert.Throws[ArgumentException](
            () -> CiderEmbedder.FromGguf("relative.gguf", device: LlamaDeviceOptions.ExplicitCpu())
        )
    }

    @Fact
    public func FactoryRejectsNegativeThreadCounts() {
        Assert.Equal(
            "threads",
            Assert.Throws[ArgumentOutOfRangeException](() -> CiderEmbedder.FromGguf("missing.gguf", threads: -1))
                .ParamName
        )
        Assert.Equal(
            "threadsBatch",
            Assert.Throws[ArgumentOutOfRangeException](
                () -> CiderEmbedder.FromGguf(
                    "missing.gguf",
                    threads: 1,
                    threadsBatch: -1,
                    maxSequencesPerBatch: 8,
                    nBatch: 4096U
                )
            )
                .ParamName
        )
    }

    @GgufFact
    public func FactoryDefaultAndExplicitCpuRespectDevicePrecedence() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let previousBackend = Environment.GetEnvironmentVariable("CIDER_LLAMA_BACKEND")
        let previousDevice = Environment.GetEnvironmentVariable("CIDER_LLAMA_DEVICE")
        try {
            Environment.SetEnvironmentVariable("CIDER_LLAMA_BACKEND", "cpu")
            Environment.SetEnvironmentVariable("CIDER_LLAMA_DEVICE", nil)
            using let defaultReader = CiderEmbedder.FromGguf(path, nCtx: 128U)
            Assert.Equal("cpu", defaultReader.ReaderIdentity!!.Device)
            let expected = defaultReader.Embed([]string{"short"})[0]
            Environment.SetEnvironmentVariable("CIDER_LLAMA_BACKEND", "vulkan")
            Environment.SetEnvironmentVariable("CIDER_LLAMA_DEVICE", "not-a-device")
            using let cpu = CiderEmbedder.FromGguf(path, device: LlamaDeviceOptions.ExplicitCpu(), nCtx: 128U)
            Assert.True(cpu.ReaderIdentity!!.Complete)
            Assert.NotNull(cpu.ReaderIdentity!!.Backend)
            Assert.Equal("cpu", cpu.ReaderIdentity!!.Device)
            Assert.Equal(defaultReader.Profile, cpu.Profile)
            Assert.Equal(defaultReader.Provenance.ModelHash, cpu.Provenance.ModelHash)
            Assert.Equal(Js.Write(defaultReader.ReaderIdentity!!.ToJson()), Js.Write(cpu.ReaderIdentity!!.ToJson()))
            Assert.Equal(expected, cpu.Embed([]string{"short"})[0])
            Assert.Equal(expected, cpu.EmbedAsync([]string{"short"}).GetAwaiter().GetResult()[0])
            using let cancelled = CancellationTokenSource()
            cancelled.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> cpu.Embed([]string{"short"}, cancelled.Token))
            Assert.ThrowsAny[OperationCanceledException](
                () -> cpu.EmbedAsync([]string{"short"}, cancelled.Token).GetAwaiter().GetResult()
            )
            cpu.Dispose()
            Assert.Throws[ObjectDisposedException](() -> cpu.Embed([]string{"short"}))
        } finally {
            Environment.SetEnvironmentVariable("CIDER_LLAMA_BACKEND", previousBackend)
            Environment.SetEnvironmentVariable("CIDER_LLAMA_DEVICE", previousDevice)
        }
    }

    @VulkanGgufFact
    public func FactoryExplicitVulkanIgnoresEnvironmentAndUsesActualPlacement() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let deviceName = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_VULKAN_DEVICE")!!
        let previousBackend = Environment.GetEnvironmentVariable("CIDER_LLAMA_BACKEND")
        let previousDevice = Environment.GetEnvironmentVariable("CIDER_LLAMA_DEVICE")
        try {
            Environment.SetEnvironmentVariable("CIDER_LLAMA_BACKEND", "cpu")
            Environment.SetEnvironmentVariable("CIDER_LLAMA_DEVICE", "not-a-device")
            using let cpu = CiderEmbedder.FromGguf(path, device: LlamaDeviceOptions.ExplicitCpu(), nCtx: 128U)
            using let gpu = CiderEmbedder.FromGguf(
                path,
                device: LlamaDeviceOptions.ExplicitGpu(deviceName),
                nGpuLayers: 0,
                nCtx: 128U
            )
            Assert.True(gpu.ReaderIdentity!!.Complete)
            Assert.NotNull(gpu.ReaderIdentity!!.Backend)
            Assert.Contains(deviceName, gpu.ReaderIdentity!!.Device!!)
            Assert.Contains("/layers=-1", gpu.ReaderIdentity!!.Device!!)
            Assert.Equal(cpu.Profile, gpu.Profile)
            Assert.Equal(cpu.Provenance.ModelHash, gpu.Provenance.ModelHash)
            Assert.NotEqual(
                EmbeddingKeys.ReaderKey(cpu.ReaderIdentity!!, "example"),
                EmbeddingKeys.ReaderKey(gpu.ReaderIdentity!!, "example")
            )
            Assert.Equal(cpu.Profile.Dimensions, gpu.Embed([]string{"short"})[0].Length)
        } finally {
            Environment.SetEnvironmentVariable("CIDER_LLAMA_BACKEND", previousBackend)
            Environment.SetEnvironmentVariable("CIDER_LLAMA_DEVICE", previousDevice)
        }
    }

    private func NativeVulkanIdentity(path string, deviceName string) ReaderIdentity {
        let device = LlamaDeviceOptions.ExplicitGpu(deviceName)
        let opts = EmbeddingOptions()
        opts.TruncateToContext = true
        using let native = LlamaEmbedder(path, nCtx: 128U, nBatch: 128U, device: device)
        using let reader = CiderEmbedder(native, nil, false, nil, nil, nil, opts, false, 128)
        return reader.ReaderIdentity!!
    }

    @VulkanGgufFact
    public func NativeVulkanIdentityIsCultureInvariant() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let device = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_VULKAN_DEVICE")!!
        let original = CultureInfo.CurrentCulture
        try {
            CultureInfo.CurrentCulture = CultureInfo.InvariantCulture
            let first = NativeVulkanIdentity(path, device)
            let custom = (CultureInfo.InvariantCulture.Clone() as CultureInfo)!!
            custom.NumberFormat.NegativeSign = "minus"
            CultureInfo.CurrentCulture = custom
            let second = NativeVulkanIdentity(path, device)
            Assert.True(first.Complete)
            Assert.NotNull(first.Backend)
            Assert.Contains("/layers=-1", first.Device!!)
            Assert.Equal(Js.Write(first.ToJson()), Js.Write(second.ToJson()))
            Assert.Equal(EmbeddingKeys.ReaderKey(first, "example"), EmbeddingKeys.ReaderKey(second, "example"))
        } finally {
            CultureInfo.CurrentCulture = original
        }
    }

    private func NativeCpuIdentity(path string) ReaderIdentity {
        using let reader = CiderEmbedder.FromGguf(path, nGpuLayers: 0, nCtx: 128U)
        return reader.ReaderIdentity!!
    }

    private func NativeIdentityInProcess(model string, runtime string) JsonObject {
        let start = ProcessStartInfo("dotnet")
        start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "Hyperplane.ServerConcurrency.dll"))
        start.ArgumentList.Add("--native-reader-identity")
        start.ArgumentList.Add(model)
        start.ArgumentList.Add(runtime)
        start.UseShellExecute = false
        start.RedirectStandardOutput = true
        start.RedirectStandardError = true
        using let process = Process.Start(start)!!
        try {
            let output = process.StandardOutput.ReadToEndAsync()
            let error = process.StandardError.ReadToEndAsync()
            Assert.True(process.WaitForExit(60000))
            Assert.True(process.ExitCode == 0, error.GetAwaiter().GetResult())
            return Js.Obj(Js.Parse(output.GetAwaiter().GetResult().Trim()))!!
        } finally {
            if !process.HasExited {
                process.Kill(true)
            }
        }
    }

    @NativeRuntimePairFact
    public func DifferentLoadedRuntimePackagesProduceCompleteDistinctReaderIdentities() {
        let model = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let oldRuntime = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_RUNTIME_OLD")!!
        let newRuntime = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_RUNTIME_NEW")!!
        let old = NativeIdentityInProcess(model, oldRuntime)
        let current = NativeIdentityInProcess(model, newRuntime)
        Assert.True(Js.Bool(old["complete"]) ?? false)
        Assert.True(Js.Bool(current["complete"]) ?? false)
        Assert.Equal(Js.Str(old["model_digest"]), Js.Str(current["model_digest"]))
        Assert.Equal(Js.Str(old["device"]), Js.Str(current["device"]))
        Assert.NotEqual(Js.Str(old["backend"]), Js.Str(current["backend"]))
    }

    @GgufFact
    public func NativeIdentityTracksActualPlacement() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let first = NativeCpuIdentity(path)
        Assert.True(first.Complete)
        Assert.NotNull(first.Backend)
        Assert.Equal("cpu", first.Device)
        Assert.Equal(Js.Write(first.ToJson()), Js.Write(NativeCpuIdentity(path).ToJson()))
        if let deviceName = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_VULKAN_DEVICE") {
            let device = LlamaDeviceOptions.ExplicitGpu(deviceName)
            let opts = EmbeddingOptions()
            opts.TruncateToContext = true
            using let native = LlamaEmbedder(path, nCtx: 128U, nBatch: 128U, device: device)
            using let gpu = CiderEmbedder(native, nil, false, nil, nil, nil, opts, false, 128)
            Assert.True(gpu.ReaderIdentity!!.Complete)
            Assert.NotNull(gpu.ReaderIdentity!!.Backend)
            Assert.NotEqual(
                EmbeddingKeys.ReaderKey(first, "example"),
                EmbeddingKeys.ReaderKey(gpu.ReaderIdentity!!, "example")
            )
        }
    }

    @GgufFact
    public func IdentifiedNativeReadersReusePersistentEmbeddings() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let directory = Path.Combine(Path.GetTempPath(), "native-reader-cache-" + Guid.NewGuid().ToString("N"))
        try {
            using let first = CiderEmbedder.FromGguf(path, device: LlamaDeviceOptions.ExplicitCpu(), nCtx: 128U)
            let firstCache = CachedEmbedder(first, directory: directory)
            Assert.True(firstCache.PersistsToDisk)
            let expected = firstCache.Embed([]string{"native cache example"})[0]
            Assert.Equal(1L, firstCache.Misses)

            using let second = CiderEmbedder.FromGguf(path, device: LlamaDeviceOptions.ExplicitCpu(), nCtx: 128U)
            let secondCache = CachedEmbedder(second, directory: directory)
            Assert.True(secondCache.PersistsToDisk)
            Assert.Equal(expected, secondCache.Embed([]string{"native cache example"})[0])
            Assert.Equal(1L, secondCache.Hits)
            Assert.Equal(0L, secondCache.Misses)
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @GgufFact
    public func IdentifiedNativeReaderPersistsTextFittedFamily() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let home = Path.Combine(Path.GetTempPath(), "native-reader-family-" + Guid.NewGuid().ToString("N"))
        try {
            using let reader = CiderEmbedder.FromGguf(path, device: LlamaDeviceOptions.ExplicitCpu(), nCtx: 128U)
            let service = DecisionService(HeadBundle.Heuristic(reader.Profile.Dimensions), reader, home)
            let examples = JsonArray()
            for i in 0 ... 30 {
                let row = JsonObject()
                row["state"] = "measurement $i"
                row["value"] = float64(i)
                Js.Add(examples, row)
            }
            let body = JsonObject()
            body["objective"] = "regress"
            body["form"] = "kernel_ridge"
            body["target"] = "value"
            body["examples"] = examples
            body["alphas"] = Js.Parse("[1]")
            body["gammas"] = Js.Parse("[1]")
            body["cv"] = Js.Parse("{\"folds\":2,\"repeats\":1}")
            let report = service.RegisterFamily("native", body)
            Assert.Equal(Js.Write(reader.ReaderIdentity!!.ToJson()), Js.Write(report["reader_identity"]))
            let reopened = DecisionService(HeadBundle.Heuristic(reader.Profile.Dimensions), reader, home)
            Assert.Equal(Js.Str(report["identity"]), reopened.Family("native")!!.Identity)
        } finally {
            if Directory.Exists(home) {
                Directory.Delete(home, true)
            }
        }
    }

    @GgufFact
    public func NativeSuppliedEquivalentDigestsRetainProbedProvenance() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        using let backend = LlamaEmbedder(path, nCtx: 128U, nBatch: 128U, device: LlamaDeviceOptions.Cpu())
        let options = EmbeddingOptions()
        options.TruncateToContext = true
        using let baseline = CiderEmbedder(backend, options: options)
        let actual = baseline.Provenance
        let digest = baseline.ReaderIdentity!!.ModelDigest
        let expected = baseline.Embed([]string{"short"})[0]
        for representation in[]string{digest.ToUpperInvariant(), "SHA256:" + digest.ToUpperInvariant()} {
            let supplied = EmbeddingProvenance(
                actual.ModelId,
                representation,
                actual.Pooling,
                actual.Normalized,
                actual.Dimensions
            )
            using let reader = CiderEmbedder(backend, supplied, options: options)
            Assert.Equal(actual.ModelHash, reader.Provenance.ModelHash)
            Assert.Equal(baseline.Profile, reader.Profile)
            Assert.Equal(Js.Write(baseline.ReaderIdentity!!.ToJson()), Js.Write(reader.ReaderIdentity!!.ToJson()))
            Assert.Equal(expected, reader.Embed([]string{"short"})[0])
            Assert.Equal(expected, reader.EmbedAsync([]string{"short"}).GetAwaiter().GetResult()[0])
            Assert.Equal(expected, reader.EmbedWithInfo([]string{"short"})[0].Vector)
        }
        let first = if digest[0] == '0' {
            "1"
        } else {
            "0"
        }
        let wrong = EmbeddingProvenance(
            actual.ModelId,
            first + digest.Substring(1),
            actual.Pooling,
            actual.Normalized,
            actual.Dimensions
        )
        Assert.Throws[ArgumentException](() -> CiderEmbedder(backend, wrong, options: options))
        Assert.Equal(expected, baseline.Embed([]string{"short"})[0])
    }

    @Fact
    public func GenericBackendAcceptsEquivalentSha256RepresentationsButRejectsChanges() {
        for representation in[]string{
            Digest.ToUpperInvariant(),
            "sha256:" + Digest,
            "SHA256:" + Digest.ToUpperInvariant()
        } {
            let backend = FakeCiderBackend(Prov())
            using let reader = CiderEmbedder(backend, Prov(hash: representation))
            Assert.Equal(0, backend.Calls)
            Assert.Equal(representation, reader.Provenance.ModelHash)
            let expected = reader.Embed([]string{"test"})[0]
            backend.Provenance = Prov(hash: "SHA256:" + Digest.ToUpperInvariant())
            Assert.Equal(expected, reader.EmbedAsync([]string{"test"}).GetAwaiter().GetResult()[0])
            backend.Provenance = Prov(hash: "f" + Digest.Substring(1))
            Assert.Equal("reader_provenance", Assert.Throws[ContractError](() -> reader.Embed([]string{"test"})).Code)
        }
        let opaqueBackend = FakeCiderBackend(Prov(hash: "opaque"))
        using let opaque = CiderEmbedder(opaqueBackend, Prov(hash: "opaque"))
        opaque.Embed([]string{"test"})
        opaqueBackend.Provenance = Prov(hash: "OPAQUE")
        Assert.Equal("reader_provenance", Assert.Throws[ContractError](() -> opaque.Embed([]string{"test"})).Code)
        opaqueBackend.Provenance = Prov(hash: Hashing.Sha256Hex("opaque"))
        Assert.Equal("reader_provenance", Assert.Throws[ContractError](() -> opaque.Embed([]string{"test"})).Code)
    }

    @Fact
    public func ArbitraryBackendsDoNotClaimTokenInformation() {
        let backend = FakeCiderBackend(Prov())
        using let reader = CiderEmbedder(backend, backend.Provenance, promptPrefix: "query: ")
        let rows = reader.EmbedWithInfo([]string{"long", "short"})
        Assert.Equal(1, backend.Calls)
        Assert.Equal([]string{"query: long", "query: short"}, backend.LastTexts)
        Assert.Null(rows[0].Info)
        Assert.Null(reader.EmbedWithInfoAsync([]string{"short"}).GetAwaiter().GetResult()[0].Info)
    }

    @Fact
    public func CachedGenericBackendChecksUnknownInformationOncePerEntry() {
        let backend = FakeCiderBackend(Prov())
        using let reader = CiderEmbedder(backend, backend.Provenance)
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        try {
            let cache = CachedEmbedder(reader, directory: directory)
            Assert.False(cache.PersistsToDisk)
            Assert.False(Directory.Exists(directory))
            cache.Embed([]string{"a", "b", "a"})
            Assert.False(Directory.Exists(directory))
            Assert.Equal(1, backend.Calls)
            Assert.Equal([]string{"a", "b"}, backend.LastTexts)
            Assert.Null(cache.EmbedWithInfo([]string{"b"})[0].Info)
            Assert.Null(cache.EmbedWithInfo([]string{"b"})[0].Info)
            Assert.Equal(2, backend.Calls)
            let second = CachedEmbedder(reader, directory: directory)
            Assert.False(second.PersistsToDisk)
            Assert.Null(second.EmbedWithInfoAsync([]string{"a"}).GetAwaiter().GetResult()[0].Info)
            Directory.CreateDirectory(directory)
            let legacyText = "legacy"
            let bytes = [reader.Profile.Dimensions * 4]byte
            Buffer.BlockCopy([]float32{1, 0, 0, 0, 0, 0, 0, 0}, 0, bytes, 0, bytes.Length)
            File.WriteAllBytes(Path.Combine(directory, EmbeddingKeys.Key(reader.Profile, legacyText) + ".f32"), bytes)
            Assert.Null(second.EmbedWithInfo([]string{legacyText})[0].Info)
            Assert.Equal(4, backend.Calls)
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @GgufFact
    public func NativeTokenCountsAndTruncationMatchActualSingleRowEvaluation() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        using let backend = LlamaEmbedder(path, nCtx: 128U, nBatch: 32U)
        let options = EmbeddingOptions()
        options.TruncateToContext = true
        let prefix = "query: "
        using let reader = CiderEmbedder(backend, promptPrefix: prefix, options: options)
        let longText = String.Join(" ", Enumerable.Repeat("different words and punctuation!", 200))
        let shortText = "short"
        let texts = []string{longText, shortText, longText}
        let rows = reader.EmbedWithInfo(texts)
        for i in 0 ... texts.Length {
            let original = backend.CountTokens(prefix + texts[i], true, false)
            let actual = backend.Embed([]string{prefix + texts[i]}, options)
            Assert.Equal(original, rows[i].Info!!.TokenCount!!)
            Assert.Equal(actual.PromptTokens < original, rows[i].Info!!.Truncated!!)
        }
        Assert.True(rows[0].Info!!.Truncated!!)
        Assert.False(rows[1].Info!!.Truncated!!)
        let batch = reader.Embed(texts)
        Assert.Equal(batch[0], rows[0].Vector)
        Assert.Equal(batch[1], rows[1].Vector)
        let asyncRows = reader.EmbedWithInfoAsync([]string{shortText, longText}).GetAwaiter().GetResult()
        Assert.Equal(rows[1].Info, asyncRows[0].Info)
        Assert.Equal(rows[0].Info, asyncRows[1].Info)
        let batched = CoalescingEmbedder(reader, 3, 8, 1000)
        try {
            let first = batched.EmbedWithInfoAsync([]string{longText})
            let second = batched.EmbedWithInfoAsync([]string{shortText})
            let third = batched.EmbedWithInfoAsync([]string{longText})
            let actual = []EmbeddingRow{
                first.GetAwaiter().GetResult()[0],
                second.GetAwaiter().GetResult()[0],
                third.GetAwaiter().GetResult()[0]
            }
            for i in 0 ... actual.Length {
                Assert.Equal(rows[i].Info, actual[i].Info)
                for j in 0 ... actual[i].Vector.Length {
                    Assert.InRange(Math.Abs(actual[i].Vector[j] - rows[i].Vector[j]), 0.0F, 0.0001F)
                }
            }
            Assert.Equal(reader.ReaderIdentity, batched.ReaderIdentity)
        } finally {
            batched.Dispose()
        }
        let cached = CachedEmbedder(reader)
        cached.Embed([]string{longText, shortText})
        let recovered = cached.EmbedWithInfoAsync([]string{longText, shortText}).GetAwaiter().GetResult()
        Assert.True(recovered[0].Info!!.Truncated!!)
        Assert.False(recovered[1].Info!!.Truncated!!)
        let service = DecisionService(HeadBundle.Heuristic(reader.Profile.Dimensions), cached)
        // Use the fixture-style API request so the question can embed independently of the state.
        let request = Js.Parse(
            "{\"model\":\"" +
                service.Profile.Id +
                "\",\"state\":\"short\",\"questions\":{\"q\":{\"type\":\"choice\",\"instructions\":\"topic\",\"criteria\":{\"a\":\"a\",\"b\":\"b\"}}}}"
        )
        for text in[]string{longText, shortText, longText} {
            request!!["state"] = text
            let answer = DecisionsApi.Decide(service, request)["answers"]!!["q"]!!["hyperplane"]!!
            let expected = if text == shortText {
                rows[1]
            } else {
                rows[0]
            }
            Assert.Equal(expected.Info!!.TokenCount!!, Js.Int(answer["token_count"])!!)
            Assert.Equal(expected.Info!!.Truncated!!, Js.Bool(answer["truncated"])!!)
        }
        Assert.True(cached.Hits > 0)
        let noSpecial = EmbeddingOptions()
        noSpecial.TruncateToContext = true
        noSpecial.AddSpecialTokens = false
        using let other = CiderEmbedder(backend, reader.Provenance, promptPrefix: prefix, options: noSpecial)
        let noSpecialRow = other.EmbedWithInfo([]string{shortText})[0]
        Assert.Equal(backend.CountTokens(prefix + shortText, false, false), noSpecialRow.Info!!.TokenCount!!)
        Assert.Equal(
            backend.Embed([]string{prefix + shortText}, noSpecial).PromptTokens < noSpecialRow.Info!!.TokenCount!!,
            noSpecialRow.Info!!.Truncated!!
        )
        let strict = EmbeddingOptions()
        strict.TruncateToContext = false
        using let strictReader = CiderEmbedder(backend, reader.Provenance, promptPrefix: prefix, options: strict)
        Assert.Equal("reader_context", Assert.Throws[ContractError](() -> strictReader.EmbedWithInfo(texts)).Code)
        using let cancelled = CancellationTokenSource()
        cancelled.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> reader.EmbedWithInfo(texts, cancelled.Token))
        Assert.ThrowsAny[OperationCanceledException](
            () -> reader.EmbedWithInfoAsync(texts, cancelled.Token).GetAwaiter().GetResult()
        )
    }

    @Fact
    public func RejectsInvalidRowsAndMapsContextOverflowForSyncAndAsyncReaders() {
        let backend = FakeCiderBackend(Prov(dims: 2))
        using let embedder = CiderEmbedder(backend, backend.Provenance)
        for row in[][]float32{[]float32{0, 0}, []float32{Single.NaN, 1}, []float32{Single.PositiveInfinity, 1}} {
            backend.RowOverride = row
            let code = if row[0] == 0 {
                "zero_vector"
            } else {
                "non_finite_vector"
            }
            Assert.Equal(code, Assert.Throws[ContractError](() -> embedder.Embed([]string{"bad"})).Code)
            Assert.Equal(
                code,
                Assert.Throws[ContractError](() -> embedder.EmbedAsync([]string{"bad"}).GetAwaiter().GetResult()).Code
            )
        }
        backend.RowOverride = nil
        backend.DuringEmbed = () -> {
            throw StateTooLargeException(100, 10, 1, 1, "too large")
        }
        Assert.Equal("reader_context", Assert.Throws[ContractError](() -> embedder.Embed([]string{"long"})).Code)
        Assert.Equal(
            "reader_context",
            Assert.Throws[ContractError](() -> embedder.EmbedAsync([]string{"long"}).GetAwaiter().GetResult()).Code
        )
    }

    @Fact
    public func VennAssertionsRequireAnHonestPromptDigestAndResolvedProvenance() {
        let prov = Prov(dims: Venn1.Dimensions)
        let backend = FakeCiderBackend(prov)
        Assert.Throws[ArgumentException](() -> CiderEmbedder(backend, prov, true, promptPrefix: "wrong: "))
        Assert.Throws[ArgumentException](() -> CiderEmbedder(backend, prov, true, promptName: "Retrieval"))
        Assert.Throws[ArgumentException](() -> CiderEmbedder(backend, Prov(dims: Venn1.Dimensions, hash: ""), true))
        let auto = EmbeddingProvenance("model", Digest, EmbeddingPooling.Auto, true, 8)
        Assert.Throws[ArgumentException](() -> CiderEmbedder(backend, auto))
        using let correct = CiderEmbedder(backend, prov, true, CiderEmbedder.Venn1PromptPrefix, "Classification")
        Assert.Equal(Venn1.Profile, correct.Profile)
        Assert.Equal(0, backend.Calls)
    }

    @Fact
    public func ConstructorFailureDisposesOnlyTransferredOwnershipExactlyOnce() {
        for owned in[]bool{false, true} {
            let backend = FakeCiderBackend(Prov(dims: 0))
            Assert.Throws[ArgumentException](() -> CiderEmbedder(backend, backend.Provenance, ownsBackend: owned))
            Assert.Equal(
                if owned {
                    1
                } else {
                    0
                },
                backend.DisposeCount
            )
        }
        let backend = FakeCiderBackend(Prov())
        backend.DuringEmbed = () -> {
            throw InvalidOperationException("probe failed")
        }
        Assert.Throws[InvalidOperationException](() -> CiderEmbedder(backend, ownsBackend: true))
        Assert.Equal(1, backend.DisposeCount)
    }

    @Fact
    public func EmptyBatchesStillCheckDisposalAndCancellationAndProfilesHandleEdgeCases() {
        let backend = FakeCiderBackend(Prov())
        let reader = CiderEmbedder(backend, backend.Provenance, ownsBackend: true)
        using let source = CancellationTokenSource()
        source.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> reader.Embed([]string{}, source.Token))
        Assert.ThrowsAny[OperationCanceledException](
            () -> reader.EmbedAsync([]string{}, source.Token).GetAwaiter().GetResult()
        )
        reader.Dispose()
        reader.Dispose()
        Assert.Equal(1, backend.DisposeCount)
        Assert.Throws[ObjectDisposedException](() -> reader.Embed([]string{}))
        Assert.Throws[ObjectDisposedException](() -> reader.EmbedAsync([]string{}).GetAwaiter().GetResult())
        Assert.Equal("experimental:cider/" + Digest + "/last", CiderEmbedder.DeriveProfile(Prov(modelId: "---...")).Id)
        Assert.Throws[ArgumentException](() -> CiderEmbedder.DeriveProfile(Prov(dims: 16385)))
        let options = EmbeddingOptions()
        options.TruncateToContext = true
        let valid = FakeCiderBackend(Prov())
        using let truncated = CiderEmbedder(valid, valid.Provenance, options: options)
        options.TruncateToContext = false
        truncated.Embed([]string{"text"})
        Assert.True(valid.LastOptions!!.TruncateToContext)
    }

    @Fact
    public func ForwardsCancellationToSyncAndAsyncBackends() {
        let backend = FakeCiderBackend(Prov())
        using let embedder = CiderEmbedder(backend)
        using let source = CancellationTokenSource()
        embedder.Embed([]string{"sync"}, source.Token)
        Assert.Equal(source.Token, backend.LastToken)
        embedder.EmbedAsync([]string{"async"}, source.Token).GetAwaiter().GetResult()
        Assert.Equal(source.Token, backend.LastToken)
        backend.DuringEmbed = () -> source.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> embedder.Embed([]string{"cancel"}, source.Token))
        let calls = backend.Calls
        Assert.ThrowsAny[OperationCanceledException](
            () -> embedder.EmbedAsync([]string{"cancel"}, source.Token).GetAwaiter().GetResult()
        )
        Assert.Equal(calls, backend.Calls)
    }

    private const Digest string = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

    private func Prov(
        dims int32 = 8,
        modelId string = "/models/Qwen3-Embedding-0.6B-Q8_0.gguf",
        hash string = Digest
    ) EmbeddingProvenance -> EmbeddingProvenance(modelId, hash, EmbeddingPooling.Last, true, dims)

    @Fact
    public func DerivesHonestExperimentalProfileFromProvenance() {
        let backend = FakeCiderBackend(Prov())
        let embedder = CiderEmbedder(backend)
        let p = embedder.Profile
        Assert.Equal("experimental:cider/" + Digest + "/last", p.Id)
        Assert.Equal("cider/" + Digest, p.Reader)
        Assert.Equal(Digest.Substring(0, 40), p.Revision)
        Assert.Equal(8, p.Dimensions)
        Assert.Equal("none", p.Prompt)
        Assert.False(embedder.AssertsVenn1)
        // Provenance was probed once; the derived profile makes a valid vector tag.
        Assert.Equal(1, backend.Calls)
        let tag = VectorTag(p.Id, p.Revision, "text-classification", p.Dimensions)
        Assert.Equal(p.Id, tag.Profile)

        let ollama = CiderEmbedder.DeriveProfile(Prov(modelId: "qwen3-embedding:0.6b", hash: "sha256:not-hex"), "query")
        Assert.Equal("experimental:cider/" + Hashing.Sha256Hex("sha256:not-hex") + "/last", ollama.Id)
        Assert.Equal(Hashing.Sha256Hex("sha256:not-hex").Substring(0, 40), ollama.Revision)
        Assert.Equal("query", ollama.Prompt)
        Assert.Throws[ArgumentException](() -> CiderEmbedder.DeriveProfile(Prov(hash: "")))
        Assert.Throws[ArgumentException](() -> CiderEmbedder.DeriveProfile(Prov(), "none", "venn-2"))
        Assert.True(CiderEmbedder.DefaultProfileId(Prov(modelId: String('x', 400))).Length <= 128)
    }

    @Fact
    public func EmbedsWithPrefixNormalizesAndChecksProvenance() {
        let backend = FakeCiderBackend(Prov())
        let embedder = CiderEmbedder(backend, Prov(), promptPrefix: "query: ", promptName: "query")
        Assert.Equal(0, backend.Calls)
        Assert.Equal("query", embedder.Profile.Prompt)
        let rows = embedder.Embed([]string{"a", "bb"})
        Assert.Equal(2, rows.Length)
        Assert.Equal("query: bb", backend.LastTexts[1])
        for r in rows {
            Assert.Equal(8, r.Length)
            Assert.Equal(1.0, VectorMath.Norm(r), 5)
        }
        Assert.Equal(rows[1], embedder.EmbedAsync([]string{"bb"}).Result[0])
        Assert.Empty(embedder.Embed([0]string))

        backend.Provenance = Prov(hash: "f" + Digest.Substring(1))
        let e = Assert.Throws[ContractError](() -> embedder.Embed([]string{"a"}))
        Assert.Equal("reader_provenance", e.Code)
    }

    @Fact
    public func RejectsDimensionMismatch() {
        let backend = FakeCiderBackend(Prov())
        let embedder = CiderEmbedder(backend)
        backend.RowDimensions = 6
        let e = Assert.Throws[ContractError](() -> embedder.Embed([]string{"a"}))
        Assert.Equal("reader_dimensions", e.Code)
        // Asserting venn-1 requires venn-1's 768 dimensions.
        Assert.Throws[ArgumentException](() -> CiderEmbedder(FakeCiderBackend(Prov()), assertVenn1: true))
    }

    @Fact
    public func Venn1ProfileOnlyByExplicitOptIn() {
        let backend = FakeCiderBackend(Prov(dims: Venn1.Dimensions, modelId: "embeddinggemma-300m-Q8_0.gguf"))
        let honest = CiderEmbedder(backend)
        Assert.StartsWith("experimental:", honest.Profile.Id)
        Assert.NotEqual(Venn1.ProfileId, honest.Profile.Id)

        let asserted = CiderEmbedder(backend, assertVenn1: true)
        Assert.True(asserted.AssertsVenn1)
        Assert.Equal(Venn1.Profile, asserted.Profile)
        Assert.Equal(CiderEmbedder.Venn1PromptPrefix, asserted.PromptPrefix)
        asserted.Embed([]string{"Money owed"})
        Assert.Equal(CiderEmbedder.Venn1PromptPrefix + "Money owed", backend.LastTexts[0])
        Assert.Throws[ArgumentException](
            () -> CiderEmbedder(backend, assertVenn1: true, profileId: "experimental:x-y-z")
        )
    }

    @Fact
    public func DisposesOnlyOwnedBackends() {
        let borrowed = FakeCiderBackend(Prov())
        CiderEmbedder(borrowed, Prov()).Dispose()
        Assert.False(borrowed.Disposed)
        let owned = FakeCiderBackend(Prov())
        let embedder = CiderEmbedder(owned, Prov(), ownsBackend: true)
        embedder.Dispose()
        Assert.True(owned.Disposed)
        Assert.Throws[ObjectDisposedException](() -> embedder.Embed([]string{"a"}))
    }

    @Fact
    public func BatchMetadataPairsExactRowsAndRejectsMalformedAccounting() {
        let backend = FakeCiderBackend(Prov())
        backend.RowTokens = []EmbeddingRowTokens{
            EmbeddingRowTokens(7, 7),
            EmbeddingRowTokens(100, 32),
            EmbeddingRowTokens(32, 32),
            EmbeddingRowTokens(0, 0)
        }
        backend.PromptTokens = 71
        let options = EmbeddingOptions()
        options.MaxSequencesPerBatch = 8
        using let reader = CiderEmbedder(backend, backend.Provenance, promptPrefix: "query: ", options: options)
        options.MaxSequencesPerBatch = 1
        let texts = []string{"short", "overlong", "boundary", ""}
        let rows = reader.EmbedWithInfo(texts)
        Assert.Equal(1, backend.Calls)
        Assert.Equal(8, backend.LastOptions!!.MaxSequencesPerBatch)
        Assert.Equal([]string{"query: short", "query: overlong", "query: boundary", "query: "}, backend.LastTexts)
        let asyncRows = reader.EmbedWithInfoAsync(texts).GetAwaiter().GetResult()
        for i in 0 ... rows.Length {
            Assert.Equal(backend.RowTokens!![i].OriginalTokens, rows[i].Info!!.TokenCount!!)
            Assert.Equal(i == 1, rows[i].Info!!.Truncated!!)
            Assert.Equal(rows[i].Info, asyncRows[i].Info)
            Assert.Equal(rows[i].Vector, asyncRows[i].Vector)
        }
        backend.RowTokens = []EmbeddingRowTokens{EmbeddingRowTokens(1, 1)}
        Assert.Equal("reader_tokens", Assert.Throws[ContractError](() -> reader.EmbedWithInfo(texts)).Code)
        backend.RowTokens = []EmbeddingRowTokens{EmbeddingRowTokens(1, 2)}
        Assert.Equal(
            "reader_tokens",
            Assert.Throws[ContractError](() -> reader.EmbedWithInfoAsync([]string{"a"}).GetAwaiter().GetResult()).Code
        )
        backend.RowTokens = []EmbeddingRowTokens{EmbeddingRowTokens(1, 1)}
        Assert.Equal("reader_tokens", Assert.Throws[ContractError](() -> reader.EmbedWithInfo([]string{"a"})).Code)
        backend.RowTokens = nil
        Assert.Null(reader.EmbedWithInfo([]string{"a"})[0].Info)
        using let cancelled = CancellationTokenSource()
        backend.DuringEmbed = () -> cancelled.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> reader.EmbedWithInfo(texts, cancelled.Token))
    }

    @Fact
    public func PackingIsExplicitBoundedAndCannotShareProfileOrCacheKeys() {
        let backend = FakeCiderBackend(Prov(dims: 768))
        using let baseline = CiderEmbedder(backend, backend.Provenance, profileId: "experimental:custom")
        let options = EmbeddingOptions()
        options.MaxSequencesPerBatch = 8
        using let packed = CiderEmbedder(
            backend,
            backend.Provenance,
            profileId: "experimental:custom",
            options: options
        )
        options.MaxSequencesPerBatch = 16
        using let other = CiderEmbedder(backend, backend.Provenance, profileId: "experimental:custom", options: options)
        Assert.NotEqual(baseline.Profile, packed.Profile)
        Assert.NotEqual(packed.Profile, other.Profile)
        Assert.NotEqual(EmbeddingKeys.Key(baseline.Profile, "a"), EmbeddingKeys.Key(packed.Profile, "a"))
        Assert.NotEqual(
            EmbeddingKeys.ReaderKey(baseline.ReaderIdentity!!, "a"),
            EmbeddingKeys.ReaderKey(packed.ReaderIdentity!!, "a")
        )
        Assert.Throws[ArgumentException](() -> CiderEmbedder(backend, assertVenn1: true, options: options))
        Assert.Throws[ArgumentOutOfRangeException](
            () -> CiderEmbedder.FromGguf("missing.gguf", nCtx: 0U, maxSequencesPerBatch: 8)
        )
        for cap in[]int32{0, 65} {
            options.MaxSequencesPerBatch = cap
            Assert.Throws[ArgumentOutOfRangeException](() -> CiderEmbedder(backend, options: options))
            Assert.Throws[ArgumentOutOfRangeException](
                () -> CiderEmbedder.FromGguf("missing.gguf", maxSequencesPerBatch: cap)
            )
        }
    }

    @GgufFact
    public func NativePackingPreservesOrderMetadataAndRecoversAfterCancellation() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let devices = if let device = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_VULKAN_DEVICE") {
            []LlamaDeviceOptions{LlamaDeviceOptions.ExplicitCpu(), LlamaDeviceOptions.ExplicitGpu(device)}
        } else {
            []LlamaDeviceOptions{LlamaDeviceOptions.ExplicitCpu()}
        }
        for device in devices {
            using let baseline = CiderEmbedder.FromGguf(path, device, promptPrefix: "query: ", nCtx: 128U)
            using let packed = CiderEmbedder.FromGguf(
                path,
                device,
                promptPrefix: "query: ",
                nCtx: 128U,
                maxSequencesPerBatch: 8
            )
            var boundary = ""
            let native = (baseline.Backend as LlamaEmbedder)!!
            while native.CountTokens("query: " + boundary, true, false) < 128 {
                boundary += "word "
            }
            Assert.Equal(128, native.CountTokens("query: " + boundary, true, false))
            let texts = []string{
                "short",
                String.Join(" ", Enumerable.Repeat("long words!", 200)),
                boundary,
                "",
                "different"
            }
            let expected = baseline.EmbedWithInfo(texts)
            let actual = packed.EmbedWithInfo(texts)
            let again = packed.EmbedWithInfoAsync(texts).GetAwaiter().GetResult()
            Assert.True(actual[1].Info!!.Truncated!!)
            Assert.False(actual[0].Info!!.Truncated!!)
            Assert.Equal(128, actual[2].Info!!.TokenCount!!)
            Assert.False(actual[2].Info!!.Truncated!!)
            for i in 0 ... texts.Length {
                Assert.Equal(expected[i].Info, actual[i].Info)
                Assert.Equal(actual[i].Info, again[i].Info)
                // Packing changes floating-point reduction order; upstream's supported tolerance is cosine 0.995.
                Assert.InRange(EmbeddingMath.CosineSimilarity(expected[i].Vector, actual[i].Vector), 0.995, 1.000001)
                Assert.InRange(EmbeddingMath.CosineSimilarity(actual[i].Vector, again[i].Vector), 0.995, 1.000001)
            }
            Assert.NotEqual(baseline.Profile, packed.Profile)
            Assert.NotEqual(baseline.ReaderIdentity, packed.ReaderIdentity)
            using let cancelled = CancellationTokenSource()
            cancelled.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> packed.EmbedWithInfo(texts, cancelled.Token))
            Assert.ThrowsAny[OperationCanceledException](
                () -> packed.EmbedWithInfoAsync(texts, cancelled.Token).GetAwaiter().GetResult()
            )
            using let inFlight = CancellationTokenSource()
            inFlight.CancelAfter(10)
            Assert.ThrowsAny[OperationCanceledException](
                () -> packed
                    .EmbedWithInfoAsync(Enumerable.Repeat(texts[1], 64).ToArray(), inFlight.Token)
                    .GetAwaiter()
                    .GetResult()
            )
            let recovered = packed.EmbedWithInfo([]string{"short"})[0]
            Assert.Equal(actual[0].Info, recovered.Info)
            Assert.InRange(EmbeddingMath.CosineSimilarity(expected[0].Vector, recovered.Vector), 0.995, 1.000001)
            let before = packed.NativeEvaluations
            packed.EmbedWithInfo([]string{"one", "two", "three", "four"})
            if (packed.Backend as LlamaEmbedder)!!.SupportsMultiSequenceEvaluation {
                Assert.InRange(packed.NativeEvaluations - before, 1L, 3L)
            }
            let strictOptions = EmbeddingOptions()
            strictOptions.MaxSequencesPerBatch = 8
            using let strict = CiderEmbedder(packed.Backend, nil, false, nil, nil, nil, strictOptions, false, 128)
            Assert.Equal("reader_context", Assert.Throws[ContractError](() -> strict.EmbedWithInfo(texts)).Code)
            Assert.Equal(
                "reader_context",
                Assert.Throws[ContractError](() -> strict.EmbedWithInfoAsync(texts).GetAwaiter().GetResult()).Code
            )
            let afterError = packed.EmbedWithInfo([]string{"short"})[0]
            Assert.Equal(expected[0].Info, afterError.Info)
            Assert.InRange(EmbeddingMath.CosineSimilarity(expected[0].Vector, afterError.Vector), 0.995, 1.000001)
        }
    }

    @GgufFact
    public func NativePackedBatchSizeMustBeExplicitAndBindsProfiles() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let device = LlamaDeviceOptions.ExplicitCpu()
        using let large = CiderEmbedder.FromGguf(path, device, nCtx: 128U, maxSequencesPerBatch: 8)
        Assert.True(large.ReaderIdentity!!.Complete)
        Assert.NotNull(large.ReaderIdentity!!.Backend)
        Assert.StartsWith("packing=8/capability=", Js.Str(large.ReaderIdentity!!.ToJson()["backend_configuration"])!!)
        using let smallBackend = LlamaEmbedder(path, nCtx: 128U, nBatch: 32U, device: device)
        let options = EmbeddingOptions()
        options.TruncateToContext = true
        options.MaxSequencesPerBatch = 8
        let error = Assert.Throws[ArgumentException](() -> CiderEmbedder(smallBackend, options: options))
        Assert.Equal("nativeBatchSize", error.ParamName)
        using let small = CiderEmbedder(smallBackend, nil, false, nil, nil, nil, options, false, 32)
        Assert.True(small.ReaderIdentity!!.Complete)
        Assert.NotNull(small.ReaderIdentity!!.Backend)
        Assert.StartsWith("packing=8/capability=", Js.Str(small.ReaderIdentity!!.ToJson()["backend_configuration"])!!)
        var text = ""
        let native = (large.Backend as LlamaEmbedder)!!
        while native.CountTokens(text, true, false) < 128 {
            text += "word "
        }
        Assert.Equal(128, native.CountTokens(text, true, false))
        let full = large.EmbedWithInfo([]string{text})[0]
        let other = small.EmbedWithInfo([]string{text})[0]
        // This BF16 model can raise nBatch to the whole-context minimum. Even equivalent outputs must
        // remain configuration-bound: other supported models need not raise that budget.
        Assert.Equal(full.Info, other.Info)
        Assert.False(full.Info!!.Truncated!!)
        Assert.InRange(EmbeddingMath.CosineSimilarity(full.Vector, other.Vector), 0.995, 1.000001)
        Assert.NotEqual(large.Profile, small.Profile)
        Assert.NotEqual(EmbeddingKeys.Key(large.Profile, text), EmbeddingKeys.Key(small.Profile, text))
        Assert.NotEqual(
            EmbeddingKeys.ReaderKey(large.ReaderIdentity!!, text),
            EmbeddingKeys.ReaderKey(small.ReaderIdentity!!, text)
        )
        options.MaxSequencesPerBatch = 1
        using let single = CiderEmbedder(smallBackend, options: options)
        Assert.Equal(other.Info, single.EmbedWithInfo([]string{text})[0].Info)
        using let coalesced = CoalescingEmbedder(large, 4, 8, 0)
        let cached = CachedEmbedder(coalesced)
        cached.EmbedWithInfo([]string{"cached"})
        large.Dispose()
        Assert.Throws[ObjectDisposedException](() -> cached.Embed([]string{"cached"}))
        Assert.Throws[ObjectDisposedException](
            () -> cached.EmbedWithInfoAsync([]string{"cached"}).GetAwaiter().GetResult()
        )
        Assert.Throws[ObjectDisposedException](() -> cached.EmbedWithInfo([]string{"fresh"}))
    }

    private func Service(f JsonObject, embedder IEmbedder)(service DecisionService, handle string) {
        let head = CosineAbstentionHead.FromTensors(SafeTensors.Read(Fixture.Path("tiny_head.safetensors")))
        let bundle = HeadBundle(
            nil,
            head,
            Js.Num(f["generic_temperature"])!!,
            head.Temperature,
            head.NoneIntercept,
            false
        )
        let service = DecisionService(bundle, embedder, allowUnboundCalibration: true)
        for kv in f["calibrations"]!!.AsObject() {
            let parts = kv.Key.Split('/')
            service.SetCalibration(parts[0], parts[1], Js.Num(kv.Value)!!)
        }
        let index = f["index"]!!.AsObject()
        return service, service.RegisterIndex(
            Js.Clone(index["vectors"]),
            Js.Clone(index["ids"]),
            Js.Clone(index["outcomes"])
        )
    }

    private func Request(item JsonNode?, handle string, profile EmbedderProfile) JsonNode? {
        // Requests that pin the reference reader pin the reader under test instead.
        let text = Js.Write(item!!["request"]).Replace(char(36).ToString() + "INDEX", handle)
        return Js.Parse(text.Replace(Venn1.ReaderId, profile.Reader).Replace(Venn1.ReaderRevision, profile.Revision))
    }

    @Fact
    public func DecidesEndToEndThroughDecisionService() {
        let f = Fixture.Load("decisions.json")
        let dims = Js.Int(f["dimensions"])!!
        // Real readers return unit vectors, so the table is normalized for both the baseline and the Cider backend.
        let table = JsonObject()
        for kv in f["table"]!!.AsObject() {
            table[kv.Key] = Js.FromVector(VectorMath.Normalize(Js.Vector(kv.Value)!!))
        }
        let backend = FakeCiderBackend(Prov(dims: dims), Js.Clone(table)!!.AsObject())
        let embedder = CiderEmbedder(backend)
        let (service, handle) = Service(f, embedder)
        Assert.Equal(embedder.Profile, service.Profile)
        Assert.Equal(embedder.Profile.Id, service.TextTag.Profile)
        let baselineEmbedder = TableEmbedder(table, dims)
        let (baseline, baselineHandle) = Service(f, baselineEmbedder)
        let callsBefore = backend.Calls
        for item in Js.Arr(f["cases"])!! {
            let response = service.Decide(Request(item, handle, embedder.Profile))
            let expected = baseline.Decide(Request(item, baselineHandle, baselineEmbedder.Profile))
            let actual = Js.Parse(Js.Write(response).Replace(handle, baselineHandle))
            // Same decisions over the same vectors, but the scorer identity binds the reader profile.
            Fixture.JsonClose(
                Js.Parse(Js.Write(expected)),
                actual,
                []string{"p_value", "vector_tag", "model", "scorer_identity", "reader_identity"}
            )
            for entry in expected["answers"]!!.AsObject() {
                if Js.Str(entry.Value["scorer_type"]) == "generic" {
                    Assert.NotEqual(
                        Js.Str(entry.Value["scorer_identity"]),
                        Js.Str(actual!!["answers"]!![entry.Key]!!["scorer_identity"])
                    )
                }
            }
            if let model = Js.Obj(response["model"]) {
                Assert.Equal(embedder.Profile.Reader, Js.Str(model["id"]))
                Assert.Equal(embedder.Profile.Revision, Js.Str(model["revision"]))
            }
        }
        Assert.True(backend.Calls > callsBefore)
    }

    @Fact
    public func PackingTokenBudgetValidatesParametersScalesRowsPerNativeCallAndBindsIdentity() {
        // FromGguf rejects invalid nBatch combinations before touching the model file.
        Assert.Throws[ArgumentException](
            () -> CiderEmbedder.FromGguf("missing.gguf", maxSequencesPerBatch: 1, nBatch: 4096U, nCtx: 2048U)
        )
        Assert.Throws[ArgumentOutOfRangeException](
            () -> CiderEmbedder.FromGguf("missing.gguf", maxSequencesPerBatch: 8, nBatch: 1024U, nCtx: 2048U)
        )
        Assert.Throws[ArgumentOutOfRangeException](
            () -> CiderEmbedder.FromGguf(
                "missing.gguf",
                maxSequencesPerBatch: 8,
                nBatch: LlamaEmbeddingCapacityOptions.MaxTotalTokens + 1U,
                nCtx: 2048U
            )
        )
        Assert.Throws[ArgumentOutOfRangeException](
            () -> CiderEmbedder.FromGguf(
                "missing.gguf",
                LlamaDeviceOptions.ExplicitCpu(),
                maxSequencesPerBatch: 8,
                nBatch: 4096U,
                nCtx: 0U
            )
        )

        // For 8 fixed 900-token states at per-input nCtx = 2048, rows/native-call scale as 2, 4, 8 across budgets 2048, 4096, 8192.
        let states = [8]string
        for i in 0 ... 8 {
            states[i] = "state-$i"
        }
        let budgets = []int32{2048, 4096, 8192}
        let expectedCalls = []int64{4L, 2L, 1L}
        let profiles = [3]EmbedderProfile
        let keys = [3]string
        for b in 0 ... budgets.Length {
            let budget = budgets[b]
            let cap = EmbeddingCapacity(
                2048,
                budget,
                2048,
                budget,
                budget,
                budget,
                budget,
                8,
                true,
                if budget > 2048 {
                    "enabled"
                } else {
                    "default"
                },
                "gemma-embedding2"
            )
            let backend = BudgetPackingBackend(Prov(dims: 4), cap, 900)
            let opts = EmbeddingOptions()
            opts.MaxSequencesPerBatch = 8
            let reader = CiderEmbedder(backend, options: opts)
            Assert.Equal(cap, reader.Capacity)
            let before = reader.NativeEvaluations
            let rows = reader.EmbedWithInfo(states)
            let calls = reader.NativeEvaluations - before
            Assert.Equal(expectedCalls[b], calls)
            Assert.Equal(8, rows.Length)
            for row in rows {
                Assert.Equal(900, row.Info!!.TokenCount)
                Assert.False(row.Info!!.Truncated)
            }
            profiles[b] = reader.Profile
            keys[b] = EmbeddingKeys.ReaderKey(reader.ReaderIdentity!!, "state-0")
        }

        // Different nBatch budgets bind distinct profiles and cache keys.
        Assert.NotEqual(profiles[0], profiles[1])
        Assert.NotEqual(profiles[1], profiles[2])
        Assert.NotEqual(profiles[0], profiles[2])
        Assert.NotEqual(keys[0], keys[1])
        Assert.NotEqual(keys[1], keys[2])

        // Different expansion status (e.g. unsupported-model vs enabled) with the same requested total tokens binds distinct identity.
        let fallbackCap = EmbeddingCapacity(
            2048,
            8192,
            2048,
            2048,
            2048,
            2048,
            2048,
            8,
            true,
            "unsupported-model",
            "llama"
        )
        let fallbackBackend = BudgetPackingBackend(Prov(dims: 4), fallbackCap, 900)
        let fallbackOpts = EmbeddingOptions()
        fallbackOpts.MaxSequencesPerBatch = 8
        let fallbackReader = CiderEmbedder(fallbackBackend, options: fallbackOpts)
        Assert.NotEqual(profiles[2], fallbackReader.Profile)
        Assert.Equal(2048, fallbackReader.ReaderIdentity!!.BatchSize)

        // Per-input truncation stays bound to PerInputTokens (2048), not aggregate NativeContextTokens (8192).
        let longBackend = BudgetPackingBackend(
            Prov(dims: 4),
            EmbeddingCapacity(2048, 8192, 2048, 8192, 8192, 8192, 8192, 8, true, "enabled", "gemma-embedding2"),
            2500
        )
        let longOpts = EmbeddingOptions()
        longOpts.MaxSequencesPerBatch = 8
        let longReader = CiderEmbedder(longBackend, options: longOpts)
        Assert.Equal(8192, longReader.ReaderIdentity!!.BatchSize)
        let truncated = longReader.EmbedWithInfo([]string{"overlong"})
        Assert.Equal(2500, truncated[0].Info!!.TokenCount)
        Assert.True(truncated[0].Info!!.Truncated)

        // Runtime capacity drift fails closed with reader_provenance and poisons subsequent ValidateReader checks.
        longBackend.CurrentCapacity = fallbackCap
        Assert.Equal("reader_provenance", Assert.Throws[ContractError](() -> longReader.Embed([]string{"drift"})).Code)
        Assert.Equal("reader_provenance", Assert.Throws[ContractError](() -> longReader.ValidateReader()).Code)

        let dropBackend = BudgetPackingBackend(
            Prov(dims: 4),
            EmbeddingCapacity(2048, 8192, 2048, 8192, 8192, 8192, 8192, 8, true, "enabled", "gemma-embedding2"),
            900
        )
        let dropReader = CiderEmbedder(dropBackend, options: longOpts)
        dropBackend.CurrentCapacity = nil
        Assert.Equal(
            "reader_provenance",
            Assert.Throws[ContractError](() -> dropReader.Embed([]string{"missing"})).Code
        )

        // Supplying provenance without capacity must fail closed when a packed backend reports capacity;
        // supplying matching capacity explicitly binds the same identity/profile without probing.
        let cap4096 = EmbeddingCapacity(
            2048,
            4096,
            2048,
            4096,
            4096,
            4096,
            4096,
            8,
            true,
            "enabled",
            "gemma-embedding2"
        )
        let cap8192 = EmbeddingCapacity(
            2048,
            8192,
            2048,
            8192,
            8192,
            8192,
            8192,
            8,
            true,
            "enabled",
            "gemma-embedding2"
        )
        let prov = Prov(dims: 4)
        let unboundBackend = BudgetPackingBackend(prov, cap4096, 900)
        let unboundReader = CiderEmbedder(unboundBackend, prov, options: longOpts)
        Assert.Equal(
            "reader_provenance",
            Assert.Throws[ContractError](() -> unboundReader.Embed([]string{"unbound"})).Code
        )
        let explicit4096 = CiderEmbedder(
            BudgetPackingBackend(prov, cap4096, 900),
            prov,
            false,
            nil,
            nil,
            nil,
            longOpts,
            false,
            nil,
            cap4096
        )
        let explicit8192 = CiderEmbedder(
            BudgetPackingBackend(prov, cap8192, 900),
            prov,
            false,
            nil,
            nil,
            nil,
            longOpts,
            false,
            nil,
            cap8192
        )
        Assert.Equal(profiles[1], explicit4096.Profile)
        Assert.Equal(profiles[2], explicit8192.Profile)
        Assert.NotEqual(explicit4096.Profile, explicit8192.Profile)
        Assert.Single(explicit4096.Embed([]string{"ok"}))
    }

    @Fact
    public func FallbackBatchReuseAvoidsReEmbeddingSingleOrUntruncatedBatches() {
        let backend = FakeCiderBackend(Prov(dims: 2))
        using let reader = CiderEmbedder(backend, backend.Provenance)
        let singleVec = [][]float32{[]float32{1, 0}}

        // Single-row truncated batch reuses the already-computed vector with accurate truncation info.
        let singleTruncated = reader.TryReuseBatchWithCounts(singleVec, []int32{2500}, 2048)!!
        Assert.Single(singleTruncated)
        Assert.Equal(singleVec[0], singleTruncated[0].Vector)
        Assert.Equal(2500, singleTruncated[0].Info!!.TokenCount)
        Assert.Equal(true, singleTruncated[0].Info!!.Truncated)

        // Single-row untruncated batch reuses the vector without truncation.
        let singleExact = reader.TryReuseBatchWithCounts(singleVec, []int32{42}, 42)!!
        Assert.Equal(42, singleExact[0].Info!!.TokenCount)
        Assert.Equal(false, singleExact[0].Info!!.Truncated)

        // Multi-row untruncated batch reuses all vectors when aggregate PromptTokens equals total CountTokens.
        let pairVec = [][]float32{[]float32{1, 0}, []float32{0, 1}}
        let multiExact = reader.TryReuseBatchWithCounts(pairVec, []int32{12, 30}, 42)!!
        Assert.Equal(2, multiExact.Length)
        Assert.Equal(12, multiExact[0].Info!!.TokenCount)
        Assert.Equal(false, multiExact[0].Info!!.Truncated)
        Assert.Equal(30, multiExact[1].Info!!.TokenCount)
        Assert.Equal(false, multiExact[1].Info!!.Truncated)

        // Multi-row truncated batch returns nil so the caller falls back to per-row attribution.
        Assert.Null(reader.TryReuseBatchWithCounts(pairVec, []int32{12, 3000}, 2060))

        // Inconsistent token counts fail closed with reader_tokens.
        Assert.Equal(
            "reader_tokens",
            Assert.Throws[ContractError](() -> reader.TryReuseBatchWithCounts(pairVec, []int32{12, 30}, 43)).Code
        )
        Assert.Equal(
            "reader_tokens",
            Assert.Throws[ContractError](() -> reader.TryReuseBatchWithCounts(pairVec, []int32{12, 30}, -1)).Code
        )
        Assert.Equal(
            "reader_tokens",
            Assert.Throws[ContractError](() -> reader.TryReuseBatchWithCounts(pairVec, []int32{-1, 30}, 20)).Code
        )

        // Exercise both public EmbedWithInfo and EmbedWithInfoAsync end-to-end when RowTokens is null.
        let endToEndBackend = FakeCiderBackend(Prov(dims: 2))
        endToEndBackend.RowTokens = nil
        using let endToEnd = CiderEmbedder(endToEndBackend, endToEndBackend.Provenance)
        endToEnd.FallbackTokenCounter = (text, _) -> if text == "long" {
            2500
        } else {
            10
        }

        // Single-row truncated: 1 backend call (reuses vector), reports Truncated == true.
        endToEndBackend.PromptTokens = 2048
        let syncSingle = endToEnd.EmbedWithInfo([]string{"long"})
        Assert.Equal(1, endToEndBackend.Calls)
        Assert.Equal(2500, syncSingle[0].Info!!.TokenCount)
        Assert.Equal(true, syncSingle[0].Info!!.Truncated)

        let asyncSingle = endToEnd.EmbedWithInfoAsync([]string{"long"}).GetAwaiter().GetResult()
        Assert.Equal(2, endToEndBackend.Calls)
        Assert.Equal(2500, asyncSingle[0].Info!!.TokenCount)
        Assert.Equal(true, asyncSingle[0].Info!!.Truncated)

        // Multi-row untruncated: 1 backend call each (reuses full batch).
        endToEndBackend.PromptTokens = 20
        let syncBatch = endToEnd.EmbedWithInfo([]string{"a", "b"})
        Assert.Equal(3, endToEndBackend.Calls)
        Assert.Equal(false, syncBatch[0].Info!!.Truncated)
        Assert.Equal(false, syncBatch[1].Info!!.Truncated)

        let asyncBatch = endToEnd.EmbedWithInfoAsync([]string{"a", "b"}).GetAwaiter().GetResult()
        Assert.Equal(4, endToEndBackend.Calls)
        Assert.Equal(false, asyncBatch[0].Info!!.Truncated)
        Assert.Equal(false, asyncBatch[1].Info!!.Truncated)

        // Multi-row truncated: falls back to per-row attribution (1 batch + 2 single-row calls).
        endToEndBackend.PromptTokens = 10
        let beforeFallback = endToEndBackend.Calls
        let syncFallback = endToEnd.EmbedWithInfo([]string{"short", "long"})
        Assert.Equal(beforeFallback + 3, endToEndBackend.Calls)
        Assert.Equal(false, syncFallback[0].Info!!.Truncated)
        Assert.Equal(true, syncFallback[1].Info!!.Truncated)

        let beforeAsyncFallback = endToEndBackend.Calls
        let asyncFallback = endToEnd.EmbedWithInfoAsync([]string{"short", "long"}).GetAwaiter().GetResult()
        Assert.Equal(beforeAsyncFallback + 3, endToEndBackend.Calls)
        Assert.Equal(false, asyncFallback[0].Info!!.Truncated)
        Assert.Equal(true, asyncFallback[1].Info!!.Truncated)

        // Cancellation triggered during the final CountTokens call must throw before returning reused rows.
        using let cts = CancellationTokenSource()
        endToEndBackend.PromptTokens = 10
        endToEnd.FallbackTokenCounter = (_, _) -> {
            cts.Cancel()
            return 10
        }
        Assert.ThrowsAny[OperationCanceledException](() -> endToEnd.EmbedWithInfo([]string{"short"}, cts.Token))
        using let ctsAsync = CancellationTokenSource()
        endToEnd.FallbackTokenCounter = (_, _) -> {
            ctsAsync.Cancel()
            return 10
        }
        Assert.ThrowsAny[OperationCanceledException](
            () -> endToEnd.EmbedWithInfoAsync([]string{"short"}, ctsAsync.Token).GetAwaiter().GetResult()
        )
    }

    @GgufFact
    public func NativePackingTokenBudgetScalesRowsPerCallAndPreservesPerInputTruncation() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let device = LlamaDeviceOptions.ExplicitCpu()
        let words = System.Text.StringBuilder()
        for i in 0 ... 750 {
            words.Append("token ").Append(i).Append(" ")
        }
        let fixedState = words.ToString()
        let states = [8]string
        for i in 0 ... 8 {
            states[i] = fixedState
        }
        let overlong = System.Text.StringBuilder()
        for i in 0 ... 2600 {
            overlong.Append("long ")
        }
        let budgets = []uint32{2048U, 4096U, 8192U}
        let profiles = [3]EmbedderProfile
        let calls = [3]int64
        var allExpanded = true
        for b in 0 ... budgets.Length {
            using let reader = CiderEmbedder.FromGguf(
                path,
                device,
                maxSequencesPerBatch: 8,
                nBatch: budgets[b],
                nCtx: 2048U
            )
            let cap = reader.Capacity!!
            Assert.Equal(2048, reader.ReaderIdentity!!.Context)
            Assert.Equal(2048, cap.PerInputTokens)
            Assert.Equal(int32(budgets[b]), cap.RequestedTotalTokens)
            Assert.Equal(cap.PackedTokenBudget, reader.ReaderIdentity!!.BatchSize)
            if cap.ExpansionStatus != "enabled" {
                allExpanded = false
            } else {
                Assert.True(cap.NativeContextTokens >= int32(budgets[b]))
                Assert.True(cap.PackedTokenBudget >= int32(budgets[b]))
            }
            let before = reader.NativeEvaluations
            let rows = reader.EmbedWithInfo(states)
            calls[b] = reader.NativeEvaluations - before
            Assert.Equal(8, rows.Length)
            let cut = reader.EmbedWithInfo([]string{overlong.ToString()})[0]
            Assert.True(cut.Info!!.Truncated == true)
            Assert.True(cut.Info!!.TokenCount!!> 2048)
            profiles[b] = reader.Profile
        }
        Assert.NotEqual(profiles[0], profiles[1])
        Assert.NotEqual(profiles[1], profiles[2])
        if allExpanded {
            Assert.True(calls[2] < calls[1] && calls[1] < calls[0])
        }
    }
}

internal class BudgetPackingBackend : IEmbeddingBackend {
    private let provenance EmbeddingProvenance
    private let tokensPerRow int32
    public var CurrentCapacity EmbeddingCapacity?

    public init(provenance EmbeddingProvenance, capacity EmbeddingCapacity, tokensPerRow int32) {
        this.provenance = provenance
        CurrentCapacity = capacity
        this.tokensPerRow = tokensPerRow
    }

    public func Embed(
        texts[]string,
        options EmbeddingOptions?,
        cancellationToken CancellationToken = default(CancellationToken)
    ) EmbeddingBatchResult {
        let cap = CurrentCapacity
        let perInput = cap?.PerInputTokens ?? 2048
        let budget = cap?.PackedTokenBudget ?? perInput
        let maxSeq = options?.MaxSequencesPerBatch ?? 1
        let embeddings = [texts.Length][]float32
        let rowTokens = [texts.Length]EmbeddingRowTokens
        var totalEffective = 0
        var calls = 0
        var groupTokens = 0
        var groupSeqs = 0
        for i in 0 ... texts.Length {
            let v = [provenance.Dimensions]float32
            v[0] = 1.0f
            v[1] = float32(i + 1) * 0.01f
            embeddings[i] = v
            let effective = Math.Min(tokensPerRow, perInput)
            rowTokens[i] = EmbeddingRowTokens(tokensPerRow, effective)
            totalEffective += effective
            if groupSeqs == 0 || groupSeqs >= maxSeq || groupTokens + effective > budget {
                calls += 1
                groupTokens = effective
                groupSeqs = 1
            } else {
                groupTokens += effective
                groupSeqs += 1
            }
        }
        let result = EmbeddingBatchResult()
        result.Embeddings = embeddings
        result.Dimensions = provenance.Dimensions
        result.PromptTokens = totalEffective
        result.Provenance = provenance
        result.RowTokens = rowTokens
        result.NativeEvaluations = calls
        result.Capacity = cap
        return result
    }

    public func EmbedAsync(
        texts[]string,
        options EmbeddingOptions?,
        cancellationToken CancellationToken = default(CancellationToken)
    ) System
        .Threading
        .Tasks
        .Task[EmbeddingBatchResult] -> System
        .Threading
        .Tasks
        .Task
        .FromResult(Embed(texts, options, cancellationToken))
}
