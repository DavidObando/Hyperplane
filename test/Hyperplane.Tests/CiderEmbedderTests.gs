package Hyperplane.Tests

import Cider
import Hyperplane
import Hyperplane.Cider
import System
import System.Text.Json.Nodes
import System.Threading
import Xunit

// A Cider embedding backend that serves vectors from a fixed table (or hash-seeded ones), with fixed provenance.
public class FakeCiderBackend : IEmbeddingBackend, IDisposable {
    public let Table JsonObject?
    public var Provenance EmbeddingProvenance
    public var RowDimensions int32
    public var Calls int32 = 0
    public var LastTexts []string = [0]string
    public var Disposed bool = false
    public var DisposeCount int32 = 0
    public var RowOverride []?float32 = nil
    public var LastOptions EmbeddingOptions? = nil
    public var LastToken CancellationToken
    public var DuringEmbed Action? = nil

    public init(provenance EmbeddingProvenance, table JsonObject? = nil) {
        Provenance = provenance
        Table = table
        RowDimensions = provenance.Dimensions
    }

    public func Embed(texts []string, options EmbeddingOptions? = nil,
                      cancellationToken CancellationToken = default(CancellationToken)) EmbeddingBatchResult {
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
        return result
    }

    public func Dispose() {
        DisposeCount += 1
        Disposed = true
    }
}

public class CiderEmbedderTests {
    @Fact
    public func RejectsInvalidRowsAndMapsContextOverflowForSyncAndAsyncReaders() {
        let backend = FakeCiderBackend(Prov(dims: 2))
        using let embedder = CiderEmbedder(backend, backend.Provenance)
        for row in [][]float32{[]float32{0,0}, []float32{Single.NaN,1}, []float32{Single.PositiveInfinity,1}} {
            backend.RowOverride = row
            let code = if row[0] == 0 { "zero_vector" } else { "non_finite_vector" }
            Assert.Equal(code, Assert.Throws[ContractError](() -> embedder.Embed([]string{"bad"})).Code)
            Assert.Equal(code, Assert.Throws[ContractError](() -> embedder.EmbedAsync([]string{"bad"}).GetAwaiter().GetResult()).Code)
        }
        backend.RowOverride = nil
        backend.DuringEmbed = () -> { throw StateTooLargeException(100, 10, 1, 1, "too large") }
        Assert.Equal("reader_context", Assert.Throws[ContractError](() -> embedder.Embed([]string{"long"})).Code)
        Assert.Equal("reader_context", Assert.Throws[ContractError](() -> embedder.EmbedAsync([]string{"long"}).GetAwaiter().GetResult()).Code)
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
        for owned in []bool{false, true} {
            let backend = FakeCiderBackend(Prov(dims: 0))
            Assert.Throws[ArgumentException](() -> CiderEmbedder(backend, backend.Provenance, ownsBackend: owned))
            Assert.Equal(if owned { 1 } else { 0 }, backend.DisposeCount)
        }
        let backend = FakeCiderBackend(Prov())
        backend.DuringEmbed = () -> { throw InvalidOperationException("probe failed") }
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
        Assert.ThrowsAny[OperationCanceledException](() -> reader.EmbedAsync([]string{}, source.Token).GetAwaiter().GetResult())
        reader.Dispose()
        reader.Dispose()
        Assert.Equal(1, backend.DisposeCount)
        Assert.Throws[ObjectDisposedException](() -> reader.Embed([]string{}))
        Assert.Throws[ObjectDisposedException](() -> reader.EmbedAsync([]string{}).GetAwaiter().GetResult())
        Assert.Equal("experimental:cider/model/last", CiderEmbedder.DeriveProfile(Prov(modelId: "---...")).Id)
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

    private func Prov(dims int32 = 8, modelId string = "/models/Qwen3-Embedding-0.6B-Q8_0.gguf",
                      hash string = Digest) EmbeddingProvenance -> EmbeddingProvenance(modelId, hash, EmbeddingPooling.Last, true, dims)

    @Fact
    public func DerivesHonestExperimentalProfileFromProvenance() {
        let backend = FakeCiderBackend(Prov())
        let embedder = CiderEmbedder(backend)
        let p = embedder.Profile
        Assert.Equal("experimental:cider/qwen3-embedding-0.6b-q8_0/last", p.Id)
        Assert.Equal("/models/Qwen3-Embedding-0.6B-Q8_0.gguf", p.Reader)
        Assert.Equal(Digest.Substring(0, 40), p.Revision)
        Assert.Equal(8, p.Dimensions)
        Assert.Equal("none", p.Prompt)
        Assert.False(embedder.AssertsVenn1)
        // Provenance was probed once; the derived profile makes a valid vector tag.
        Assert.Equal(1, backend.Calls)
        let tag = VectorTag(p.Id, p.Revision, "text-classification", p.Dimensions)
        Assert.Equal(p.Id, tag.Profile)

        let ollama = CiderEmbedder.DeriveProfile(Prov(modelId: "qwen3-embedding:0.6b", hash: "sha256:not-hex"), "query")
        Assert.Equal("experimental:cider/qwen3-embedding-0.6b/last", ollama.Id)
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
        Assert.Throws[ArgumentException](() -> CiderEmbedder(backend, assertVenn1: true, profileId: "experimental:x-y-z"))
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

    private func Service(f JsonObject, embedder IEmbedder) (service DecisionService, handle string) {
        let head = CosineAbstentionHead.FromTensors(SafeTensors.Read(Fixture.Path("tiny_head.safetensors")))
        let bundle = HeadBundle(nil, head, Js.Num(f["generic_temperature"])!!, head.Temperature, head.NoneIntercept, false)
        let service = DecisionService(bundle, embedder, allowUnboundCalibration: true)
        for kv in f["calibrations"]!!.AsObject() {
            let parts = kv.Key.Split('/')
            service.SetCalibration(parts[0], parts[1], Js.Num(kv.Value)!!)
        }
        let index = f["index"]!!.AsObject()
        return service, service.RegisterIndex(Js.Clone(index["vectors"]), Js.Clone(index["ids"]), Js.Clone(index["outcomes"]))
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
            Fixture.JsonClose(Js.Parse(Js.Write(expected)), actual, []string{"p_value", "vector_tag", "model", "scorer_identity"})
            for entry in expected["answers"]!!.AsObject() {
                if Js.Str(entry.Value!!["scorer_type"]) == "generic" {
                    Assert.NotEqual(
                        Js.Str(entry.Value!!["scorer_identity"]),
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
}
