package Hyperplane.Tests

import Hyperplane
import System
import System.IO
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks
import Xunit

public class CountingReader : IEmbedder {
    private let reader DeterministicEmbedder = DeterministicEmbedder(2)
    public var SyncCalls int32 = 0
    public var AsyncCalls int32 = 0
    public var LastTexts[]string = []string{}
    public var LastToken CancellationToken
    public var Row[]?float32 = nil
    public prop Profile EmbedderProfile -> reader.Profile

    private func Read(texts[]string, cancellationToken CancellationToken)[][]float32 {
        cancellationToken.ThrowIfCancellationRequested()
        LastTexts = texts
        LastToken = cancellationToken
        let rows = reader.Embed(texts, cancellationToken)
        if let row = Row {
            for i in 0 ... rows.Length {
                rows[i] = row
            }
        }
        return rows
    }

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        SyncCalls += 1
        return Read(texts, cancellationToken)
    }

    public func EmbedAsync(texts[]string, cancellationToken CancellationToken = default(CancellationToken)) Task[
        [][]float32
    ] {
        AsyncCalls += 1
        return Task.FromResult(Read(texts, cancellationToken))
    }
}

public class InformedReader : IEmbedderWithInfo {
    private let reader DeterministicEmbedder = DeterministicEmbedder(2)
    public var Calls int32 = 0
    public var AfterRead Action? = nil
    public prop Profile EmbedderProfile -> reader.Profile

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 ->
    EmbeddingInformation.Vectors(EmbedWithInfo(texts, cancellationToken))

    public func EmbedAsync(texts[]string, cancellationToken CancellationToken = default(CancellationToken)) Task[
        [][]float32
    ] ->
    Task.FromResult(Embed(texts, cancellationToken))

    public func EmbedWithInfo(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        cancellationToken.ThrowIfCancellationRequested()
        Calls += 1
        let vectors = reader.Embed(texts, cancellationToken)
        let rows = [texts.Length]EmbeddingRow
        for i in 0 ... rows.Length {
            let info = if texts[i] == "unknown" {
                nil
            } else {
                EmbeddingInfo(texts[i].Length, texts[i].Length > 4)
            }
            rows[i] = EmbeddingRow(vectors[i], info)
        }
        AfterRead?.Invoke()
        return rows
    }

    public func EmbedWithInfoAsync(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[[]EmbeddingRow] ->
    Task.FromResult(EmbedWithInfo(texts, cancellationToken))
}

public class CachedEmbedderTests {
    @Fact
    public func InformationSurvivesMemoryAndDiskCachesAndLegacyVectorsStayUnknown() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        try {
            let reader = InformedReader()
            let cache = CachedEmbedder(reader, directory: directory)
            let rows = cache.EmbedWithInfo([]string{"long text", "hi", "long text"})
            Assert.True(rows[0].Info!!.Truncated!!)
            Assert.False(rows[1].Info!!.Truncated!!)
            Assert.Equal(9, rows[2].Info!!.TokenCount!!)
            Assert.Equal(1, reader.Calls)
            let disk = CachedEmbedder(reader, directory: directory)
            let next = disk.EmbedWithInfoAsync([]string{"hi", "new", "long text", "new"}).GetAwaiter().GetResult()
            Assert.False(next[0].Info!!.Truncated!!)
            Assert.True(next[2].Info!!.Truncated!!)
            Assert.Equal(next[1].Info, next[3].Info)
            Assert.Equal(2, reader.Calls)
            let legacyText = "legacy"
            let key = EmbeddingKeys.Key(reader.Profile, legacyText)
            let bytes = [8]byte
            Buffer.BlockCopy([]float32{1, 0}, 0, bytes, 0, 8)
            File.WriteAllBytes(Path.Combine(directory, key + ".f32"), bytes)
            let legacy = disk.EmbedWithInfo([]string{legacyText})[0]
            Assert.Null(legacy.Info)
            using let source = CancellationTokenSource()
            source.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> disk.EmbedWithInfo([]string{"hi"}, source.Token))
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func TextAnswerMetadataFollowsStateNotQuestionAndUnknownIsOmitted() {
        let reader = InformedReader()
        let cache = CachedEmbedder(reader)
        let service = DecisionService(HeadBundle.Heuristic(2), cache)
        let request = Js.Parse(
            "{\"model\":\"" +
                service.Profile.Id +
                "\",\"state\":\"long text\",\"questions\":{\"q\":{\"type\":\"choice\",\"instructions\":\"hi\",\"criteria\":{\"yes\":\"yes\",\"no\":\"no\"}}}}"
        )
        for i in 0 ... 2 {
            let answer = DecisionsApi.Decide(service, request)["answers"]!!["q"]!!
            Assert.True(Js.Bool(answer["hyperplane"]!!["truncated"])!!)
            Assert.Equal(9, Js.Int(answer["venn"]!!["token_count"])!!)
        }
        let nativeRequest = Js.Parse(
            "{\"state\":{\"texts\":[\"hi\",\"long text\",\"hi\"]},\"questions\":{\"q\":{\"type\":\"IndexApply\",\"instructions_vec\":[1,0],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        )
        let native = service.Decide(nativeRequest)["answers"]!!["q"]!!
        Assert.True(Js.Bool(native["truncated"])!!)
        Assert.False(Js.Bool(native["rows"]!![0]!!["truncated"])!!)
        Assert.True(Js.Bool(native["rows"]!![1]!!["truncated"])!!)
        Assert.Equal(2, Js.Int(native["rows"]!![2]!!["token_count"])!!)
        nativeRequest!!["state"] = Js.Parse("{\"texts\":[\"hi\",\"unknown\"]}")
        let mixedUnknown = service.Decide(nativeRequest)["answers"]!!["q"]!!.AsObject()
        Assert.False(mixedUnknown.ContainsKey("truncated"))
        Assert.False(mixedUnknown["rows"]!![1]!!.AsObject().ContainsKey("truncated"))
        nativeRequest!!["state"] = Js.Parse("{\"texts\":[\"long text\",\"unknown\"]}")
        let mixedTrue = service.Decide(nativeRequest)["answers"]!!["q"]!!.AsObject()
        Assert.True(Js.Bool(mixedTrue["truncated"])!!)
        nativeRequest!!["state"] = Js.Parse("{\"vectors\":[[1,0],[0,1]]}")
        let vectors = service.Decide(nativeRequest)["answers"]!!["q"]!!.AsObject()
        Assert.False(vectors.ContainsKey("truncated"))

        let unknown = DecisionService(HeadBundle.Heuristic(2), CachedEmbedder(CountingReader()))
        let unknownRequest = Js.Parse(Js.Write(request).Replace(service.Profile.Id, unknown.Profile.Id))
        let answer = DecisionsApi.Decide(unknown, unknownRequest)["answers"]!!["q"]!!["hyperplane"]!!.AsObject()
        Assert.False(answer.ContainsKey("truncated"))
        Assert.False(answer.ContainsKey("token_count"))
    }

    @Fact
    public func CancellationAfterReaderWorkDoesNotPublishPartialInformation() {
        let reader = InformedReader()
        let cache = CachedEmbedder(reader)
        using let source = CancellationTokenSource()
        reader.AfterRead = () -> source.Cancel()
        Assert.ThrowsAny[OperationCanceledException](
            () -> cache.EmbedWithInfo([]string{"long text", "hi"}, source.Token)
        )
        reader.AfterRead = nil
        let rows = cache.EmbedWithInfo([]string{"long text", "hi"})
        Assert.Equal(2, reader.Calls)
        Assert.True(rows[0].Info!!.Truncated!!)
        Assert.False(rows[1].Info!!.Truncated!!)
    }

    @Fact
    public func DeduplicatesMissesPreservesOrderAndUsesTheInnerAsyncApi() {
        let reader = CountingReader()
        let cache = CachedEmbedder(reader)
        using let source = CancellationTokenSource()
        let first = cache.Embed([]string{"a", "b", "a"}, source.Token)
        Assert.Equal([]string{"a", "b"}, reader.LastTexts)
        Assert.Equal(first[0], first[2])
        Assert.Equal(1, reader.SyncCalls)
        Assert.Equal(source.Token, reader.LastToken)
        let next = cache.EmbedAsync([]string{"new", "b", "new"}, source.Token).GetAwaiter().GetResult()
        Assert.Equal([]string{"new"}, reader.LastTexts)
        Assert.Equal(1, reader.SyncCalls)
        Assert.Equal(1, reader.AsyncCalls)
        Assert.Equal(first[1], next[1])
        Assert.Equal(next[0], next[2])
        Assert.Equal(3L, cache.Misses)
        source.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> cache.Embed([]string{"a"}, source.Token))
        Assert.ThrowsAny[OperationCanceledException](
            () -> cache.EmbedAsync([]string{"a"}, source.Token).GetAwaiter().GetResult()
        )
        Assert.Equal(1, reader.AsyncCalls)
    }

    @Fact
    public func DecisionServiceRejectsInvalidReaderRowsAndTextLengthsBeforePublication() {
        let reader = CountingReader()
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        for row in[][]float32{[]float32{0, 0}, []float32{Single.NaN, 1}, []float32{Single.PositiveInfinity, 1}} {
            reader.Row = row
            let error = Assert.Throws[ContractError](
                () -> service.Vector(System.Text.Json.Nodes.JsonValue.Create("text"))
            )
            Assert.Equal(
                if row[0] == 0 {
                    "zero_vector"
                } else {
                    "non_finite_vector"
                },
                error.Code
            )
        }
        Assert.Equal(0L, service.EmbedCount)
        let calls = reader.SyncCalls
        for text in[]string{"", String('x', 32769)} {
            Assert.Equal("text_length", Assert.Throws[ContractError](() -> service.Embed([]string{text})).Code)
        }
        Assert.Equal(calls, reader.SyncCalls)
    }
}
