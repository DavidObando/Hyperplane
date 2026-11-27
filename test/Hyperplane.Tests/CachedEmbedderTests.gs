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
    public var VectorCalls int32 = 0
    public var AsyncVectorCalls int32 = 0
    public var LastTexts[]string = []string{}
    public var AfterRead Action? = nil
    public var AfterVector Action? = nil
    public var Partial bool = false
    public prop Profile EmbedderProfile -> reader.Profile

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        cancellationToken.ThrowIfCancellationRequested()
        VectorCalls += 1
        LastTexts = texts
        let rows = reader.Embed(texts, cancellationToken)
        AfterVector?.Invoke()
        return rows
    }

    public func EmbedAsync(texts[]string, cancellationToken CancellationToken = default(CancellationToken)) Task[
        [][]float32
    ] {
        AsyncVectorCalls += 1
        return Task.FromResult(Embed(texts, cancellationToken))
    }

    public func EmbedWithInfo(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        cancellationToken.ThrowIfCancellationRequested()
        Calls += 1
        LastTexts = texts
        let vectors = reader.Embed(texts, cancellationToken)
        let rows = [texts.Length]EmbeddingRow
        for i in 0 ... rows.Length {
            let info = if texts[i] == "unknown" {
                nil
            } else if Partial {
                EmbeddingInfo(texts[i].Length, nil)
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
    public func InformationSurvivesMemoryAndDiskCachesAndLegacyVectorsAreRefreshed() {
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
            Assert.True(legacy.Info!!.Truncated!!)
            Assert.NotEqual([]float32{1, 0}, legacy.Vector)
            let previousText = "old unknown"
            let old = [20]byte
            Buffer.BlockCopy(BitConverter.GetBytes(1), 0, old, 0, 4)
            Buffer.BlockCopy(BitConverter.GetBytes(-1), 0, old, 4, 4)
            Buffer.BlockCopy(BitConverter.GetBytes(-1), 0, old, 8, 4)
            Buffer.BlockCopy([]float32{1, 0}, 0, old, 12, 8)
            File.WriteAllBytes(
                Path.Combine(directory, EmbeddingKeys.Key(reader.Profile, previousText) + ".embedding"),
                old
            )
            Assert.True(disk.EmbedWithInfo([]string{previousText})[0].Info!!.Truncated!!)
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
    public func VectorBatchesStayBatchedAndInformationRefreshesOnlyOnce() {
        let reader = InformedReader()
        let cache = CachedEmbedder(reader)
        let first = cache.Embed([]string{"long text", "hi", "long text"})
        Assert.Equal([]string{"long text", "hi"}, reader.LastTexts)
        Assert.Equal(1, reader.VectorCalls)
        Assert.Equal(0, reader.Calls)
        Assert.Equal(first[0], first[2])
        let info = cache.EmbedWithInfoAsync([]string{"hi", "long text", "hi"}).GetAwaiter().GetResult()
        Assert.Equal([]string{"hi", "long text"}, reader.LastTexts)
        Assert.False(info[0].Info!!.Truncated!!)
        Assert.True(info[1].Info!!.Truncated!!)
        Assert.Equal(info[0].Info, info[2].Info)
        Assert.Equal(1, reader.Calls)
        cache.Embed([]string{"hi", "long text"})
        Assert.Equal(1, reader.VectorCalls)
        Assert.True(cache.EmbedWithInfo([]string{"long text"})[0].Info!!.Truncated!!)
        let asyncRows = cache.EmbedAsync([]string{"new text", "short", "new text"}).GetAwaiter().GetResult()
        Assert.Equal(1, reader.AsyncVectorCalls)
        Assert.Equal([]string{"new text", "short"}, reader.LastTexts)
        Assert.Equal(asyncRows[0], asyncRows[2])
        let refreshed = cache.EmbedWithInfo([]string{"new text", "short"})
        Assert.True(refreshed[0].Info!!.Truncated!!)
        Assert.True(refreshed[1].Info!!.Truncated!!)
        Assert.Equal(2, reader.Calls)
    }

    @Fact
    public func MultipleInstancesUpgradeLegacyAndNeverDowngradeInformation() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        try {
            let reader = InformedReader()
            let first = CachedEmbedder(reader, directory: directory)
            let second = CachedEmbedder(reader, directory: directory)
            first.Embed([]string{"long text", "hi"})
            let rows = second.EmbedWithInfo([]string{"long text", "hi"})
            Assert.True(rows[0].Info!!.Truncated!!)
            Assert.False(rows[1].Info!!.Truncated!!)
            let calls = reader.Calls
            Assert.True(first.EmbedWithInfo([]string{"long text"})[0].Info!!.Truncated!!)
            Assert.Equal(calls, reader.Calls)
            let third = CachedEmbedder(reader, directory: directory)
            reader.AfterVector = () -> {
                reader.AfterVector = nil
                third.EmbedWithInfo([]string{"racing input"})
            }
            first.Embed([]string{"racing input"})
            let fourth = CachedEmbedder(reader, directory: directory)
            let afterRace = fourth.EmbedWithInfo([]string{"racing input"})[0]
            Assert.True(afterRace.Info!!.Truncated!!)
            Assert.Equal(2, reader.Calls)
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func UnknownInformationIsNotRepeatedWithinAnInstance() {
        let reader = InformedReader()
        let cache = CachedEmbedder(reader)
        cache.Embed([]string{"unknown"})
        Assert.Null(cache.EmbedWithInfo([]string{"unknown"})[0].Info)
        Assert.Null(cache.EmbedWithInfoAsync([]string{"unknown", "unknown"}).GetAwaiter().GetResult()[0].Info)
        Assert.Equal(1, reader.Calls)
    }

    @Fact
    public func ConcurrentPartialInformationCannotReplaceCompleteInformation() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        try {
            let reader = InformedReader()
            let first = CachedEmbedder(reader, directory: directory)
            let second = CachedEmbedder(reader, directory: directory)
            reader.Partial = true
            reader.AfterRead = () -> {
                reader.AfterRead = nil
                reader.Partial = false
                second.EmbedWithInfo([]string{"long text"})
            }
            Assert.Null(first.EmbedWithInfo([]string{"long text"})[0].Info!!.Truncated)
            let third = CachedEmbedder(reader, directory: directory)
            Assert.True(third.EmbedWithInfo([]string{"long text"})[0].Info!!.Truncated!!)
            Assert.True(first.EmbedWithInfo([]string{"long text"})[0].Info!!.Truncated!!)
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func ServiceOnlyRequestsInformationForActualAnswerStates() {
        let reader = InformedReader()
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        service.Embed([]string{"first", "second"})
        Assert.Equal([]string{"first", "second"}, reader.LastTexts)
        Assert.Equal(1, reader.VectorCalls)
        Assert.Equal(0, reader.Calls)
        service.Vector(Js.Parse("{\"texts\":[\"question\", \"option\"]}"))
        Assert.Equal(2, reader.VectorCalls)
        Assert.Equal(0, reader.Calls)
        let request = Js.Parse(
            "{\"model\":\"" +
                service.Profile.Id +
                "\",\"state\":\"long text\",\"questions\":{\"q\":{\"type\":\"choice\",\"instructions\":\"instruction\",\"criteria\":{\"a\":\"first option\",\"b\":\"second option\"}}}}"
        )
        let answer = DecisionsApi.Decide(service, request)["answers"]!!["q"]!!["hyperplane"]!!
        Assert.True(Js.Bool(answer["truncated"])!!)
        Assert.Equal(1, reader.Calls)
        Assert.True(reader.VectorCalls > 2)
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
        cache.Embed([]string{"long text", "hi", "async text"})
        using let source = CancellationTokenSource()
        reader.AfterRead = () -> source.Cancel()
        Assert.ThrowsAny[OperationCanceledException](
            () -> cache.EmbedWithInfo([]string{"long text", "hi"}, source.Token)
        )
        reader.AfterRead = nil
        Assert.Equal(1, reader.VectorCalls)
        let rows = cache.EmbedWithInfo([]string{"long text", "hi"})
        Assert.Equal(2, reader.Calls)
        Assert.True(rows[0].Info!!.Truncated!!)
        Assert.False(rows[1].Info!!.Truncated!!)
        using let asyncSource = CancellationTokenSource()
        reader.AfterRead = () -> asyncSource.Cancel()
        Assert.ThrowsAny[OperationCanceledException](
            () -> cache.EmbedWithInfoAsync([]string{"async text"}, asyncSource.Token).GetAwaiter().GetResult()
        )
        reader.AfterRead = nil
        Assert.True(cache.EmbedWithInfoAsync([]string{"async text"}).GetAwaiter().GetResult()[0].Info!!.Truncated!!)
        Assert.Equal(4, reader.Calls)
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
