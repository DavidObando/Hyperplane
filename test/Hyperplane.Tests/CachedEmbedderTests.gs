package Hyperplane.Tests

import Hyperplane
import System
import System.Threading
import System.Threading.Tasks
import Xunit

public class CountingReader : IEmbedder {
    private let reader DeterministicEmbedder = DeterministicEmbedder(2)
    public var SyncCalls int32 = 0
    public var AsyncCalls int32 = 0
    public var LastTexts []string = []string{}
    public var LastToken CancellationToken
    public var Row []?float32 = nil
    public prop Profile EmbedderProfile -> reader.Profile

    private func Read(texts []string, cancellationToken CancellationToken) [][]float32 {
        cancellationToken.ThrowIfCancellationRequested()
        LastTexts = texts
        LastToken = cancellationToken
        let rows = reader.Embed(texts, cancellationToken)
        if let row = Row {
            for i in 0 ... rows.Length { rows[i] = row }
        }
        return rows
    }

    public func Embed(texts []string, cancellationToken CancellationToken = default(CancellationToken)) [][]float32 {
        SyncCalls += 1
        return Read(texts, cancellationToken)
    }

    public func EmbedAsync(texts []string, cancellationToken CancellationToken = default(CancellationToken)) Task[[][]float32] {
        AsyncCalls += 1
        return Task.FromResult(Read(texts, cancellationToken))
    }
}

public class CachedEmbedderTests {
    @Fact
    public func DeduplicatesMissesPreservesOrderAndUsesTheInnerAsyncApi() {
        let reader = CountingReader()
        let cache = CachedEmbedder(reader)
        using let source = CancellationTokenSource()
        let first = cache.Embed([]string{"a","b","a"}, source.Token)
        Assert.Equal([]string{"a","b"}, reader.LastTexts)
        Assert.Equal(first[0], first[2])
        Assert.Equal(1, reader.SyncCalls)
        Assert.Equal(source.Token, reader.LastToken)
        let next = cache.EmbedAsync([]string{"new","b","new"}, source.Token).GetAwaiter().GetResult()
        Assert.Equal([]string{"new"}, reader.LastTexts)
        Assert.Equal(1, reader.SyncCalls)
        Assert.Equal(1, reader.AsyncCalls)
        Assert.Equal(first[1], next[1])
        Assert.Equal(next[0], next[2])
        Assert.Equal(3L, cache.Misses)
        source.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> cache.Embed([]string{"a"}, source.Token))
        Assert.ThrowsAny[OperationCanceledException](() -> cache.EmbedAsync([]string{"a"}, source.Token).GetAwaiter().GetResult())
        Assert.Equal(1, reader.AsyncCalls)
    }

    @Fact
    public func DecisionServiceRejectsInvalidReaderRowsAndTextLengthsBeforePublication() {
        let reader = CountingReader()
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        for row in [][]float32{[]float32{0,0}, []float32{Single.NaN,1}, []float32{Single.PositiveInfinity,1}} {
            reader.Row = row
            let error = Assert.Throws[ContractError](() -> service.Vector(System.Text.Json.Nodes.JsonValue.Create("text")))
            Assert.Equal(if row[0] == 0 { "zero_vector" } else { "non_finite_vector" }, error.Code)
        }
        Assert.Equal(0L, service.EmbedCount)
        let calls = reader.SyncCalls
        for text in []string{"", String('x', 32769)} {
            Assert.Equal("text_length", Assert.Throws[ContractError](() -> service.Embed([]string{text})).Code)
        }
        Assert.Equal(calls, reader.SyncCalls)
    }
}
