package Hyperplane.Tests

import Hyperplane
import System
import System.Threading
import System.Threading.Tasks
import Xunit

public class CoalescingProbe : IEmbedderWithInfo, IReaderIdentity {
    public let Entered ManualResetEventSlim = ManualResetEventSlim(false)
    public let Resume ManualResetEventSlim = ManualResetEventSlim(false)
    public var Calls int32 = 0
    public var Fail bool = false
    public var WrongCount bool = false
    public var LastTexts[]string = []string{}
    public prop Profile EmbedderProfile -> DeterministicEmbedder(2).Profile
    public prop ReaderIdentity ReaderIdentity? -> ReaderIdentity(
        "digest",
        "mean",
        2,
        "backend",
        "cpu",
        512,
        16,
        "enabled",
        "prefix",
        true
    )

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        return EmbeddingInformation.Vectors(EmbedWithInfo(texts, cancellationToken))
    }

    public func EmbedWithInfo(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        let call = Interlocked.Increment(&Calls)
        if call == 1 {
            Entered.Set()
            Resume.Wait(cancellationToken)
        }
        if Fail {
            throw InvalidOperationException("reader failure")
        }
        if WrongCount {
            return [0]EmbeddingRow
        }
        LastTexts = texts
        let result = [texts.Length]EmbeddingRow
        for i in 0 ... texts.Length {
            result[i] = EmbeddingRow(
                []float32{float32(texts[i].Length), 1.0F},
                EmbeddingInfo(texts[i].Length, texts[i].Length > 3)
            )
        }
        return result
    }

    public func EmbedWithInfoAsync(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[[]EmbeddingRow] {
        return Task.FromResult(EmbedWithInfo(texts, cancellationToken))
    }
}

public class CoalescingEmbedderTests {
    @Fact
    public func PreservesOrderMetadataAndIdentityAcrossCalls() {
        let inner = CoalescingProbe()
        using let reader = CoalescingEmbedder(inner, 4, 8, 50)
        Assert.Equal(inner.Profile, reader.Profile)
        Assert.Equal(inner.ReaderIdentity, reader.ReaderIdentity)
        let first = reader.EmbedWithInfoAsync([]string{"first"})
        Assert.True(inner.Entered.Wait(TimeSpan.FromSeconds(5)))
        let second = reader.EmbedWithInfoAsync([]string{"a", "bbb"})
        let third = reader.EmbedWithInfoAsync([]string{"cccc"})
        inner.Resume.Set()
        first.GetAwaiter().GetResult()
        let a = second.GetAwaiter().GetResult()
        let b = third.GetAwaiter().GetResult()
        Assert.Equal(2, inner.Calls)
        Assert.Equal([]string{"a", "bbb", "cccc"}, inner.LastTexts)
        Assert.Equal(1, a[0].Info!!.TokenCount)
        Assert.Equal(3, a[1].Info!!.TokenCount)
        Assert.Equal(4, b[0].Info!!.TokenCount)
        Assert.True(b[0].Info!!.Truncated!!)
        Assert.Equal(4.0F, b[0].Vector[0])
    }

    @Fact
    public func CancelledWaiterDoesNotCancelSharedWork() {
        let inner = CoalescingProbe()
        using let reader = CoalescingEmbedder(inner, 2, 8, 50)
        let blocking = reader.EmbedWithInfoAsync([]string{"block"})
        Assert.True(inner.Entered.Wait(TimeSpan.FromSeconds(5)))
        using let cancellation = CancellationTokenSource()
        let cancelled = reader.EmbedWithInfoAsync([]string{"cancel"}, cancellation.Token)
        let surviving = reader.EmbedWithInfoAsync([]string{"survive"})
        cancellation.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> cancelled.GetAwaiter().GetResult())
        inner.Resume.Set()
        blocking.GetAwaiter().GetResult()
        Assert.Equal(7, surviving.GetAwaiter().GetResult()[0].Info!!.TokenCount)
    }

    @Fact
    public func CancellationDuringSharedWorkDoesNotCancelOtherWaiters() {
        let inner = CoalescingProbe()
        using let reader = CoalescingEmbedder(inner, 2, 8, 1000)
        using let cancellation = CancellationTokenSource()
        let cancelled = reader.EmbedWithInfoAsync([]string{"cancel"}, cancellation.Token)
        let surviving = reader.EmbedWithInfoAsync([]string{"survive"})
        Assert.True(inner.Entered.Wait(TimeSpan.FromSeconds(5)))
        cancellation.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> cancelled.GetAwaiter().GetResult())
        inner.Resume.Set()
        Assert.Equal(7, surviving.GetAwaiter().GetResult()[0].Info!!.TokenCount)
        Assert.Equal(1, inner.Calls)
    }

    @Fact
    public func LargeRequestsAreSplitAndPreserveOrdering() {
        let inner = CoalescingProbe()
        inner.Resume.Set()
        using let reader = CoalescingEmbedder(inner, 2, 8, 0)
        let rows = reader.EmbedWithInfo([]string{"a", "bb", "ccc", "dddd", "eeeee"})
        Assert.Equal(3, inner.Calls)
        for i in 0 ... rows.Length {
            Assert.Equal(i + 1, rows[i].Info!!.TokenCount)
        }
    }

    @Fact
    public func ConcurrentDecisionsReachSharedReaderAndPreserveMetadata() {
        let inner = CoalescingProbe()
        using let reader = CoalescingEmbedder(inner, 2, 8, 1000)
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        let question = Js.Parse(
            "{\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}"
        )!!.AsObject()
        let reference = service.RegisterQuestion(question)
        using let enqueued = CountdownEvent(2)
        let decide = (text string) -> {
            using let probe = OperationProbe.Enter(
                (phase string) -> {
                    if phase == "coalescing-enqueued" {
                        enqueued.Signal()
                    }
                }
            )
            let request = Js.Parse(
                "{\"state\":\"" + text + "\",\"questions\":{\"q\":{\"question_ref\":\"" + reference + "\"}}}"
            )
            return service.Decide(request)
        }
        let a = TestWorker.Run(() -> decide("a"))
        let b = TestWorker.Run(() -> decide("bbbb"))
        try {
            Assert.True(enqueued.Wait(TimeSpan.FromSeconds(5)))
            Assert.True(inner.Entered.Wait(TimeSpan.FromSeconds(5)))
        } finally {
            inner.Resume.Set()
        }
        Assert.Equal(1, Js.Int(a.GetAwaiter().GetResult()["answers"]!!["q"]!!["token_count"]))
        Assert.Equal(4, Js.Int(b.GetAwaiter().GetResult()["answers"]!!["q"]!!["token_count"]))
        Assert.Equal("prefix", Js.Str(b.Result["answers"]!!["q"]!!["reader_identity"]!!["prompt_prefix"]))
        Assert.Equal(1, inner.Calls)
    }

    @Fact
    public func CapacityWaitersCanCancelOrObserveDisposal() {
        let inner = CoalescingProbe()
        let reader = CoalescingEmbedder(inner, 1, 1, 0)
        let active = reader.EmbedWithInfoAsync([]string{"active"})
        Assert.True(inner.Entered.Wait(TimeSpan.FromSeconds(5)))
        let queued = reader.EmbedWithInfoAsync([]string{"queued"})
        using let cancel = CancellationTokenSource()
        let waiting = reader.EmbedWithInfoAsync([]string{"waiting"}, cancel.Token)
        cancel.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> waiting.GetAwaiter().GetResult())
        let disposed = reader.EmbedWithInfoAsync([]string{"disposed"})
        reader.Dispose()
        Assert.ThrowsAny[Exception](() -> active.GetAwaiter().GetResult())
        Assert.Throws[ObjectDisposedException](() -> queued.GetAwaiter().GetResult())
        Assert.Throws[ObjectDisposedException](() -> disposed.GetAwaiter().GetResult())
    }

    @Fact
    public func DisposeCancelsActiveAndQueuedWorkAndReleasesOwnership() {
        let inner = CoalescingProbe()
        let reader = CoalescingEmbedder(inner, 2, 8, 0)
        let active = reader.EmbedWithInfoAsync([]string{"active"})
        Assert.True(inner.Entered.Wait(TimeSpan.FromSeconds(5)))
        let queued = reader.EmbedWithInfoAsync([]string{"queued"})
        reader.Dispose()
        Assert.ThrowsAny[Exception](() -> active.GetAwaiter().GetResult())
        Assert.Throws[ObjectDisposedException](() -> queued.GetAwaiter().GetResult())
        Assert.Throws[ObjectDisposedException](() -> reader.Embed([]string{}))
        using let next = CoalescingEmbedder(inner)
    }

    @Fact
    public func ReaderFailureReachesEachWaiterAndOwnerIsExclusive() {
        let inner = CoalescingProbe()
        using let reader = CoalescingEmbedder(inner, 2, 8, 50)
        Assert.Throws[InvalidOperationException](() -> CoalescingEmbedder(inner))
        let first = reader.EmbedWithInfoAsync([]string{"block"})
        Assert.True(inner.Entered.Wait(TimeSpan.FromSeconds(5)))
        let second = reader.EmbedWithInfoAsync([]string{"a"})
        let third = reader.EmbedWithInfoAsync([]string{"bb"})
        inner.Fail = true
        inner.Resume.Set()
        Assert.Throws[InvalidOperationException](() -> first.GetAwaiter().GetResult())
        Assert.Throws[InvalidOperationException](() -> second.GetAwaiter().GetResult())
        Assert.Throws[InvalidOperationException](() -> third.GetAwaiter().GetResult())
        inner.Fail = false
        Assert.Equal(2, reader.EmbedWithInfo([]string{"ok"})[0].Info!!.TokenCount)
    }

    @Fact
    public func InvalidReaderRowCountKeepsServiceContractError() {
        let inner = CoalescingProbe()
        inner.Resume.Set()
        inner.WrongCount = true
        using let reader = CoalescingEmbedder(inner, 2, 8, 0)
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        let request = Js.Parse(
            "{\"state\":\"text\",\"questions\":{\"q\":{\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        )
        Assert.Equal("reader_rows", Assert.Throws[ContractError](() -> service.Decide(request)).Code)
    }
}
