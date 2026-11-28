package Hyperplane.Tests

import Hyperplane
import System
import System.Threading
import System.Threading.Tasks
import Xunit

public class CoalescingProbe : IEmbedderWithInfo, IReaderIdentity {
    public let Entered ManualResetEventSlim = ManualResetEventSlim(false)
    public let Resume ManualResetEventSlim = ManualResetEventSlim(false)
    public let SecondEntered ManualResetEventSlim = ManualResetEventSlim(false)
    public let SecondResume ManualResetEventSlim = ManualResetEventSlim(false)
    public var Calls int32 = 0
    public var BlockSecond bool = false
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
        } else if call == 2 && BlockSecond {
            SecondEntered.Set()
            SecondResume.Wait(cancellationToken)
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
    private async func Read(
        reader CoalescingEmbedder,
        texts[]string,
        withInfo bool,
        token CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        if withInfo {
            return await reader.EmbedWithInfoAsync(texts, token).ConfigureAwait(false)
        }
        let vectors = await reader.EmbedAsync(texts, token).ConfigureAwait(false)
        return EmbeddingInformation.Wrap(vectors)
    }

    @Fact
    public func CancellationAfterDequeueFiltersOnlyCancelledRows() {
        for withInfo in[]bool{false, true} {
            let inner = CoalescingProbe()
            using let reader = CoalescingEmbedder(inner, 5, 8, 1000)
            using let reached = ManualResetEventSlim()
            using let resume = ManualResetEventSlim()
            using let cancellation = CancellationTokenSource()
            let barrier = Read(reader, []string{"x", "x", "x", "x", "x"}, withInfo)
            Assert.True(inner.Entered.Wait(TimeSpan.FromSeconds(5)))
            reader.DispatchProbe = (phase string) -> {
                if phase == "before-selection" {
                    reached.Set()
                    if !resume.Wait(TimeSpan.FromSeconds(10)) {
                        throw TimeoutException()
                    }
                }
            }
            let first = Read(reader, []string{"a", "bb"}, withInfo)
            let cancelled = Read(reader, []string{"discard"}, withInfo, cancellation.Token)
            let last = Read(reader, []string{"ccc", "dddd"}, withInfo)
            inner.Resume.Set()
            try {
                Assert.True(reached.Wait(TimeSpan.FromSeconds(5)))
                cancellation.Cancel()
                Assert.ThrowsAny[OperationCanceledException](() -> cancelled.GetAwaiter().GetResult())
            } finally {
                resume.Set()
            }
            let a = first.GetAwaiter().GetResult()
            let b = last.GetAwaiter().GetResult()
            barrier.GetAwaiter().GetResult()
            Assert.Equal([]string{"a", "bb", "ccc", "dddd"}, inner.LastTexts)
            Assert.Equal(2, inner.Calls)
            Assert.Equal(1.0F, a[0].Vector[0])
            Assert.Equal(2.0F, a[1].Vector[0])
            Assert.Equal(3.0F, b[0].Vector[0])
            Assert.Equal(4.0F, b[1].Vector[0])
            if withInfo {
                Assert.Equal(1, a[0].Info!!.TokenCount)
                Assert.Equal(2, a[1].Info!!.TokenCount)
                Assert.Equal(3, b[0].Info!!.TokenCount)
                Assert.Equal(4, b[1].Info!!.TokenCount)
                Assert.True(b[1].Info!!.Truncated!!)
            }
        }
    }

    @Fact
    public func EntireDequeuedBatchCancelledBeforeDispatchSkipsReader() {
        for withInfo in[]bool{false, true} {
            let inner = CoalescingProbe()
            inner.Resume.Set()
            let reader = CoalescingEmbedder(inner, 1, 1, 0)
            using let reached = ManualResetEventSlim()
            using let resume = ManualResetEventSlim()
            using let selected = ManualResetEventSlim()
            using let cancellation = CancellationTokenSource()
            reader.DispatchProbe = (phase string) -> {
                if phase == "before-selection" {
                    reached.Set()
                    if !resume.Wait(TimeSpan.FromSeconds(10)) {
                        throw TimeoutException()
                    }
                } else if phase == "after-selection" {
                    selected.Set()
                }
            }
            let cancelled = Read(reader, []string{"cancelled"}, withInfo, cancellation.Token)
            try {
                Assert.True(reached.Wait(TimeSpan.FromSeconds(5)))
                cancellation.Cancel()
                Assert.ThrowsAny[OperationCanceledException](() -> cancelled.GetAwaiter().GetResult())
            } finally {
                resume.Set()
            }
            Assert.True(selected.Wait(TimeSpan.FromSeconds(5)))
            reader.Dispose()
            Assert.Equal(0, inner.Calls)
        }
    }

    @Fact
    public func CancellationAfterSelectionDoesNotCorruptSurvivingRows() {
        for withInfo in[]bool{false, true} {
            let inner = CoalescingProbe()
            using let reader = CoalescingEmbedder(inner, 3, 8, 1000)
            using let reached = ManualResetEventSlim()
            using let resume = ManualResetEventSlim()
            using let cancellation = CancellationTokenSource()
            let barrier = Read(reader, []string{"x", "x", "x"}, withInfo)
            Assert.True(inner.Entered.Wait(TimeSpan.FromSeconds(5)))
            reader.DispatchProbe = (phase string) -> {
                if phase == "after-selection" {
                    reached.Set()
                    if !resume.Wait(TimeSpan.FromSeconds(10)) {
                        throw TimeoutException()
                    }
                }
            }
            let first = Read(reader, []string{"a"}, withInfo)
            let cancelled = Read(reader, []string{"discard"}, withInfo, cancellation.Token)
            let last = Read(reader, []string{"bbbb"}, withInfo)
            inner.Resume.Set()
            try {
                Assert.True(reached.Wait(TimeSpan.FromSeconds(5)))
                cancellation.Cancel()
                Assert.ThrowsAny[OperationCanceledException](() -> cancelled.GetAwaiter().GetResult())
            } finally {
                resume.Set()
            }
            let a = first.GetAwaiter().GetResult()
            let b = last.GetAwaiter().GetResult()
            barrier.GetAwaiter().GetResult()
            Assert.Equal([]string{"a", "discard", "bbbb"}, inner.LastTexts)
            Assert.Equal(2, inner.Calls)
            Assert.Equal(1.0F, a[0].Vector[0])
            Assert.Equal(4.0F, b[0].Vector[0])
            if withInfo {
                Assert.Equal(1, a[0].Info!!.TokenCount)
                Assert.Equal(4, b[0].Info!!.TokenCount)
                Assert.True(b[0].Info!!.Truncated!!)
            }
        }
    }

    @Fact
    public func CancellationAfterReaderDispatchDoesNotCancelSharedWork() {
        for withInfo in[]bool{false, true} {
            let inner = CoalescingProbe()
            using let reader = CoalescingEmbedder(inner, 3, 8, 1000)
            using let cancellation = CancellationTokenSource()
            let barrier = Read(reader, []string{"x", "x", "x"}, withInfo)
            Assert.True(inner.Entered.Wait(TimeSpan.FromSeconds(5)))
            let first = Read(reader, []string{"a"}, withInfo)
            let cancelled = Read(reader, []string{"discard"}, withInfo, cancellation.Token)
            let last = Read(reader, []string{"bbbb"}, withInfo)
            inner.BlockSecond = true
            inner.Resume.Set()
            try {
                Assert.True(inner.SecondEntered.Wait(TimeSpan.FromSeconds(5)))
                cancellation.Cancel()
                Assert.ThrowsAny[OperationCanceledException](() -> cancelled.GetAwaiter().GetResult())
            } finally {
                inner.SecondResume.Set()
            }
            let a = first.GetAwaiter().GetResult()
            let b = last.GetAwaiter().GetResult()
            barrier.GetAwaiter().GetResult()
            Assert.Equal([]string{"a", "discard", "bbbb"}, inner.LastTexts)
            Assert.Equal(2, inner.Calls)
            Assert.Equal(1.0F, a[0].Vector[0])
            Assert.Equal(4.0F, b[0].Vector[0])
            if withInfo {
                Assert.Equal(1, a[0].Info!!.TokenCount)
                Assert.Equal(4, b[0].Info!!.TokenCount)
            }
        }
    }

    @Fact
    public func DisposalBeforeSelectionCompletesDequeuedBatchWithoutCallingReader() {
        for withInfo in[]bool{false, true} {
            let inner = CoalescingProbe()
            inner.Resume.Set()
            let reader = CoalescingEmbedder(inner, 1, 1, 0)
            using let reached = ManualResetEventSlim()
            using let resume = ManualResetEventSlim()
            using let disposing = ManualResetEventSlim()
            reader.DispatchProbe = (phase string) -> {
                if phase == "before-selection" {
                    reached.Set()
                    if !resume.Wait(TimeSpan.FromSeconds(10)) {
                        throw TimeoutException()
                    }
                } else if phase == "disposing" {
                    disposing.Set()
                }
            }
            let waiting = Read(reader, []string{"pending"}, withInfo)
            Assert.True(reached.Wait(TimeSpan.FromSeconds(5)))
            let disposal = TestWorker.Run(() -> reader.Dispose())
            try {
                Assert.True(disposing.Wait(TimeSpan.FromSeconds(5)))
            } finally {
                resume.Set()
            }
            disposal.GetAwaiter().GetResult()
            Assert.Throws[ObjectDisposedException](() -> waiting.GetAwaiter().GetResult())
            Assert.Equal(0, inner.Calls)
        }
    }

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
