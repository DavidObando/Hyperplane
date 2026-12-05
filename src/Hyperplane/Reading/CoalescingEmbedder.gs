package Hyperplane

import System
import System.Collections.Generic
import System.Diagnostics
import System.Runtime.CompilerServices
import System.Threading
import System.Threading.Tasks

internal class CoalescingRequest {
    public let Texts[]string
    public let WithInfo bool
    public let Token CancellationToken
    public let Completion TaskCompletionSource[[]EmbeddingRow] = TaskCompletionSource[[]EmbeddingRow](
        TaskCreationOptions.RunContinuationsAsynchronously
    )

    public init(texts[]string, withInfo bool, token CancellationToken) {
        Texts = texts
        WithInfo = withInfo
        Token = token
    }
}

// Owns a single worker, but not the wrapped reader. Use one wrapper for every concurrent user of that reader.
public class CoalescingEmbedder : IEmbedderWithInfo,
IEmbeddingInfoAvailability,
IReaderIdentity,
IReaderValidation,
IDisposable {
    shared {
        private let owners ConditionalWeakTable[IEmbedder, Object] = ConditionalWeakTable[IEmbedder, Object]()
        private let ownersGate Object = Object()
    }
    private let inner IEmbedder
    private let owner Object = Object()
    private let gate Object = Object()
    private let pending Queue[CoalescingRequest] = Queue[CoalescingRequest]()
    private let slots SemaphoreSlim
    private let shutdown CancellationTokenSource = CancellationTokenSource()
    private let worker Task
    private let maximumBatchSize int32
    private let delay TimeSpan
    private var disposed bool = false
    internal var DispatchProbe Action[string]? = nil

    public init(inner IEmbedder, maximumBatchSize int32 = 32, queueCapacity int32 = 256, delayMilliseconds int32 = 2) {
        if maximumBatchSize < 1 {
            throw ArgumentOutOfRangeException("maximumBatchSize")
        }
        if queueCapacity < 1 {
            throw ArgumentOutOfRangeException("queueCapacity")
        }
        if delayMilliseconds < 0 || delayMilliseconds > 1000 {
            throw ArgumentOutOfRangeException("delayMilliseconds")
        }
        this.inner = inner
        this.maximumBatchSize = maximumBatchSize
        delay = TimeSpan.FromMilliseconds(float64(delayMilliseconds))
        slots = SemaphoreSlim(queueCapacity, queueCapacity)
        lock ownersGate {
            if owners.TryGetValue(inner, out let existing) {
                throw InvalidOperationException("The reader already has a coalescing owner")
            }
            owners.Add(inner, owner)
        }
        try {
            if ExecutionContext.IsFlowSuppressed() {
                worker = StartWorker()
            } else {
                using let suppressed = ExecutionContext.SuppressFlow()
                worker = StartWorker()
            }
        } catch (Exception) {
            lock ownersGate {
                owners.Remove(inner)
            }
            rethrow
        }
    }

    private func StartWorker() Task -> Task.Factory.StartNew(
        () -> Run(),
        CancellationToken.None,
        TaskCreationOptions.LongRunning,
        TaskScheduler.Default
    )

    public prop Profile EmbedderProfile -> inner.Profile
    public prop ReaderIdentity ReaderIdentity? -> (inner as IReaderIdentity)?.ReaderIdentity

    public func ValidateReader() {
        lock gate {
            if disposed {
                throw ObjectDisposedException("CoalescingEmbedder")
            }
        }
        if let validation = inner as IReaderValidation {
            validation.ValidateReader()
        }
    }
    public prop MayProvideEmbeddingInfo bool {
        get {
            if !(inner is IEmbedderWithInfo) {
                return false
            }
            if let availability = inner as IEmbeddingInfoAvailability {
                return availability.MayProvideEmbeddingInfo
            }
            return true
        }
    }

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        return EmbeddingInformation.Vectors(Submit(texts, false, cancellationToken).GetAwaiter().GetResult())
    }

    public async func EmbedAsync(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[][]float32 {
        return EmbeddingInformation.Vectors(await Submit(texts, false, cancellationToken).ConfigureAwait(false))
    }

    public func EmbedWithInfo(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        return Submit(texts, true, cancellationToken).GetAwaiter().GetResult()
    }

    public func EmbedWithInfoAsync(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[[]EmbeddingRow] {
        return Submit(texts, true, cancellationToken)
    }

    private async func Submit(texts[]string, withInfo bool, token CancellationToken)[]EmbeddingRow {
        token.ThrowIfCancellationRequested()
        ValidateReader()
        if texts.Length == 0 {
            return [0]EmbeddingRow
        }
        let input = (texts.Clone() as []string)!!
        if input.Length <= maximumBatchSize {
            let single = await SubmitChunk(input, withInfo, token).ConfigureAwait(false)
            ValidateReader()
            return single
        }
        let result = [input.Length]EmbeddingRow
        var offset = 0
        while offset < input.Length {
            let size = Math.Min(maximumBatchSize, input.Length - offset)
            let chunk = [size]string
            Array.Copy(input, offset, chunk, 0, size)
            let rows = await SubmitChunk(chunk, withInfo, token).ConfigureAwait(false)
            Array.Copy(rows, 0, result, offset, size)
            offset += size
        }
        ValidateReader()
        return result
    }

    private async func SubmitChunk(texts[]string, withInfo bool, token CancellationToken)[]EmbeddingRow {
        await slots.WaitAsync(token).ConfigureAwait(false)
        let request = CoalescingRequest(texts, withInfo, token)
        lock gate {
            if disposed {
                slots.Release()
                throw ObjectDisposedException("CoalescingEmbedder")
            }
            pending.Enqueue(request)
            Monitor.Pulse(gate)
        }
        OperationProbe.Reach("coalescing-enqueued")
        return await request.Completion.Task.WaitAsync(token).ConfigureAwait(false)
    }

    private func Run() {
        while true {
            let batch = List[CoalescingRequest]()
            var count = 0
            lock gate {
                while pending.Count == 0 && !disposed {
                    Monitor.Wait(gate)
                }
                if disposed {
                    return
                }
                let started = Stopwatch.GetTimestamp()
                while true {
                    while pending.Count > 0 {
                        let next = pending.Peek()
                        if next.Token.IsCancellationRequested {
                            pending.Dequeue()
                            slots.Release()
                            next.Completion.TrySetCanceled(next.Token)
                        } else if count +
                            next.Texts.Length <= maximumBatchSize &&
                            (batch.Count == 0 || !MayProvideEmbeddingInfo || batch[0].WithInfo == next.WithInfo) {
                            batch.Add(pending.Dequeue())
                            slots.Release()
                            count += next.Texts.Length
                        } else {
                            break
                        }
                    }
                    if count == maximumBatchSize || pending.Count > 0 || disposed {
                        break
                    }
                    let remaining = delay - Stopwatch.GetElapsedTime(started)
                    if remaining <= TimeSpan.Zero {
                        break
                    }
                    Monitor.Wait(gate, remaining)
                }
            }
            if batch.Count == 0 {
                continue
            }
            DispatchProbe?.Invoke("before-selection")
            lock gate {
                if disposed {
                    for request in batch {
                        request.Completion.TrySetException(ObjectDisposedException("CoalescingEmbedder"))
                    }
                    batch.Clear()
                    count = 0
                } else {
                    var kept = 0
                    count = 0
                    for i in 0 ... batch.Count {
                        let request = batch[i]
                        if request.Token.IsCancellationRequested {
                            request.Completion.TrySetCanceled(request.Token)
                        } else {
                            batch[kept] = request
                            kept += 1
                            count += request.Texts.Length
                        }
                    }
                    batch.RemoveRange(kept, batch.Count - kept)
                }
            }
            DispatchProbe?.Invoke("after-selection")
            if batch.Count == 0 {
                continue
            }
            try {
                ValidateReader()
                var batchTexts[]string
                var withInfo = false
                if batch.Count == 1 {
                    batchTexts = batch[0].Texts
                    withInfo = batch[0].WithInfo
                } else {
                    let texts = List[string](count)
                    for request in batch {
                        texts.AddRange(request.Texts)
                        withInfo = withInfo || request.WithInfo
                    }
                    batchTexts = texts.ToArray()
                }
                let rows = if let informed = inner as IEmbedderWithInfo && withInfo {
                    informed.EmbedWithInfo(batchTexts, shutdown.Token)
                } else {
                    EmbeddingInformation.Wrap(inner.Embed(batchTexts, shutdown.Token))
                }
                if rows.Length != count {
                    throw ContractError("reader_rows", "The reader returned the wrong number of vectors", 500)
                }
                ValidateReader()
                if batch.Count == 1 {
                    batch[0].Completion.TrySetResult(rows)
                } else {
                    var offset = 0
                    for request in batch {
                        let result = [request.Texts.Length]EmbeddingRow
                        Array.Copy(rows, offset, result, 0, result.Length)
                        offset += result.Length
                        request.Completion.TrySetResult(result)
                    }
                }
            } catch (e Exception) {
                for request in batch {
                    request.Completion.TrySetException(e)
                }
            }
        }
    }

    public func Dispose() {
        var cancel = false
        lock gate {
            if !disposed {
                disposed = true
                cancel = true
                while pending.Count > 0 {
                    let request = pending.Dequeue()
                    slots.Release()
                    request.Completion.TrySetException(ObjectDisposedException("CoalescingEmbedder"))
                }
                Monitor.PulseAll(gate)
            }
        }
        if cancel {
            DispatchProbe?.Invoke("disposing")
            shutdown.Cancel()
        }
        worker.GetAwaiter().GetResult()
        if cancel {
            shutdown.Dispose()
        }
        lock ownersGate {
            if owners.TryGetValue(inner, out let current) && Object.ReferenceEquals(current, owner) {
                owners.Remove(inner)
            }
        }
    }
}
