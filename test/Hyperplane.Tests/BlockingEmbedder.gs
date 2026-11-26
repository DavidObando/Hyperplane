package Hyperplane.Tests

import Hyperplane
import System
import System.Threading

public class BlockingEmbedder : IEmbedder {
    private let inner DeterministicEmbedder = DeterministicEmbedder(2)
    public let Started ManualResetEventSlim = ManualResetEventSlim(false)
    public let Resume ManualResetEventSlim = ManualResetEventSlim(false)
    public let Completed ManualResetEventSlim = ManualResetEventSlim(false)
    public prop Profile EmbedderProfile -> inner.Profile

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        if Array.IndexOf(texts, "block") >= 0 {
            Started.Set()
            try {
                if !Resume.Wait(TimeSpan.FromSeconds(10), cancellationToken) {
                    throw TimeoutException("Timed out waiting to resume embedding")
                }
            } finally {
                Completed.Set()
            }
        }
        return inner.Embed(texts, cancellationToken)
    }
}
