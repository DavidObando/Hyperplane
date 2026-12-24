package Hyperplane.Server

import Hyperplane
import System
import System.Threading

// Limits apply to HTTP traffic, not to direct Handle calls.
public class ServerLimits {
    public let MaxRequests int32
    public let MaxPending int32
    public let MaxFits int32
    public let MaxStreams int32

    public init(maxRequests int32 = 16, maxPending int32 = 32, maxFits int32 = 1, maxStreams int32 = 4) {
        if maxRequests < 1 {
            throw ArgumentOutOfRangeException("maxRequests", "Expected at least one active request")
        }
        if maxPending < 0 || maxPending > Int32.MaxValue - maxRequests {
            throw ArgumentOutOfRangeException("maxPending", "Expected 0..${Int32.MaxValue - maxRequests}")
        }
        if maxFits < 1 {
            throw ArgumentOutOfRangeException("maxFits", "Expected at least one fitting slot")
        }
        if maxStreams < 1 {
            throw ArgumentOutOfRangeException("maxStreams", "Expected at least one streaming slot")
        }
        MaxRequests = maxRequests
        MaxPending = maxPending
        MaxFits = maxFits
        MaxStreams = maxStreams
    }
}

// One HTTP request can own at most one additional route slot. In particular a successful
// StreamIndex call only prepares a lazy response: release after the last write or abort.
internal class RouteSlot(run ServerRun) : IDisposable {
    private var held SemaphoreSlim? = nil

    public func AcquireFit() {
        if !run.Fits.Wait(0) {
            throw ContractError("fit_busy", "No fitting slot available", 503)
        }
        held = run.Fits
    }

    public func AcquireStream() {
        if !run.Streams.Wait(0) {
            throw ContractError("stream_busy", "No streaming slot available", 503)
        }
        held = run.Streams
    }

    public func Dispose() {
        held?.Release()
        held = nil
    }
}
