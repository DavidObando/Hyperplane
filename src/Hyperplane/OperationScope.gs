package Hyperplane

import System
import System.Threading

// ExecutionContext carries cancellation through nested numerical helpers and parallel CV workers.
internal class OperationScope : IDisposable {
    private let previous CancellationToken
    private let linked CancellationTokenSource?
    private var disposed bool = false

    private init(token CancellationToken) {
        previous = current.Value
        previous.ThrowIfCancellationRequested()
        token.ThrowIfCancellationRequested()
        if previous.CanBeCanceled && token.CanBeCanceled && previous != token {
            let source = CancellationTokenSource.CreateLinkedTokenSource(previous, token)
            if source.IsCancellationRequested {
                source.Dispose()
                previous.ThrowIfCancellationRequested()
                token.ThrowIfCancellationRequested()
            }
            linked = source
            current.Value = source.Token
        } else {
            linked = nil
            current.Value = if token.CanBeCanceled {
                token
            } else {
                previous
            }
        }
    }

    public func Dispose() {
        if !disposed {
            current.Value = previous
            if let source = linked {
                source.Dispose()
            }
            disposed = true
        }
    }

    shared {
        private let current AsyncLocal[CancellationToken] = AsyncLocal[CancellationToken]()
        public prop Token CancellationToken -> current.Value
        public func Enter(token CancellationToken) OperationScope -> OperationScope(token)

        public func Acquire(gate Object) OperationLock -> OperationLock(gate)

        public func Check() {
            current.Value.ThrowIfCancellationRequested()
        }
    }
}

internal class OperationLock : IDisposable {
    private let gate Object
    private var disposed bool = false

    public init(gate Object) {
        this.gate = gate
        while !Monitor.TryEnter(gate, 50) {
            OperationScope.Check()
        }
    }

    public func Dispose() {
        if !disposed {
            Monitor.Exit(gate)
            disposed = true
        }
    }
}
