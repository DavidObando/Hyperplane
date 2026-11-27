package Hyperplane

import System
import System.Threading

// Internal, execution-context-local phase observer for deterministic numerical cancellation tests.
internal class OperationProbe : IDisposable {
    private let previous Action[string]?

    private init(callback Action[string]) {
        previous = current.Value
        current.Value = callback
    }

    public func Dispose() {
        current.Value = previous
    }

    shared {
        private let current AsyncLocal[Action[string]?] = AsyncLocal[Action[string]?]()
        public func Enter(callback Action[string]) OperationProbe -> OperationProbe(callback)

        public func Reach(phase string) {
            if let callback = current.Value {
                callback(phase)
            }
        }
    }
}
