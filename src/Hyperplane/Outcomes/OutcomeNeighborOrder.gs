package Hyperplane

import System

internal shared class OutcomeNeighborOrder {
    public func Sort(order[]int32, comparison Comparison[int32]) {
        let token = OperationScope.Token
        token.ThrowIfCancellationRequested()
        try {
            Array.Sort(
                order,
                (a, b) -> {
                    token.ThrowIfCancellationRequested()
                    return comparison(a, b)
                }
            )
        } catch (e InvalidOperationException) {
            // Array.Sort wraps exceptions from its comparer, including cancellation.
            token.ThrowIfCancellationRequested()
            rethrow
        }
        token.ThrowIfCancellationRequested()
    }
}
