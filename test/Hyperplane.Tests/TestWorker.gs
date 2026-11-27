package Hyperplane.Tests

import System
import System.Threading
import System.Threading.Tasks

// Gated synchronous probes must not compete with their waiting xUnit callers for pool workers.
public shared class TestWorker {
    public func Run(action Action) Task {
        return Task.Factory.StartNew(
            action,
            CancellationToken.None,
            TaskCreationOptions.LongRunning,
            TaskScheduler.Default
        )
    }

    public func Run[T](action Func[T]) Task[T] {
        return Task.Factory.StartNew(
            action,
            CancellationToken.None,
            TaskCreationOptions.LongRunning,
            TaskScheduler.Default
        )
    }
}
