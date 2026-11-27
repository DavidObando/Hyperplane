package Hyperplane.Tests

import System
import System.Threading
import System.Threading.Tasks

// Fire the request's deadline only after the test has observed the intended HTTP/adapter phase.
public class ControlledDeadlineClock : TimeProvider {
    private var timer ControlledDeadlineTimer? = nil

    public override func CreateTimer(callback TimerCallback, state object?, dueTime TimeSpan, period TimeSpan) ITimer {
        let next = ControlledDeadlineTimer(callback, state)
        Volatile.Write(ref timer, next)
        return next
    }

    public func Expire() {
        let current = Volatile.Read(in timer)
        if current == nil {
            throw InvalidOperationException("Request has not created its deadline")
        }
        current.Fire()
    }
}

public class ControlledDeadlineTimer : ITimer {
    private let callback TimerCallback
    private let state object?
    private var disposed int32 = 0

    public init(callback TimerCallback, state object?) {
        this.callback = callback
        this.state = state
    }

    public func Fire() {
        if Volatile.Read(in disposed) == 0 {
            callback(state)
        }
    }

    public func Change(dueTime TimeSpan, period TimeSpan) bool -> Volatile.Read(in disposed) == 0

    public func Dispose() {
        Interlocked.Exchange(ref disposed, 1)
    }

    public func DisposeAsync() ValueTask {
        Dispose()
        return ValueTask.CompletedTask
    }
}
