package Hyperplane.Tests

import System
import System.IO

public class FaultingAppendStream : FileStream {
    private let failure IOException
    private let failOnFlush bool
    private var failed bool = false
    public var FailOnWrite bool = true
    public var RollbackFailure IOException? = nil
    public var RollbackCalls int32 = 0
    public var DisposalFailure IOException? = nil
    public var DisposalCalls int32 = 0

    protected override func Dispose(disposing bool) {
        base.Dispose(disposing)
        if disposing {
            DisposalCalls += 1
            if let error = DisposalFailure {
                throw error
            }
        }
    }

    public init(path string, failure IOException, failOnFlush bool) : base(path, FileMode.Append, FileAccess.Write) {
        this.failure = failure
        this.failOnFlush = failOnFlush
    }

    public override func Write(buffer[]byte, offset int32, count int32) {
        if !failed && !failOnFlush && FailOnWrite {
            failed = true
            base.Write(buffer, offset, Math.Max(1, count / 2))
            base.Flush(true)
            throw failure
        }

        base.Write(buffer, offset, count)
    }

    public override func SetLength(value int64) {
        RollbackCalls += 1
        if let failure = RollbackFailure {
            throw failure
        }
        base.SetLength(value)
    }

    public override func Flush(flushToDisk bool) {
        base.Flush(flushToDisk)
        if !failed && failOnFlush {
            failed = true
            throw failure
        }
    }
}
