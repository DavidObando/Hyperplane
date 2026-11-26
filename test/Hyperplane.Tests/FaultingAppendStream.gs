package Hyperplane.Tests

import System
import System.IO

public class FaultingAppendStream : FileStream {
    private let failure IOException
    private let failOnFlush bool
    private var failed bool = false

    public init(path string, failure IOException, failOnFlush bool) : base(path, FileMode.Append, FileAccess.Write) {
        this.failure = failure
        this.failOnFlush = failOnFlush
    }

    public override func Write(buffer[]byte, offset int32, count int32) {
        if !failed && !failOnFlush {
            failed = true
            base.Write(buffer, offset, Math.Max(1, count / 2))
            base.Flush(true)
            throw failure
        }
        base.Write(buffer, offset, count)
    }

    public override func Flush(flushToDisk bool) {
        base.Flush(flushToDisk)
        if !failed && failOnFlush {
            failed = true
            throw failure
        }
    }
}
