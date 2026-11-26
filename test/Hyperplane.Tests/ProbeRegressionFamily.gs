package Hyperplane.Tests

import Hyperplane
import System
import System.Text.Json.Nodes
import System.Threading

public class ProbeRegressionFamily : IRegressionFamily {
    private let tag VectorTag
    public var Calls int32 = 0
    public var FailAfter int32 = Int32.MaxValue
    public var BlockAfter int32 = 0
    public let Started ManualResetEventSlim = ManualResetEventSlim(false)
    public let Blocked ManualResetEventSlim = ManualResetEventSlim(false)
    public let Resume ManualResetEventSlim = ManualResetEventSlim(true)

    public init(tag VectorTag) {
        this.tag = tag
    }

    public prop Name string -> "probe"
    public prop Objective string -> "regress"
    public prop Form string -> "ridge"
    public prop Tag VectorTag -> tag
    public prop Report JsonObject -> JsonObject()
    public prop TextOnly bool -> false

    public func Save(basePath string) JsonObject {
        throw NotSupportedException()
    }

    public func Answers(values[][]float32, texts[]?string)[]JsonObject {
        Started.Set()
        if Calls >= BlockAfter && !Resume.Wait(TimeSpan.FromSeconds(10)) {
            throw TimeoutException("Timed out waiting to resume probe scoring")
        }
        Calls += 1
        if Calls > FailAfter {
            throw InvalidOperationException("probe scoring failure")
        }
        let result = [values.Length]JsonObject
        for i in 0 ... result.Length {
            result[i] = JsonObject()
            result[i]["score"] = 1.0
        }
        return result
    }

    public func AnswersWithCancellation(
        values[][]float32,
        texts[]?string,
        cancellationToken CancellationToken
    )[]JsonObject {
        Started.Set()
        if Calls >= BlockAfter && !Resume.IsSet {
            Blocked.Set()
        }
        if Calls >= BlockAfter && !Resume.Wait(TimeSpan.FromSeconds(10), cancellationToken) {
            throw TimeoutException("Timed out waiting to resume probe scoring")
        }
        cancellationToken.ThrowIfCancellationRequested()
        return Answers(values, texts)
    }
}
