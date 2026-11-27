package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.IO
import Xunit

public class OutcomeDisposalTests {
    private func Tag() VectorTag -> VectorTag(
        "experimental:test",
        "0123456789abcdef0123456789abcdef01234567",
        "unit",
        2
    )

    @Fact
    public func DisposalFailuresPreserveAppendAndRollbackDiagnosticsAndCloseBothStreams() {
        for rollbackFails in[]bool{false, true} {
            let dir = Fixture.TempDir()
            let store = FileOutcomeStore.Open(dir, Tag())
            store.Add("first", "a", []float32{1, 0}, 2)
            let append = IOException("original append")
            let rollback = IOException("rollback")
            let vectorClose = IOException("vector close")
            let caseClose = IOException("case close")
            let streams = List[FaultingAppendStream]()
            let error = Assert.Throws[AggregateException](
                () -> store.AddWithStreams(
                    "failed",
                    "b",
                    []float32{0, 1},
                    4,
                    nil,
                    path -> {
                        let stream = FaultingAppendStream(path, append, false)
                        let vector = Path.GetFileName(path) == "vectors.f32"
                        stream.FailOnWrite = !vector
                        stream.DisposalFailure = if vector {
                            vectorClose
                        } else {
                            caseClose
                        }
                        if vector && rollbackFails {
                            stream.RollbackFailure = rollback
                        }
                        streams.Add(stream)
                        return stream
                    }
                )
            )
            Assert.Same(append, error.InnerExceptions[0])
            if rollbackFails {
                Assert.Same(rollback, error.InnerExceptions[1])
            }
            Assert.Same(caseClose, error.InnerExceptions[error.InnerExceptions.Count - 2])
            Assert.Same(vectorClose, error.InnerExceptions[error.InnerExceptions.Count - 1])
            Assert.Equal(
                if rollbackFails {
                    4
                } else {
                    3
                },
                error.InnerExceptions.Count
            )
            for stream in streams {
                Assert.Equal(1, stream.DisposalCalls)
                Assert.False(stream.CanWrite)
            }
            for name in[]string{"vectors.f32", "cases.jsonl"} {
                using let exclusive = FileStream(
                    Path.Combine(dir, name),
                    FileMode.Open,
                    FileAccess.Read,
                    FileShare.None
                )
                Assert.True(exclusive.CanRead)
            }
            Assert.Equal(1, store.Count)
            let refused = Assert.Throws[InvalidOperationException](() -> store.Add("later", "b", []float32{1, 1}, 6))
            Assert.Same(error, refused.InnerException)
            Assert.Equal(1, FileOutcomeStore.Open(dir).Count)
        }
    }

    @Fact
    public func DisposalFailureAfterDurableWritesDoesNotPublishMemoryOrPermitFurtherAppends() {
        let dir = Fixture.TempDir()
        let store = FileOutcomeStore.Open(dir, Tag())
        let failure = IOException("close after flush")
        let error = Assert.Throws[IOException](
            () -> store.AddWithStreams(
                "unacknowledged",
                "a",
                []float32{1, 0},
                2,
                nil,
                path -> {
                    let stream = FaultingAppendStream(path, failure, false)
                    stream.FailOnWrite = false
                    if Path.GetFileName(path) == "cases.jsonl" {
                        stream.DisposalFailure = failure
                    }
                    return stream
                }
            )
        )
        Assert.Same(failure, error)
        Assert.Equal(0, store.Count)
        Assert.Throws[InvalidOperationException](() -> store.Add("later", "a", []float32{0, 1}, 4))
        let reopened = FileOutcomeStore.Open(dir)
        Assert.Equal(1, reopened.Count)
        reopened.Add("next", "a", []float32{0, 1}, 4)
        Assert.Equal(2, FileOutcomeStore.Open(dir).Count)
    }

    @Fact
    public func OpeningTheSecondStreamDoesNotLoseItsErrorWhenTheFirstStreamFailsToClose() {
        let dir = Fixture.TempDir()
        let store = FileOutcomeStore.Open(dir, Tag())
        let openFailure = IOException("second open")
        let close = IOException("first close")
        let stream = FaultingAppendStream(Path.Combine(dir, "vectors.f32"), close, false)
        stream.DisposalFailure = close
        let error = Assert.Throws[AggregateException](
            () -> store.AddWithStreams(
                "failed",
                "a",
                []float32{1, 0},
                2,
                nil,
                path -> {
                    if Path.GetFileName(path) == "cases.jsonl" {
                        throw openFailure
                    }
                    return stream
                }
            )
        )
        Assert.Equal(2, error.InnerExceptions.Count)
        Assert.Same(openFailure, error.InnerExceptions[0])
        Assert.Same(close, error.InnerExceptions[1])
        Assert.Equal(1, stream.DisposalCalls)
        Assert.False(stream.CanWrite)
        Assert.Equal(0, store.Count)
    }
}
