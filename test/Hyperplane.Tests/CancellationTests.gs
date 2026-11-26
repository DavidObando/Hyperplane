package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks
import Xunit

public class BlockingOutcomeStore : IOutcomeStore {
    public let Started ManualResetEventSlim = ManualResetEventSlim(false)
    public let Resume ManualResetEventSlim = ManualResetEventSlim(false)
    public prop Tag VectorTag -> VectorTag("experimental:test", "0123456789abcdef0123456789abcdef01234567", "unit", 2)
    public prop ReadAfterWrite string -> "immediate"
    public prop Distance string -> "squared_l2"
    public func Export() Dictionary[string, OptionCases] { throw NotSupportedException() }

    public func Search(queries [][]float32, options []string, k int32, filters JsonObject?, exactMatch bool) Dictionary[string, [][]Evidence] {
        throw NotSupportedException()
    }

    public func ExportWithCancellation(cancellationToken CancellationToken) Dictionary[string, OptionCases] {
        Started.Set()
        if !Resume.Wait(TimeSpan.FromSeconds(10), cancellationToken) { throw TimeoutException() }
        return Dictionary[string, OptionCases]()
    }

    public func SearchWithCancellation(queries [][]float32, options []string, k int32, filters JsonObject?, exactMatch bool,
        cancellationToken CancellationToken) Dictionary[string, [][]Evidence] {
        Started.Set()
        if !Resume.Wait(TimeSpan.FromSeconds(10), cancellationToken) { throw TimeoutException() }
        return Dictionary[string, [][]Evidence]()
    }
}

public class CancellationTests {
    @Fact
    public func StoreBackedTrainingAndSearchForwardCancellationWithoutPublishingAFamily() {
        let service = OutcomeService()
        let store = BlockingOutcomeStore()
        let handle = service.RegisterStore(store)
        using let source = CancellationTokenSource()
        let training = TestWorker.Run(
            () -> service.RegisterFamily("canceled", handle, []string{"a", "b"}, cancellationToken: source.Token)
        )
        try {
            Assert.True(store.Started.Wait(TimeSpan.FromSeconds(3)))
            source.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> training.GetAwaiter().GetResult())
            Assert.Throws[ContractError](() -> service.Family("canceled"))
        } finally {
            store.Resume.Set()
        }
        store.Started.Reset()
        store.Resume.Reset()
        using let searchCancellation = CancellationTokenSource()
        let state = JsonObject()
        state["vector"] = Js.Parse("[1,0]")
        state["tag"] = store.Tag.ToJson()
        let states = JsonArray()
        Js.Add(states, state)
        let question = Js.Parse("{\"q\":{\"type\":\"nearest_outcome\",\"options\":[\"a\",\"b\"]}}")!!.AsObject()
        question["q"]!!["store"] = handle
        let search = TestWorker.Run(
            () -> service.DecideBatch(states, question, cancellationToken: searchCancellation.Token)
        )
        try {
            Assert.True(store.Started.Wait(TimeSpan.FromSeconds(3)))
            searchCancellation.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> search.GetAwaiter().GetResult())
        } finally {
            store.Resume.Set()
        }
    }

    private func Service(reader IEmbedder? = nil, home string? = nil) DecisionService {
        return DecisionService(HeadBundle.Heuristic(2), reader ?? DeterministicEmbedder(2), home)
    }

    private func Question() JsonObject {
        return Js.Parse("{\"type\":\"Choice\",\"family\":\"blocking\",\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}")!!.AsObject()
    }

    @Fact
    public func PreCanceledRequestsHaveNoReaderOrRegistryEffects() {
        let reader = BlockingEmbedder()
        let service = Service(reader)
        using let source = CancellationTokenSource()
        source.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> service.Embed([]string{"block"}, source.Token))
        Assert.ThrowsAny[OperationCanceledException](() -> service.RegisterQuestion(Question(), source.Token))
        Assert.ThrowsAny[OperationCanceledException](() -> service.RegisterFamily("unused", JsonObject(), source.Token))
        let request = Js.Parse("{\"state\":\"block\",\"questions\":{\"q\":{\"type\":\"Score\"}}}")!!.AsObject()
        Assert.ThrowsAny[OperationCanceledException](() -> DecisionsApi.Decide(service, request, source.Token))
        Assert.False(reader.Started.IsSet)
        Assert.Equal(0L, service.EmbedCount)
        Assert.Equal(0, service.PreparedCount)
        Assert.Empty(service.FamilyNames)
    }

    @Fact
    public func CancelsEmbeddingAndWaitingForTheReaderWithoutBlockingRegistryReads() {
        let reader = BlockingEmbedder()
        let service = Service(reader)
        using let first = CancellationTokenSource()
        using let second = CancellationTokenSource()
        let embedding = TestWorker.Run(() -> service.Embed([]string{"block"}, first.Token))
        try {
            Assert.True(reader.Started.Wait(TimeSpan.FromSeconds(3)))
            let waiting = TestWorker.Run(() -> service.Embed([]string{"other"}, second.Token))
            second.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> waiting.GetAwaiter().GetResult())
            first.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> embedding.GetAwaiter().GetResult())
            Assert.Equal(0L, service.EmbedCount)
            Assert.NotNull(service.Model())
            Assert.Single(service.Embed([]string{"ready"}))
        } finally {
            reader.Resume.Set()
        }
    }

    @Fact
    public func StreamChecksBetweenBatchesAndDoesNotLeakCancellationToTheCaller() {
        let service = Service()
        let family = ProbeRegressionFamily(service.TextTag)
        service.CommitFamily(family)
        let handle = service.RegisterIndex(Js.Parse("[[1,0],[0,1],[1,1]]"), Js.Parse("[\"a\",\"b\",\"c\"]"))
        using let source = CancellationTokenSource()
        let question = Js.Parse("{\"type\":\"IndexApply\",\"family\":\"probe\",\"batch_size\":1}")!!.AsObject()
        using let rows = service.StreamIndex(handle, question, source.Token).GetEnumerator()
        Assert.True(rows.MoveNext())
        Assert.Equal(1, family.Calls)
        source.Cancel()
        Assert.Single(service.Embed([]string{"unrelated"}))
        Assert.ThrowsAny[OperationCanceledException](() -> rows.MoveNext())
        Assert.Equal(1, family.Calls)
        Assert.Single(service.Embed([]string{"still unrelated"}))
    }

    @Fact
    public func DecisionAndActiveStreamForwardCancellationToTheirAdapters() {
        let reader = BlockingEmbedder()
        let service = Service(reader)
        using let source = CancellationTokenSource()
        let request = Js.Parse(
            "{\"state\":\"block\",\"questions\":{\"q\":{\"type\":\"Score\",\"family\":\"probe\"}}}"
        )!!.AsObject()
        let family = ProbeRegressionFamily(service.TextTag)
        service.CommitFamily(family)
        let decision = TestWorker.Run(() -> service.Decide(request, source.Token))
        try {
            Assert.True(reader.Started.Wait(TimeSpan.FromSeconds(3)))
            source.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> decision.GetAwaiter().GetResult())
            Assert.Equal(0, family.Calls)
        } finally {
            reader.Resume.Set()
        }
        using let streamSource = CancellationTokenSource()
        family.Resume.Reset()
        let handle = service.RegisterIndex(Js.Parse("[[1,0]]"), Js.Parse("[\"a\"]"))
        let question = Js.Parse("{\"type\":\"IndexApply\",\"family\":\"probe\"}")!!.AsObject()
        let stream = TestWorker.Run(
            () -> {
                using let rows = service.StreamIndex(handle, question, streamSource.Token).GetEnumerator()
                return rows.MoveNext()
            }
        )
        try {
            Assert.True(family.Started.Wait(TimeSpan.FromSeconds(3)))
            streamSource.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> stream.GetAwaiter().GetResult())
            Assert.Equal(0, family.Calls)
        } finally {
            family.Resume.Set()
        }
    }

    @Fact
    public func CancelsPopulationPermutationsDuringComputation() {
        let (x, states, labels, y) = Data(512, 8)
        CancelRunning(token -> SpaceOps.PopulationShift(states, states, permutations: Int32.MaxValue, cancellationToken: token))
    }

    @Fact
    public func CanceledFamilyStagingKeepsTheOldManifestAndCleansTheNewGeneration() {
        let home = Fixture.TempDir()
        let service = Service(home: home)
        let old = BlockingFamily(service.TextTag)
        service.CommitFamily(old)
        let directory = Path.Combine(home, "registry", "families")
        let manifest = Path.Combine(directory, Hashing.Sha256Hex(old.Name) + ".json")
        let original = File.ReadAllText(manifest)
        using let source = CancellationTokenSource()
        let replacement = BlockingFamily(service.TextTag)
        replacement.Saved = () -> source.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> service.CommitFamily(replacement, source.Token))
        Assert.Same(old, service.Family(old.Name))
        Assert.Equal(original, File.ReadAllText(manifest))
        Assert.Equal(2, Directory.GetFiles(directory).Length)
        let question = service.RegisterQuestion(Question())
        using let reboundCancellation = CancellationTokenSource()
        let rebound = BlockingFamily(service.TextTag)
        rebound.Bound = () -> reboundCancellation.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> service.CommitFamily(rebound, reboundCancellation.Token))
        Assert.Same(old, service.Question(question)!!.Scorer)
        Assert.Equal(original, File.ReadAllText(manifest))
        Assert.Equal(2, Directory.GetFiles(directory).Length)
    }

    @Fact
    public func FamilyWeightsAndRebindingDoNotHoldTheRegistryLockAndRetryNewQuestions() {
        let service = Service(home: Fixture.TempDir())
        let old = BlockingFamily(service.TextTag)
        service.CommitFamily(old)
        let first = service.RegisterQuestion(Question())
        let replacement = BlockingFamily(service.TextTag)
        replacement.ResumeSave.Reset()
        replacement.ResumeBind.Reset()
        let commit = TestWorker.Run(() -> service.CommitFamily(replacement))
        try {
            Assert.True(replacement.SaveStarted.Wait(TimeSpan.FromSeconds(3)))
            let read = TestWorker.Run(() -> service.Family(old.Name))
            Assert.True(read.Wait(TimeSpan.FromSeconds(2)))
            Assert.Same(old, read.Result)
            replacement.ResumeSave.Set()
            Assert.True(replacement.BindStarted.Wait(TimeSpan.FromSeconds(3)))
            let question = Question()
            question["instructions_vec"] = Js.Parse("[1,2]")
            let registration = TestWorker.Run(() -> service.RegisterQuestion(question))
            Assert.True(registration.Wait(TimeSpan.FromSeconds(2)))
            replacement.ResumeBind.Set()
            Assert.True(commit.Wait(TimeSpan.FromSeconds(3)))
            Assert.Same(replacement, service.Question(first)!!.Scorer)
            Assert.Same(replacement, service.Question(registration.Result)!!.Scorer)
        } finally {
            replacement.ResumeSave.Set()
            replacement.ResumeBind.Set()
        }
    }

    @Fact
    public func OptimizerObservesCancellationInsideTheObjectiveEvenOnConvergence() {
        using let source = CancellationTokenSource()
        let optimizer = Lbfgs()
        Assert.ThrowsAny[OperationCanceledException](() -> optimizer.Minimize([]float64{1}, (x, g) -> {
            source.Cancel()
            g[0] = 0
            return 0.0
        }, source.Token))
        Assert.Equal(0.0, Lbfgs().Minimize([]float64{0}, (x, g) -> 0.0).Value)
    }

    private func Data(n int32, dimensions int32) ([][]float64, [][]float32, []int32, []float64) {
        let rng = Rng(91)
        let x = [n][]float64
        let states = [n][]float32
        let labels = [n]int32
        let target = [n]float64
        for i in 0 ... n {
            let row = [dimensions]float64
            for j in 0 ... dimensions { row[j] = rng.NextNormal() }
            x[i] = VectorMath.Normalize64(row)
            states[i] = VectorMath.ToFloat32(x[i])
            labels[i] = i % 3
            target[i] = x[i][0] + x[i][1]
        }
        return (x, states, labels, target)
    }

    private func CancelRunning(action Action[CancellationToken]) {
        using let source = CancellationTokenSource()
        using let entered = ManualResetEventSlim(false)
        let task = TestWorker.Run(
            () -> {
                entered.Set()
                action(source.Token)
            }
        )
        try {
            Assert.True(entered.Wait(TimeSpan.FromSeconds(3)))
            Assert.False(
                task.Wait(TimeSpan.FromMilliseconds(50)),
                "Training should still be running before cancellation"
            )
            let watch = Stopwatch.StartNew()
            source.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> task.GetAwaiter().GetResult())
            Assert.True(watch.Elapsed < TimeSpan.FromSeconds(3), "Cancellation should stop numerical work promptly")
        } finally {
            source.Cancel()
        }
    }

    @Fact
    public func CancelsRidgeAndKernelCrossValidationDuringTraining() {
        let (x, states, labels, y) = Data(60000, 32)
        let tag = VectorTag("experimental:test", "0123456789abcdef0123456789abcdef01234567", "unit", 32)
        CancelRunning(token -> RegressionFamily.Fit("ridge", tag, x, y, cancellationToken: token))
        CancelRunning(token -> RegressionFamily.Fit("kernel", tag, x[.. 512], y[.. 512], "kernel_ridge", cancellationToken: token))
    }

    @Fact
    public func CancelsLinearResidualAndOutcomeHeadTrainingDuringWork() {
        let (x, states, labels, y) = Data(12000, 8)
        let tag = VectorTag("experimental:test", "0123456789abcdef0123456789abcdef01234567", "unit", 8)
        let options = [][]float32{[]float32{1,0,0,0,0,0,0,0}, []float32{0,1,0,0,0,0,0,0}, []float32{0,0,1,0,0,0,0,0}}
        let names = []string{"a", "b", "c"}
        CancelRunning(token -> LinearChoiceFamily.Fit("linear", tag, x, labels, names, options, cancellationToken: token))
        CancelRunning(token -> ResidualChoiceFamily.Fit("residual", tag, HeadBundle.Heuristic(8).Head, options[0], states, labels, names, options, cancellationToken: token))
        let slices = [states.Length]int32
        for i in 0 ... slices.Length { slices[i] = i % 10 == 0 ? 1 : (i % 10 == 1 ? 2 : 0) }
        let records = OutcomeRecords(states, labels, y, slices)
        CancelRunning(token -> OutcomeHeads.Fit(records, labels, options, maxEpochs: 100, cancellationToken: token))
    }
}
