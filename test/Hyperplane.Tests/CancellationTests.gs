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
    public func Export() Dictionary[string, OptionCases] {
        throw NotSupportedException()
    }

    public func Search(queries[][]float32, options[]string, k int32, filters JsonObject?, exactMatch bool) Dictionary[
        string,
        [][]Evidence
    ] {
        throw NotSupportedException()
    }

    public func ExportWithCancellation(cancellationToken CancellationToken) Dictionary[string, OptionCases] {
        Started.Set()
        if !Resume.Wait(TimeSpan.FromSeconds(10), cancellationToken) {
            throw TimeoutException()
        }
        return Dictionary[string, OptionCases]()
    }

    public func SearchWithCancellation(
        queries[][]float32,
        options[]string,
        k int32,
        filters JsonObject?,
        exactMatch bool,
        cancellationToken CancellationToken
    ) Dictionary[string, [][]Evidence] {
        Started.Set()
        if !Resume.Wait(TimeSpan.FromSeconds(10), cancellationToken) {
            throw TimeoutException()
        }
        return Dictionary[string, [][]Evidence]()
    }
}

public class CancellationTests {
    @Fact
    public func CustomFamilyDoesNotInventProvenanceOrReuseCalibrationOnReplacement() {
        let service = Service()
        service.CommitFamily(BlockingFamily(service.TextTag))
        service.SetCalibration("blocking", "Choice", 2.0)
        Assert.Equal(2.0, service.Calibration("blocking")!!)
        let request = JsonObject()
        request["state"] = Js.Parse("[1,0]")
        let questions = JsonObject()
        questions["q"] = Question()
        request["questions"] = questions
        let answer = service.Decide(request)["answers"]!!["q"]!!
        Assert.True(Js.IsNull(answer["family_identity"]))
        Assert.Equal("custom", Js.Str(answer["family_provenance"]))
        Assert.Null(service.FamilyLineageHead("blocking"))
        service.CommitFamily(BlockingFamily(service.TextTag))
        Assert.Null(service.Calibration("blocking"))
    }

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

    @Fact
    public func NestedOperationScopeLinksOuterAndInnerCancellationTokens() {
        // Pre-cancelled outer token must not be dropped when entering a nested scope with a distinct cancellable token.
        using let outerCancelled = CancellationTokenSource()
        using let freshInner = CancellationTokenSource()
        using let outerScope = OperationScope.Enter(outerCancelled.Token)
        outerCancelled.Cancel()
        Assert.ThrowsAny[OperationCanceledException](
            () -> {
                using let innerScope = OperationScope.Enter(freshInner.Token)
            }
        )
        outerScope.Dispose()

        // Cancelling the outer token while inside a nested scope cancels OperationScope.Check().
        using let outer1 = CancellationTokenSource()
        using let inner1 = CancellationTokenSource()
        using let s1 = OperationScope.Enter(outer1.Token)
        using let s2 = OperationScope.Enter(inner1.Token)
        OperationScope.Check()
        outer1.Cancel()
        Assert.True(OperationScope.Token.IsCancellationRequested)
        Assert.ThrowsAny[OperationCanceledException](() -> OperationScope.Check())
        s2.Dispose()
        s1.Dispose()

        // Cancelling the inner token cancels the nested scope, and disposing restores the active outer token.
        using let outer2 = CancellationTokenSource()
        using let inner2 = CancellationTokenSource()
        using let s3 = OperationScope.Enter(outer2.Token)
        using let s4 = OperationScope.Enter(inner2.Token)
        inner2.Cancel()
        Assert.True(OperationScope.Token.IsCancellationRequested)
        Assert.ThrowsAny[OperationCanceledException](() -> OperationScope.Check())
        s4.Dispose()
        Assert.False(OperationScope.Token.IsCancellationRequested)
        OperationScope.Check()
        Assert.Equal(outer2.Token, OperationScope.Token)
        s3.Dispose()
    }

    private func Service(reader IEmbedder? = nil, home string? = nil) DecisionService {
        return DecisionService(HeadBundle.Heuristic(2), reader ?? DeterministicEmbedder(2), home)
    }

    private func Question() JsonObject {
        return Js.Parse(
            "{\"type\":\"Choice\",\"family\":\"blocking\",\"instructions_vec\":[1,1],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}"
        )!!.AsObject()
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
    public func PreparingTextQuestionsDoesNotBlockUnrelatedRegistryOperations() {
        let reader = BlockingEmbedder()
        let service = Service(reader)
        let question = Js.Parse(
            "{\"type\":\"Choice\",\"instructions_vec\":[1,0],\"options\":[\"block\",{\"label\":\"b\",\"vector\":[0,1]}]}"
        )!!.AsObject()
        let registration = TestWorker.Run(() -> service.RegisterQuestion(question))
        try {
            Assert.True(reader.Started.Wait(TimeSpan.FromSeconds(3)))
            let registry = TestWorker.Run(() -> service.RegisterIndex(Js.Parse("[[1,0]]"), Js.Parse("[\"x\"]")))
            Assert.True(registry.Wait(TimeSpan.FromSeconds(3)))
            Assert.NotNull(service.Index(registry.GetAwaiter().GetResult()))
        } finally {
            reader.Resume.Set()
        }
        Assert.NotNull(registration.GetAwaiter().GetResult())
        Assert.Equal(1L, service.EmbedCount)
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
    public async func CancelsPopulationPermutationsDuringComputation() {
        await CancelRunning("population")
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
        Assert.ThrowsAny[OperationCanceledException](
            () -> optimizer.Minimize(
                []float64{1},
                (x, g) -> {
                    source.Cancel()
                    g[0] = 0
                    return 0.0
                },
                source.Token
            )
        )
        Assert.Equal(0.0, Lbfgs().Minimize([]float64{0}, (x, g) -> 0.0).Value)
    }

    private async func CancelRunning(probe string, expectedExitCode int32 = 0) {
        let start = ProcessStartInfo("dotnet")
        start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "Hyperplane.ServerConcurrency.dll"))
        start.ArgumentList.Add("--cancellation-probe")
        start.ArgumentList.Add(probe)
        start.UseShellExecute = false
        start.RedirectStandardOutput = true
        start.RedirectStandardError = true
        using let process = Process.Start(start)!!
        try {
            let output = process.StandardOutput.ReadToEndAsync()
            let errors = process.StandardError.ReadToEndAsync()
            // The child enforces the 3s cancellation bound; this also covers startup and data preparation.
            await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(20))
            let stdout = await output
            let stderr = await errors
            Assert.True(process.ExitCode == expectedExitCode, stdout + stderr)
            if expectedExitCode == 0 && probe != "pre-entry" {
                Assert.Contains("entered numerical phase: " + probe, stdout)
            }
            Assert.Contains(
                if expectedExitCode == 0 {
                    "cancellation probe passed"
                } else {
                    "cancellation watchdog expired"
                },
                stdout + stderr
            )
        } finally {
            if !process.HasExited {
                process.Kill(true)
                await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(3))
            }
        }
    }

    @Fact
    public async func CancellationWatchdogReapsANonCooperativeWorker() {
        await CancelRunning("noncooperative", 2)
    }

    @Fact
    public async func NumericalProbeRejectsCancellationBeforeItsTargetLoop() {
        await CancelRunning("pre-entry")
    }

    @Fact
    public async func CancelsPooledNeighborTrainingAfterSearchWithoutPublishing() {
        await CancelRunning("pooled")
    }

    @Fact
    public async func CancelsTrainingDuringBuiltinNeighborSearchWithoutPublishing() {
        await CancelRunning("builtin-search")
    }

    @Fact
    public func NeighborSortingStopsDuringComparisonAndPreservesTheCancellationException() {
        using let source = CancellationTokenSource()
        using let operation = OperationScope.Enter(source.Token)
        let order = [4096]int32
        for i in 0 ... order.Length {
            order[i] = order.Length - i
        }
        var comparisons = 0
        let error = Assert.ThrowsAny[OperationCanceledException](
            () -> OutcomeNeighborOrder.Sort(
                order,
                (a, b) -> {
                    comparisons += 1
                    if comparisons == 64 {
                        source.Cancel()
                    }
                    return a.CompareTo(b)
                }
            )
        )
        Assert.Equal(64, comparisons)
        Assert.Equal(source.Token, error.CancellationToken)
    }

    @Fact
    public async func CancelsRidgeAndKernelCrossValidationDuringTraining() {
        await CancelRunning("ridge")
        await CancelRunning("kernel")
    }

    @Fact
    public async func CancelsLinearResidualAndOutcomeHeadTrainingDuringWork() {
        await CancelRunning("linear")
        await CancelRunning("residual")
        await CancelRunning("outcome")
    }
}
