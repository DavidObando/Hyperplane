using Hyperplane;

internal static class CancellationProbe
{
    public static int Run(string name)
    {
        try
        {
            if (name == "noncooperative")
            {
                Check(_ => { while (true) Thread.SpinWait(1000); }, TimeSpan.FromMilliseconds(100));
                throw new InvalidOperationException("Noncooperative probe unexpectedly completed");
            }
            if (name is "pooled" or "builtin-search")
            {
                CheckNeighborTraining(name == "builtin-search");
                Console.WriteLine($"cancellation probe passed: {name}");
                return 0;
            }

            var n = name == "ridge" ? 60000 : name is "population" or "kernel" ? 512 : 12000;
            var d = name is "ridge" or "kernel" ? 32 : 8;
            var (x, states, labels, y) = Data(n, d);
            var tag = new VectorTag("experimental:test", "0123456789abcdef0123456789abcdef01234567", "unit", d);
            float[][] options = [[1,0,0,0,0,0,0,0], [0,1,0,0,0,0,0,0], [0,0,1,0,0,0,0,0]];
            string[] names = ["a", "b", "c"];
            Action<CancellationToken> action = name switch
            {
                "population" => token => SpaceOps.PopulationShift(states, states, permutations: int.MaxValue, cancellationToken: token),
                "ridge" => token => RegressionFamily.Fit("ridge", tag, x, y, cancellationToken: token),
                "kernel" => token => RegressionFamily.Fit("kernel", tag, x, y, "kernel_ridge", cancellationToken: token),
                "linear" => token => LinearChoiceFamily.Fit("linear", tag, x, labels, names, options, cancellationToken: token),
                "residual" => token => ResidualChoiceFamily.Fit(
                    "residual", tag, HeadBundle.Heuristic(8).Head, options[0], states, labels, names, options, cancellationToken: token),
                "outcome" => token => OutcomeHeads.Fit(
                    new OutcomeRecords(states, labels, y, Enumerable.Range(0, n).Select(i => i % 10 == 0 ? 1 : i % 10 == 1 ? 2 : 0).ToArray()),
                    labels, options, maxEpochs: 100, cancellationToken: token),
                _ => throw new ArgumentException($"Unknown cancellation probe '{name}'")
            };
            Check(action, TimeSpan.FromSeconds(3));
            Console.WriteLine($"cancellation probe passed: {name}");
            return 0;
        }
        catch (TimeoutException error)
        {
            Console.Error.WriteLine($"cancellation watchdog expired: {error}");
            return 2;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error);
            return 1;
        }
    }

    private static void Check(Action<CancellationToken> action, TimeSpan timeout,
        ManualResetEventSlim? phase = null, Action<OperationCanceledException>? canceled = null)
    {
        using var source = new CancellationTokenSource();
        using var entered = new ManualResetEventSlim();
        var task = Task.Factory.StartNew(() =>
        {
            entered.Set();
            action(source.Token);
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            if (!entered.Wait(TimeSpan.FromSeconds(3)))
                throw new TimeoutException("Numerical worker did not start");
            if (phase is not null && !phase.Wait(TimeSpan.FromSeconds(3)))
                throw new TimeoutException("Numerical worker did not reach the requested phase");
            if (task.Wait(TimeSpan.FromMilliseconds(50)))
                throw new InvalidOperationException("Numerical work completed before cancellation");
            var clock = System.Diagnostics.Stopwatch.StartNew();
            source.Cancel();
            try
            {
                if (!task.Wait(timeout))
                    throw new TimeoutException("Numerical work did not observe cancellation before its deadline");
            }
            catch (AggregateException)
            {
                // Unwrap cancellation or the original worker failure below, after the bounded wait.
            }
            try
            {
                task.GetAwaiter().GetResult();
                throw new InvalidOperationException("Numerical work ignored cancellation");
            }
            catch (OperationCanceledException error)
            {
                canceled?.Invoke(error);
                Console.WriteLine($"cancellation observed in {clock.Elapsed.TotalMilliseconds:F1} ms");
            }
        }
        finally
        {
            source.Cancel();
        }
        // A noncooperative worker cannot be aborted safely in-process; returning exits this isolated process.
    }

    private static void CheckNeighborTraining(bool builtin)
    {
        using var store = new NeighborTrainingStore(builtin);
        var service = new OutcomeService();
        var handle = service.RegisterStore(store);
        var options = Enumerable.Range(0, builtin ? 1 : 32).Select(i => $"option-{i}").ToArray();
        Check(token => service.RegisterFamily("pooled-canceled", handle, options, k: 1024, cancellationToken: token),
            TimeSpan.FromSeconds(3), store.PhaseStarted, error =>
            {
                var frame = builtin ? "InMemoryOutcomeStore.Search" : "ComputeMemoryPolicy";
                if (error.StackTrace?.Contains(frame, StringComparison.Ordinal) != true)
                    throw new InvalidOperationException($"Cancellation missed the requested neighbor phase ({frame})", error);
            });
        try
        {
            service.Family("pooled-canceled");
            throw new InvalidOperationException("Canceled pooled training published a family");
        }
        catch (ContractError) { }
    }

    private sealed class NeighborTrainingStore : IOutcomeStore, IDisposable
    {
        private readonly InMemoryOutcomeStore? builtin;
        public readonly ManualResetEventSlim PhaseStarted = new();
        public VectorTag Tag => new("experimental:test", "0123456789abcdef0123456789abcdef01234567", "unit", 2);
        public string ReadAfterWrite => "immediate";
        public string Distance => "squared_l2";

        public NeighborTrainingStore(bool useBuiltin)
        {
            if (useBuiltin)
            {
                builtin = new InMemoryOutcomeStore(Tag);
                for (var i = 0; i < 32768; i++)
                    builtin.Add($"case-{i}", "option-0", [1, (i % 1024) / 1024f], i % 7);
            }
        }

        public Dictionary<string, OptionCases> Export()
        {
            if (builtin is not null) return builtin.Export();
            var vectors = Enumerable.Range(0, 1024).Select(_ => new float[] { 1, 0 }).ToArray();
            var outcomes = Enumerable.Range(0, 1024).Select(i => (double)(i % 7)).ToArray();
            return Enumerable.Range(0, 32).ToDictionary(i => $"option-{i}", _ => new OptionCases(vectors, outcomes));
        }

        public Dictionary<string, Evidence[][]> Search(
            float[][] queries, string[] options, int k, System.Text.Json.Nodes.JsonObject? filters, bool exactMatch)
        {
            if (builtin is not null)
            {
                PhaseStarted.Set();
                return builtin.Search(queries, options, k, filters, exactMatch);
            }
            // Share immutable evidence so the measured phase is aggregation/selection, not adapter allocation.
            var evidence = Enumerable.Range(0, k).Select(i => new Evidence($"case-{i}", i % 7, 0)).ToArray();
            var rows = Enumerable.Repeat(evidence, queries.Length).ToArray();
            var found = options.ToDictionary(option => option, _ => rows);
            PhaseStarted.Set();
            return found;
        }

        public void Dispose() => PhaseStarted.Dispose();
    }

    private static (double[][] X, float[][] States, int[] Labels, double[] Y) Data(int n, int dimensions)
    {
        var rng = new Rng(91);
        var x = new double[n][];
        var states = new float[n][];
        var labels = new int[n];
        var y = new double[n];
        for (var i = 0; i < n; i++)
        {
            var row = new double[dimensions];
            for (var j = 0; j < dimensions; j++) row[j] = rng.NextNormal();
            x[i] = VectorMath.Normalize64(row);
            states[i] = VectorMath.ToFloat32(x[i]);
            labels[i] = i % 3;
            y[i] = x[i][0] + x[i][1];
        }
        return (x, states, labels, y);
    }
}
