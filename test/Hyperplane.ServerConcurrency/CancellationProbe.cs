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
            if (name == "pre-entry")
            {
                try
                {
                    Check(token =>
                    {
                        token.WaitHandle.WaitOne();
                        token.ThrowIfCancellationRequested();
                    }, TimeSpan.FromSeconds(3), "ridge", phaseTimeout: TimeSpan.FromMilliseconds(100));
                }
                catch (TimeoutException error) when (error.Message.Contains("did not reach phase", StringComparison.Ordinal))
                {
                    Console.WriteLine("cancellation probe passed: pre-entry cancellation rejected");
                    return 0;
                }
                throw new InvalidOperationException("Pre-entry cancellation unexpectedly satisfied a numerical probe");
            }
            if (name is "pooled" or "builtin-search")
            {
                CheckNeighborTraining(name == "builtin-search");
                Console.WriteLine($"cancellation probe passed: {name}");
                return 0;
            }

            var n = name is "population" or "kernel" ? 128 : 640;
            var d = name is "ridge" or "kernel" ? 32 : 8;
            var (x, states, labels, y) = Data(n, d);
            var tag = new VectorTag("experimental:test", "0123456789abcdef0123456789abcdef01234567", "unit", d);
            float[][] options = [[1,0,0,0,0,0,0,0], [0,1,0,0,0,0,0,0], [0,0,1,0,0,0,0,0]];
            string[] names = ["a", "b", "c"];
            Action<CancellationToken> action = name switch
            {
                "population" => token => SpaceOps.PopulationShift(states, states, permutations: 19, cancellationToken: token),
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
            Check(action, TimeSpan.FromSeconds(3), name);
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
        string? phase = null, Action<OperationCanceledException>? canceled = null, TimeSpan? phaseTimeout = null)
    {
        using var source = new CancellationTokenSource();
        using var entered = new ManualResetEventSlim();
        using var reached = new ManualResetEventSlim();
        using var resume = new ManualResetEventSlim();
        var observed = 0;
        using var probe = OperationProbe.Enter(name =>
        {
            if (name != phase || Interlocked.CompareExchange(ref observed, 1, 0) != 0) return;
            reached.Set();
            // Deliberately do not use the request token: only library loop checks may observe cancellation.
            if (!resume.Wait(TimeSpan.FromSeconds(10)))
                throw new TimeoutException($"Controller did not release numerical phase '{phase}'");
        });
        var task = Task.Factory.StartNew(() =>
        {
            entered.Set();
            action(source.Token);
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            if (!entered.Wait(TimeSpan.FromSeconds(3)))
                throw new TimeoutException("Numerical worker did not start");
            if (phase is not null)
            {
                var ready = WaitHandle.WaitAny(
                    [reached.WaitHandle, ((IAsyncResult)task).AsyncWaitHandle], phaseTimeout ?? TimeSpan.FromSeconds(10));
                if (ready == 1)
                    throw new InvalidOperationException($"Numerical worker exited before reaching phase '{phase}'", task.Exception);
                if (ready == WaitHandle.WaitTimeout)
                    throw new TimeoutException($"Numerical worker did not reach phase '{phase}'");
                Console.WriteLine($"entered numerical phase: {phase}");
            }
            var clock = System.Diagnostics.Stopwatch.StartNew();
            source.Cancel();
            resume.Set();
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
                if (error.CancellationToken != source.Token)
                    throw new InvalidOperationException("Worker observed the wrong cancellation token", error);
                canceled?.Invoke(error);
                Console.WriteLine($"cancellation observed in {clock.Elapsed.TotalMilliseconds:F1} ms");
            }
        }
        finally
        {
            source.Cancel();
            resume.Set();
            if (phase is not null && !task.IsCompleted)
            {
                try { task.Wait(TimeSpan.FromSeconds(3)); }
                catch (AggregateException) { }
            }
            if (task.IsCompleted) task.Dispose();
        }
        // A noncooperative worker cannot be aborted safely in-process; returning exits this isolated process.
    }

    private static void CheckNeighborTraining(bool builtin)
    {
        var store = new NeighborTrainingStore(builtin);
        var service = new OutcomeService();
        var handle = service.RegisterStore(store);
        var options = Enumerable.Range(0, builtin ? 1 : 32).Select(i => $"option-{i}").ToArray();
        Check(token => service.RegisterFamily("pooled-canceled", handle, options, k: 1024, cancellationToken: token),
            TimeSpan.FromSeconds(3), builtin ? "builtin-search" : "pooled", error =>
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

    private sealed class NeighborTrainingStore : IOutcomeStore
    {
        private readonly InMemoryOutcomeStore? builtin;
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
                return builtin.Search(queries, options, k, filters, exactMatch);
            }
            // Share immutable evidence so the measured phase is aggregation/selection, not adapter allocation.
            var evidence = Enumerable.Range(0, k).Select(i => new Evidence($"case-{i}", i % 7, 0)).ToArray();
            var rows = Enumerable.Repeat(evidence, queries.Length).ToArray();
            var found = options.ToDictionary(option => option, _ => rows);
            return found;
        }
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
