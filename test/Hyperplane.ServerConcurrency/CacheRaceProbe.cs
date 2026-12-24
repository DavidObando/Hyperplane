using System.Diagnostics;
using Hyperplane;

internal static class CacheRaceProbe
{
    public static void Run(string directory)
    {
        Directory.CreateDirectory(directory);
        foreach (var order in new[] { "true-first", "count-first", "simultaneous" })
        {
            var text = "race-" + order;
            using var count = Start(directory, "count", text);
            using var cut = Start(directory, "true", text);
            try
            {
                Ready(count);
                Ready(cut);
                if (order == "simultaneous")
                {
                    Release(count);
                    Release(cut);
                    Finished(count);
                    Finished(cut);
                }
                else
                {
                    var first = order == "true-first" ? cut : count;
                    var second = order == "true-first" ? count : cut;
                    Release(first);
                    Finished(first);
                    Release(second);
                    Finished(second);
                }
                var row = new CachedEmbedder(new Reader("count"), capacity: 65536, directory: directory, allowLegacyProfileKeys: true).EmbedWithInfo([text])[0];
                if (row.Info?.Truncated != true || row.Info.TokenCount != null ||
                    !row.Vector.SequenceEqual(new float[] { 0, 1 }))
                    throw new InvalidOperationException($"lost warning or mismatched vector: {order}");
            }
            finally
            {
                if (!count.HasExited) { count.Kill(true); count.WaitForExit(5000); }
                if (!cut.HasExited) { cut.Kill(true); cut.WaitForExit(5000); }
            }
        }
        using (var left = Start(directory, "full1", "same-slot"))
        using (var right = Start(directory, "full2", "same-slot"))
        {
            try
            {
                Ready(left);
                Ready(right);
                Release(left);
                Release(right);
                Finished(left);
                Finished(right);
                var row = new CachedEmbedder(new Reader("count"), capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
                    .EmbedWithInfo(["same-slot"])[0];
                var first = row.Info?.TokenCount == 23 && row.Vector.SequenceEqual(new float[] { 1, 0 });
                var second = row.Info?.TokenCount == 45 && row.Vector.SequenceEqual(new float[] { 0, 1 });
                if (row.Info?.Truncated != true || !(first || second))
                    throw new InvalidOperationException("same-slot write paired metadata with another vector");
            }
            finally
            {
                if (!left.HasExited) { left.Kill(true); left.WaitForExit(5000); }
                if (!right.HasExited) { right.Kill(true); right.WaitForExit(5000); }
            }
        }
        using (var writer = Start(directory, "full2", "hot-false"))
        {
            try
            {
                Ready(writer);
                var cache = CachedEmbedder.Borrowed(new Reader("false"), capacity: 65536, directory: directory, allowLegacyProfileKeys: true);
                var initial = cache.EmbedWithInfo(["hot-false"])[0];
                if (initial.Info?.Truncated != false || initial.Info.TokenCount != 12 ||
                    !initial.Vector.SequenceEqual(new float[] { 1, 0 }))
                    throw new InvalidOperationException("expected a complete false cache hit");
                Release(writer);
                Finished(writer);
                var rows = cache.EmbedWithInfoAsync(["hot-false", "hot-false"]).GetAwaiter().GetResult();
                if (rows[0].Info?.Truncated != true || rows[0].Info?.TokenCount != 45 ||
                    !rows[0].Vector.SequenceEqual(new float[] { 0, 1 }) || !ReferenceEquals(rows[0], rows[1]))
                    throw new InvalidOperationException("hot cache missed a cross-process warning or mismatched its vector");
            }
            finally
            {
                if (!writer.HasExited) { writer.Kill(true); writer.WaitForExit(5000); }
            }
        }
        Console.WriteLine("cross-process cache races passed");
    }

    public static void Write(string directory, string mode, string text)
    {
        var reader = new Reader(mode, () =>
        {
            Console.WriteLine("ready");
            if (Console.ReadLine() != "go") throw new InvalidOperationException("missing release");
        });
        new CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true).EmbedWithInfo([text]);
    }

    private static Process Start(string directory, string mode, string text)
    {
        var start = new ProcessStartInfo("dotnet")
        {
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        start.ArgumentList.Add(typeof(CacheRaceProbe).Assembly.Location);
        start.ArgumentList.Add("--cache-race-writer");
        start.ArgumentList.Add(directory);
        start.ArgumentList.Add(mode);
        start.ArgumentList.Add(text);
        return Process.Start(start) ?? throw new InvalidOperationException("Could not start cache writer");
    }

    private static void Ready(Process process)
    {
        var line = process.StandardOutput.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(15)).GetAwaiter().GetResult();
        if (line != "ready") throw new InvalidOperationException("Cache writer failed to reach barrier");
    }

    private static void Release(Process process)
    {
        process.StandardInput.WriteLine("go");
        process.StandardInput.Flush();
    }

    private static void Finished(Process process)
    {
        if (!process.WaitForExit(15000)) throw new TimeoutException("Cache writer did not finish");
        if (process.ExitCode != 0) throw new InvalidOperationException(process.StandardError.ReadToEnd());
    }

    private sealed class Reader(string mode, Action? beforeReturn = null) : IEmbedderWithInfo
    {
        private readonly DeterministicEmbedder inner = new(2);
        public EmbedderProfile Profile => inner.Profile;

        public float[][] Embed(string[] texts, CancellationToken cancellationToken = default) =>
            inner.Embed(texts, cancellationToken);

        public Task<float[][]> EmbedAsync(string[] texts, CancellationToken cancellationToken = default) =>
            Task.FromResult(Embed(texts, cancellationToken));

        public EmbeddingRow[] EmbedWithInfo(string[] texts, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var rows = texts.Select(_ => mode switch
            {
                "true" => new EmbeddingRow([0, 1], new EmbeddingInfo(null, true)),
                "full1" => new EmbeddingRow([1, 0], new EmbeddingInfo(23, true)),
                "full2" => new EmbeddingRow([0, 1], new EmbeddingInfo(45, true)),
                "false" => new EmbeddingRow([1, 0], new EmbeddingInfo(12, false)),
                _ => new EmbeddingRow([1, 0], new EmbeddingInfo(23, null))
            }).ToArray();
            beforeReturn?.Invoke();
            return rows;
        }

        public Task<EmbeddingRow[]> EmbedWithInfoAsync(string[] texts, CancellationToken cancellationToken = default) =>
            Task.FromResult(EmbedWithInfo(texts, cancellationToken));
    }
}
