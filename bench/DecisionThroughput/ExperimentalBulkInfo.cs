using Cider;
using Cider.Native;
using Hyperplane;
using Hyperplane.Cider;

// Benchmark-only sketch for one pinned native configuration, not an API-compatible production reader.
sealed class ExperimentalBulkInfo(CiderEmbedder inner) : IEmbedderWithInfo, IEmbeddingInfoAvailability, IReaderIdentity
{
    readonly LlamaEmbedder llama = (LlamaEmbedder)inner.Backend;
    readonly EmbeddingOptions options = new() { TruncateToContext = true, Normalize = true };
    int fallbacks;
    public int Fallbacks => Volatile.Read(ref fallbacks);
    public EmbedderProfile Profile => inner.Profile;
    public ReaderIdentity? ReaderIdentity => inner.ReaderIdentity;
    public bool MayProvideEmbeddingInfo => true;
    public float[][] Embed(string[] texts, CancellationToken token = default) => inner.Embed(texts, token);
    public Task<float[][]> EmbedAsync(string[] texts, CancellationToken token = default) => inner.EmbedAsync(texts, token);
    public Task<EmbeddingRow[]> EmbedWithInfoAsync(string[] texts, CancellationToken token = default) =>
        Task.Run(() => EmbedWithInfo(texts, token), token);

    public EmbeddingRow[] EmbedWithInfo(string[] texts, CancellationToken token = default)
    {
        var inputs = texts.Select(t => inner.PromptPrefix + t).ToArray();
        var counts = new int[texts.Length];
        long total = 0;
        for (int i = 0; i < inputs.Length; i++)
        {
            token.ThrowIfCancellationRequested();
            total += counts[i] = llama.CountTokens(inputs[i], options.AddSpecialTokens, false);
        }
        var result = llama.Embed(inputs, options, token);
        token.ThrowIfCancellationRequested();
        if (result.PromptTokens < 0 || result.PromptTokens > total) throw new Exception("Invalid token accounting");
        if (result.Embeddings.Length != texts.Length || result.Dimensions != Profile.Dimensions ||
            result.Provenance.ModelHash != inner.Provenance.ModelHash ||
            result.Provenance.Pooling != inner.Provenance.Pooling ||
            result.Provenance.Dimensions != Profile.Dimensions ||
            llama.ContextWindowTokens != ReaderIdentity!.Context)
            throw new Exception("Reader provenance mismatch");
        if (result.PromptTokens != total)
        {
            Interlocked.Increment(ref fallbacks);
            return inner.EmbedWithInfo(texts, token);
        }
        return result.Embeddings.Select((v, i) =>
        {
            token.ThrowIfCancellationRequested();
            if (v.Length != Profile.Dimensions || v.Any(x => !float.IsFinite(x)) || VectorMath.Norm(v) <= 1e-12)
                throw new Exception("Invalid vector");
            return new EmbeddingRow(VectorMath.Normalize(v), new EmbeddingInfo(counts[i], false));
        }).ToArray();
    }
}
