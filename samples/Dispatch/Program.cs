using System.Diagnostics;
using System.Net;
using System.Reflection;
using System.Text.Json;
using Cider;
using Cider.Native;
using Hyperplane;
using Hyperplane.Cider;

var builder = WebApplication.CreateBuilder(args);
var port = builder.Configuration.GetValue("port", 5078);
builder.WebHost.ConfigureKestrel(options =>
{
    options.Listen(IPAddress.Loopback, port);
    options.Limits.MaxRequestBodySize = 16 * 1024;
});
var gguf = builder.Configuration["gguf"];
var embeddingPath = builder.Configuration["embedding-gguf"];
if (gguf is null && embeddingPath is not null)
    throw new ArgumentException("--embedding-gguf also requires --gguf.");
var model = gguf ?? "scripted";
using var backend = gguf is null ? null : new LlamaCppBackend(gguf);
using var session = gguf is null ? null : new LlamaSession(gguf);
using var reader = embeddingPath is not null ? CiderEmbedder.FromGguf(embeddingPath)
    : backend is not null ? new CiderEmbedder(backend) : null;
var engine = new Dispatch(reader, backend, session, model);
if (builder.Configuration.GetValue("check", false))
{
    await engine.Check();
    return;
}
var app = builder.Build();
app.MapGet("/", () => Results.Stream(Assembly.GetExecutingAssembly()
    .GetManifestResourceStream("Dispatch.index.html")!, "text/html; charset=utf-8"));
app.MapGet("/api/mode", () => new { live = true, native = session is not null });
// A single session and feedback ledger are shared by this local teaching app.
using var gate = new SemaphoreSlim(1);
app.MapPost("/api/dispatch", async (Ticket ticket, CancellationToken token) =>
{
    if (string.IsNullOrWhiteSpace(ticket.Text) || ticket.Text.Length > 512 ||
        !double.IsFinite(ticket.Threshold) || ticket.Threshold is < 0 or > 1)
        return Results.BadRequest(new { error = "Use 1–512 characters and a threshold between 0 and 1." });
    if (!await gate.WaitAsync(0, token))
        return Results.Json(new { error = "Another ticket is running. Try again shortly." }, statusCode: 503);
    try { return Results.Ok(await engine.Run(ticket, token)); }
    finally { gate.Release(); }
});
app.MapPost("/api/outcomes", async (Feedback feedback, CancellationToken token) =>
{
    await gate.WaitAsync(token);
    try
    {
        return engine.Record(feedback) ? Results.Ok() : Results.Conflict(new { error = "Run this ticket again before recording another outcome." });
    }
    finally { gate.Release(); }
});
await app.RunAsync();

record Ticket(string Text, double Threshold);
record Feedback(Guid Id, bool Resolved);
record Proposal(string Ticket, string Priority);
record Trace(Guid Id, string Route, string Source, string[] Candidates, double[] Probabilities,
    double None, double Confidence, double? Fallback, Proposal Arguments, string? Evidence, double Milliseconds);

sealed class Dispatch
{
    private static readonly RouteOption[] Tools =
    [
        new("billing", "Duplicate charge, invoice, payment, refund"),
        new("support", "API error, webhook failure, outage, service down"),
        new("account", "Account access, password reset, cannot log in")
    ];
    private readonly DecisionService vectors;
    private readonly HybridRouter router;
    private readonly LlamaSession? session;
    private InMemoryOutcomeStore outcomes;
    private (Guid Id, float[] State, string Route)? pending;
    private int sequence;

    public Dispatch(CiderEmbedder? reader, LlamaCppBackend? backend, LlamaSession? session, string model)
    {
        this.session = session;
        var demo = new DeterministicLogitBackend();
        demo.SetQuestionLogits("choice", new() { ["billing"] = 1, ["support"] = 4, ["account"] = 0 });
        var client = new DecisionClient((ILogitBackend?)backend ?? demo, model);
        vectors = new DecisionService(embedder: new CachedEmbedder((IEmbedder?)reader ?? new ExampleReader(), 128));
        outcomes = new(vectors.TextTag, OutcomeExactMatchPolicy.Float32);
        router = new(vectors, client, "Which team should handle this ticket first?", Tools, 2);
    }

    public async Task<Trace> Run(Ticket ticket, CancellationToken token)
    {
        var start = Stopwatch.GetTimestamp();
        var state = vectors.Embed([ticket.Text], token)[0];
        var evidence = outcomes.Search([state], Tools.Select(x => x.Label).ToArray(), 4, null, false);
        // Only trust a nearby route when its observed mean is clearly positive and uniquely best.
        var nearby = evidence.Select(pair => (Route: pair.Key, Cases: pair.Value[0]
            .Where(c => c.Distance < 0.005).ToArray())).Where(x => x.Cases.Length > 0)
            .Select(x => (x.Route, Mean: x.Cases.Average(c => c.Outcome), Id: x.Cases[0].Id))
            .OrderByDescending(x => x.Mean).ToArray();
        var reuse = nearby.Length > 0 && nearby[0].Mean >= 0.75 &&
            (nearby.Length == 1 || nearby[0].Mean > nearby[1].Mean);
        var decision = reuse ? null : await router.RouteAsync(ticket.Text, state, ticket.Threshold, token);
        var first = decision?.VectorAnswer ?? vectors.DecideVector(state, router.QuestionRef, ticket.Threshold, token);
        var route = decision?.Label ?? nearby[0].Route;
        var ranked = Enumerable.Range(0, first.Labels.Count).OrderByDescending(i => first.Probabilities[i]).Take(2).ToArray();
        var args = Generate(ticket.Text, route, token);
        var id = Guid.NewGuid();
        pending = (id, state, route);
        return new Trace(id, route, reuse ? "memory" : decision!.Escalated ? "cider" : "vector",
            ranked.Select(i => first.Labels[i]).ToArray(), ranked.Select(i => first.Probabilities[i]).ToArray(),
            first.NoneProbability, first.Confidence, decision?.FallbackConfidence, args,
            reuse ? nearby[0].Id : null, Stopwatch.GetElapsedTime(start).TotalMilliseconds);
    }

    public bool Record(Feedback feedback)
    {
        if (pending is not { } p || p.Id != feedback.Id) return false;
        if (outcomes.Count >= 128) outcomes = new(vectors.TextTag, OutcomeExactMatchPolicy.Float32);
        outcomes.Add($"case-{++sequence:000}", p.Route, p.State, feedback.Resolved ? 1 : 0);
        pending = null;
        return true;
    }

    private Proposal Generate(string text, string route, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        if (session is null)
            return new("T-912", text.Contains("outage", StringComparison.OrdinalIgnoreCase) ? "urgent" : "normal");
        session.Clear();
        const string grammar = """root ::= "{\"priority\":\"" ("normal" | "urgent") "\"}" """;
        using var sampler = session.CreateSampler(SamplingOptions.Greedy().WithGrammar(grammar));
        var input = session.Tokenize($"Set priority for {route}. Outages are urgent; otherwise normal.\nTicket: {text}\nJSON:\n", false, false);
        var result = new TokenGenerator(session, sampler).Run(input, new GenerationOptions { MaxTokens = 32 },
            _ => { token.ThrowIfCancellationRequested(); return StepAction.Continue; });
        if (result.Reason != StopReason.EndOfGeneration) throw new InvalidDataException("Incomplete argument generation.");
        using var json = JsonDocument.Parse(result.Text);
        return new("T-912", json.RootElement.GetProperty("priority").GetString()!);
    }

    public async Task Check()
    {
        var ticket = new Ticket("I was charged twice on invoice #912. Please refund the duplicate charge.", 0);
        var first = await Run(ticket, default);
        var uncertain = ticket with { Text = "The payment webhook returns an API error after a duplicate charge.", Threshold = 1 };
        var second = await Run(uncertain, default);
        if (!Record(new(second.Id, true)) || Record(new(second.Id, true))) throw new InvalidOperationException("Feedback must be single-use.");
        var third = await Run(uncertain, default);
        if ((session is null && first.Source != "vector") || second.Source != "cider" ||
            third.Source != "memory" || second.Route != third.Route) throw new InvalidOperationException("Unexpected route.");
        Console.WriteLine(JsonSerializer.Serialize(new[] { first, second, third }, JsonSerializerOptions.Web));
    }
}

// Transparent features for the offline exercise. No model quality claims.
sealed class ExampleReader : IEmbedder
{
    public EmbedderProfile Profile { get; } = new("experimental:dispatch", "dispatch/keywords", new string('1', 40), 3, "none");
    public float[][] Embed(string[] texts, CancellationToken cancellationToken = default) => texts.Select(text =>
    {
        cancellationToken.ThrowIfCancellationRequested();
        float Hit(params string[] terms) => terms.Any(t => text.Contains(t, StringComparison.OrdinalIgnoreCase)) ? 1f : 0f;
        float[] v = [Hit("charge","refund","payment","invoice","billed"), Hit("API","webhook","error","outage","down"), Hit("password","account","log in")];
        return VectorMath.Normalize(v.Sum() == 0 ? new float[] { 1,1,1 } : v);
    }).ToArray();
}
