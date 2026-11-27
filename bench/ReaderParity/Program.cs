using System.Text.Json;
using System.Security.Cryptography;
using Cider;
using Cider.Native;
using Hyperplane;
using Hyperplane.Cider;

if (args.Length != 4)
    throw new ArgumentException("Usage: ReaderParity <gguf> <head-dir> <cases.json> <reference-vectors.json>");

var cases = JsonSerializer.Deserialize<Case[]>(File.ReadAllText(args[2]),
    new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
var texts = cases.SelectMany(c => new[] { c.Question }.Concat(c.Options).Concat(c.States)).ToArray();
var reference = JsonSerializer.Deserialize<float[][]>(File.ReadAllText(args[3]))!;
if (reference.Length != texts.Length || reference.Any(v => v.Length != 768 ||
    v.Any(x => !float.IsFinite(x)) || v.All(x => x == 0)))
    throw new InvalidDataException("Invalid reference vectors.");
foreach (var (file, expected) in new[] {
    ("config.json", Venn1.HeadConfigSha256), ("universal.safetensors", Venn1.HeadSha256) })
{
    using var stream = File.OpenRead(Path.Combine(args[1], file));
    if (!Convert.ToHexStringLower(SHA256.HashData(stream)).Equals(expected, StringComparison.Ordinal))
        throw new InvalidDataException($"Not the pinned venn-1 {file}.");
}

// Ownership transfers to CiderEmbedder even when construction fails.
var backend = new LlamaEmbedder(args[0], nCtx: 2048, nBatch: 2048,
    device: LlamaDeviceOptions.Cpu());
using var reader = new CiderEmbedder(backend, assertVenn1: true,
    options: new EmbeddingOptions { TruncateToContext = true }, ownsBackend: true);
var actual = reader.Embed(texts);
var bundle = HeadBundle.Load(args[1]);
Console.WriteLine($"profile={reader.Profile.Id}; pooling={reader.Provenance.Pooling}; model_hash={reader.Provenance.ModelHash}");
var cosines = actual.Zip(reference, (a, b) =>
    a.Zip(b, (x, y) => (double)x * y).Sum() /
    Math.Sqrt(a.Sum(x => (double)x * x) * b.Sum(x => (double)x * x))).ToArray();
Console.WriteLine($"texts={texts.Length}; cosine mean={cosines.Average():F8}; min={cosines.Min():F8}; max={cosines.Max():F8}");

int offset = 0, total = 0, same = 0, ggufNone = 0, referenceNone = 0;
foreach (var c in cases)
{
    int q = offset, firstOption = q + 1, firstState = firstOption + c.Options.Length;
    var gp = bundle.Head.Prepare(actual[q], actual.Skip(firstOption).Take(c.Options.Length).ToArray(), bundle.ChoiceTemperature);
    var rp = bundle.Head.Prepare(reference[q], reference.Skip(firstOption).Take(c.Options.Length).ToArray(), bundle.ChoiceTemperature);
    for (int i = 0; i < c.States.Length; i++)
    {
        var gl = gp.Logits(actual[firstState + i]);
        var rl = rp.Logits(reference[firstState + i]);
        int gd = Array.IndexOf(gl, gl.Max()), rd = Array.IndexOf(rl, rl.Max());
        same += gd == rd ? 1 : 0;
        ggufNone += gd == c.Options.Length ? 1 : 0;
        referenceNone += rd == c.Options.Length ? 1 : 0;
        total++;
    }
    offset = firstState + c.States.Length;
}
Console.WriteLine($"decisions={same}/{total}; gguf_none={ggufNone}; reference_none={referenceNone}");

record Case(string Question, string[] Options, string[] States);
