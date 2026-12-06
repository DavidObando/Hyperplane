using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Text.Json.Nodes;
using Cider.Native;
using Hyperplane;
using Hyperplane.Cider;
using Hyperplane.Server;

if (args is ["--native-reader-identity", var modelPath, var runtimePath])
{
    var device = LlamaDeviceOptions.ExplicitCpu();
    device.NativeLibraryPath = Path.GetFullPath(runtimePath);
    using var reader = CiderEmbedder.FromGguf(Path.GetFullPath(modelPath), device: device, nCtx: 128);
    Console.WriteLine(reader.ReaderIdentity!.ToJson().ToJsonString());
    return;
}

if (args is ["--reader-key", var backend])
{
    var device = backend == "vulkan" ? "Vulkan1" : "cpu";
    var identity = new ReaderIdentity("0123456789abcdef", "last", 8, backend, device, 2048, 2048, "truncate", "query: ", true);
    Console.WriteLine(EmbeddingKeys.ReaderKey(identity, "hello"));
    return;
}

if (args is ["--cache-race-probe", var cacheDirectory])
{
    CacheRaceProbe.Run(cacheDirectory);
    return;
}

if (args is ["--cache-race-writer", var writerDirectory, var writerMode, var text])
{
    CacheRaceProbe.Write(writerDirectory, writerMode, text);
    return;
}

if (args is ["--identity-benchmark", var headDirectory])
{
    IdentityPerformanceProbe.Run(headDirectory);
    return;
}

if (args is ["--family-identity", var manifestPath])
{
    var manifest = JsonNode.Parse(File.ReadAllText(manifestPath))!.AsObject();
    var generation = manifest["generation"]!.GetValue<string>();
    var tag = VectorTag.Parse(manifest["tag"]);
    var head = HeadBundle.Heuristic(tag.Dimensions).Head;
    var family = FamilyFormats.Load(manifest, Path.Combine(Path.GetDirectoryName(manifestPath)!, generation), head);
    Console.WriteLine(family.Identity ?? "<unavailable>");
    return;
}

if (args is ["--cancellation-probe", var probe])
{
    Environment.ExitCode = CancellationProbe.Run(probe);
    return;
}

if (args is ["--listener-stop-probe"])
{
    ThreadPool.GetMaxThreads(out _, out var io);
    if (!ThreadPool.SetMinThreads(1, 1) || !ThreadPool.SetMaxThreads(1, io))
        throw new InvalidOperationException("Could not constrain worker pool");
    var tests = Assembly.LoadFrom(Path.Combine(AppContext.BaseDirectory, "Hyperplane.Tests.dll"));
    var type = tests.GetType("Hyperplane.Tests.ServerTests", throwOnError: true)!;
    var method = type.GetMethod("StoppingTheListenerCancelsAnInFlightEmbedding")!;
    Task.Run(() => method.Invoke(Activator.CreateInstance(type), null) as Task ?? Task.CompletedTask)
        .GetAwaiter().GetResult();
    Console.WriteLine("one-worker listener stop passed");
    return;
}

if (args is ["--pipe-probe", var mode])
{
    if (mode == "flood")
    {
        Console.Error.Write(new string('e', 1024 * 1024));
        Console.Out.Write("finished");
        return;
    }
    if (mode == "hang")
    {
        Console.Out.WriteLine("started");
        Thread.Sleep(Timeout.Infinite);
        return;
    }
    throw new ArgumentException("Unknown pipe probe");
}

// Run in a child process: never change the test runner's global thread-pool settings.
ThreadPool.GetMaxThreads(out _, out var ioThreads);
if (!ThreadPool.SetMinThreads(1, 1) || !ThreadPool.SetMaxThreads(1, ioThreads))
    throw new InvalidOperationException("Could not constrain worker pool");

using var server = new HyperplaneServer(
    new DecisionService(HeadBundle.Heuristic(2), new DeterministicEmbedder(2)),
    defaultRequestTimeout: TimeSpan.FromMilliseconds(200));
var port = server.Start();

for (var attempt = 0; attempt < 3; attempt++)
{
    // Both clients leave their body pending. Neither should park the only pool worker.
    using var first = Connect();
    using var second = Connect();
    SendIncomplete(first);
    SendIncomplete(second);
    CheckResponse(first, "504", "deadline_exceeded");
    CheckResponse(second, "504", "deadline_exceeded");
    using var healthy = Connect();
    Write(healthy, $"GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    CheckResponse(healthy, "200", "\"profile\"");
}

server.Stop();
server.Wait();
Console.WriteLine("one-worker HTTP transport passed");

TcpClient Connect()
{
    var client = new TcpClient { ReceiveTimeout = 5000, SendTimeout = 5000 };
    client.Connect("127.0.0.1", port);
    return client;
}

void SendIncomplete(TcpClient client) =>
    Write(client, $"POST /indexes HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{{");

void Write(TcpClient client, string text) => client.GetStream().Write(Encoding.UTF8.GetBytes(text));

void CheckResponse(TcpClient client, string expectedStatus, string expectedBody)
{
    using var reader = new StreamReader(client.GetStream(), Encoding.UTF8, leaveOpen: true);
    var status = reader.ReadLine();
    if (status is null || !status.Contains(expectedStatus, StringComparison.Ordinal))
        throw new InvalidOperationException($"Expected {expectedStatus}, received {status}");
    while (reader.ReadLine() is { } line && line.Length != 0) { }
    var body = reader.ReadToEnd();
    if (!body.Contains(expectedBody, StringComparison.Ordinal))
        throw new InvalidOperationException($"Expected {expectedBody}, received {body}");
}
