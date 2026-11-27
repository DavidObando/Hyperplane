package Hyperplane.Tests

import Hyperplane
import Hyperplane.Server
import System
import System.Diagnostics
import System.IO
import System.Net.Http
import System.Net.Sockets
import System.Reflection
import System.Text
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks
import Xunit

public class ServerDeadlineTests {
    @Fact
    public func TimeoutConfigurationRejectsInvalidValuesAndDefaultsToDisabled() {
        Assert.Equal(0, ServerOptions.Parse([]string{}).RequestTimeoutMs)
        Assert.Equal(
            Int32.MaxValue,
            ServerOptions.Parse([]string{"--request-timeout-ms", "2147483647"}).RequestTimeoutMs
        )
        for value in[]string{"-1", "1.5", "bad", "2147483648"} {
            Assert.Throws[ArgumentException](() -> ServerOptions.Parse([]string{"--request-timeout-ms", value}))
        }
        Assert.Throws[ArgumentException](() -> ServerOptions.Parse([]string{"--request-timeout-ms"}))
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        Assert.Throws[ArgumentOutOfRangeException](
            () -> HyperplaneServer(service, defaultRequestTimeout: TimeSpan.FromMilliseconds(-2))
        )
        Assert.Throws[ArgumentOutOfRangeException](
            () -> HyperplaneServer(
                service,
                defaultRequestTimeout: TimeSpan.FromMilliseconds(float64(Int32.MaxValue) + 1)
            )
        )
        using let disabled = HyperplaneServer(service)
        Assert.Equal(TimeSpan.Zero, disabled.DefaultRequestTimeout)
    }

    @Fact
    public async func DeadlineCancelsCooperativeTrainingWithoutPublishingAFamily() {
        let home = Fixture.TempDir()
        let reader = BlockingEmbedder()
        let service = DecisionService(HeadBundle.Heuristic(2), reader, home)
        let clock = ControlledDeadlineClock()
        using let server = HyperplaneServer(
            service,
            defaultRequestTimeout: TimeSpan.FromMilliseconds(500),
            timeProvider: clock
        )
        let port = server.Start()
        using let client = HttpClient()
        client.Timeout = TimeSpan.FromSeconds(5)
        let body = JsonObject()
        body["objective"] = "regress"
        body["target"] = "value"
        body["alphas"] = Js.Parse("[1]")
        body["cv"] = Js.Parse("{\"folds\":2,\"repeats\":1}")
        let examples = JsonArray()
        for i in 0 ... 30 {
            let item = JsonObject()
            item["state"] = if i == 0 {
                "block"
            } else {
                "training row $i"
            }
            item["value"] = i
            Js.Add(examples, item)
        }
        body["examples"] = examples
        let request = client.PutAsync(
            "http://127.0.0.1:$port/families/deadline",
            StringContent(Js.Write(body), Encoding.UTF8, "application/json")
        )
        try {
            Assert.True(await TestWorker.Run(() -> reader.Started.Wait(TimeSpan.FromSeconds(3))))
            clock.Expire()
            using let response = await request
            Deadline(response)
            Assert.True(reader.Completed.Wait(TimeSpan.FromSeconds(1)))
            Assert.Equal(0L, service.EmbedCount)
            Assert.Null(service.Family("deadline"))
            Assert.Empty(Directory.GetFiles(Path.Combine(home, "registry", "families")))
            using let health = await client.GetAsync("http://127.0.0.1:$port/health")
            Assert.Equal(200, int32(health.StatusCode))
        } finally {
            reader.Resume.Set()
        }
    }

    @Fact
    public async func DeadlineBoundsAnIncompleteHttpBody() {
        using let server = HyperplaneServer(
            DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2)),
            defaultRequestTimeout: TimeSpan.FromMilliseconds(200)
        )
        let port = server.Start()
        using let client = TcpClient()
        await client.ConnectAsync("127.0.0.1", port)
        using let stream = client.GetStream()
        let bytes = Encoding.UTF8.GetBytes(
            "POST /indexes HTTP/1.1\r\nHost: 127.0.0.1:$port\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{"
        )
        await stream.WriteAsync(bytes, 0, bytes.Length)
        using let reader = StreamReader(stream, Encoding.UTF8)
        let status = await reader.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(5))
        Assert.Contains("504", status)
        while true {
            let header = await reader.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(5))
            Assert.NotNull(header)
            if header == "" {
                break
            }
        }
        let body = await reader.ReadToEndAsync().WaitAsync(TimeSpan.FromSeconds(5))
        Assert.Equal("deadline_exceeded", Js.Str(Js.Parse(body)!!["error"]!!["code"]))
    }

    @Fact
    public async func StartedStreamsReportDeadlineAndStopScoring() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let family = ProbeRegressionFamily(service.TextTag)
        family.BlockAfter = 1
        family.Resume.Reset()
        service.CommitFamily(family)
        let handle = service.RegisterIndex(Js.Parse("[[1,0],[0,1]]"), Js.Parse("[\"a\",\"b\"]"))
        let clock = ControlledDeadlineClock()
        using let server = HyperplaneServer(
            service,
            defaultRequestTimeout: TimeSpan.FromMilliseconds(500),
            timeProvider: clock
        )
        let port = server.Start()
        using let client = HttpClient()
        client.Timeout = TimeSpan.FromSeconds(5)
        using let request = HttpRequestMessage(HttpMethod.Post, "http://127.0.0.1:$port/index-apply/$handle")
        request.Content = StringContent(
            "{\"type\":\"index_apply\",\"family\":\"probe\",\"batch_size\":1}",
            Encoding.UTF8,
            "application/json"
        )
        try {
            using let response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead)
            Assert.Equal(200, int32(response.StatusCode))
            using let stream = response.Content.ReadAsStream()
            using let reader = StreamReader(stream, Encoding.UTF8)
            let first = await reader.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(5))
            Assert.Equal(0, Js.Int(Js.Parse(first!!)!!["offset"])!!)
            Assert.True(await TestWorker.Run(() -> family.Blocked.Wait(TimeSpan.FromSeconds(3))))
            clock.Expire()
            var broken = false
            var terminal string? = nil
            try {
                terminal = await reader.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(5))
            } catch (e IOException) {
                broken = true
            } catch (e HttpRequestException) {
                broken = true
            }
            if !broken {
                Assert.NotNull(terminal)
                Assert.Equal("deadline_exceeded", Js.Str(Js.Parse(terminal!!)!!["error"]!!["code"]))
            }
            Assert.Equal(1, family.Calls)
        } finally {
            family.Resume.Set()
        }
    }

    @Fact
    public func DeleteDeadlinesCancelFamilyAndCalibrationWriterWaits() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let family = BlockingFamily(service.TextTag)
        service.CommitFamily(family)
        service.SetCalibration("blocking", "Choice", 1.5)
        using let server = HyperplaneServer(service, defaultRequestTimeout: TimeSpan.FromMilliseconds(200))
        let port = server.Start()
        using let client = HttpClient()
        client.Timeout = TimeSpan.FromSeconds(5)
        for kind in[]string{"family", "calibration"} {
            let writer = typeof(DecisionService).GetField(
                kind + "Writer",
                BindingFlags.Instance | BindingFlags.NonPublic
            )!!.GetValue(service)!!
            let route = if kind == "family" {
                "families"
            } else {
                "calibrations"
            }
            Monitor.Enter(writer)
            try {
                using let response = client
                    .DeleteAsync("http://127.0.0.1:$port/$route/blocking")
                    .GetAwaiter()
                    .GetResult()
                Deadline(response)
                Assert.Same(family, service.Family("blocking"))
                Assert.Equal(1.5, service.Calibration("blocking")!!)
            } finally {
                Monitor.Exit(writer)
            }
        }
    }

    @Fact
    public async func ConcurrentIndexDeletesHaveExactlyOneSuccess() {
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        using let server = HyperplaneServer(service)
        for attempt in 0 ... 32 {
            let handle = service.RegisterIndex(Js.Parse("[[1,0]]"), Js.Parse("[\"a\"]"))
            using let start = Barrier(2)
            let remove = () -> {
                Assert.True(start.SignalAndWait(TimeSpan.FromSeconds(5)))
                return server.Handle(ServerRequest("DELETE", "/indexes/$handle").With("Host", "127.0.0.1"))
            }
            let first = TestWorker.Run(remove)
            let second = TestWorker.Run(remove)
            let results = await Task.WhenAll(first, second)
            Assert.True(
                (results[0].Status == 200 && results[1].Status == 404) ||
                    (results[0].Status == 404 && results[1].Status == 200)
            )
            let missing = if results[0].Status == 404 {
                results[0]
            } else {
                results[1]
            }

            Assert.Equal("index_handle", Js.Str(Js.Parse(missing.Body)!!["error"]!!["code"]))
        }
    }

    @Fact
    public async func HttpTransportMakesProgressWithOnePoolWorker() {
        await RunOneWorkerProbe(nil, "one-worker HTTP transport passed")
        await RunOneWorkerProbe("--listener-stop-probe", "one-worker listener stop passed")
    }

    private async func RunOneWorkerProbe(argument string?, expected string) {
        let start = ProcessStartInfo("dotnet")
        start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "Hyperplane.ServerConcurrency.dll"))
        if let arg = argument { start.ArgumentList.Add(arg) }
        start.UseShellExecute = false
        start.RedirectStandardOutput = true
        start.RedirectStandardError = true
        for name in[]string{
            "DOTNET_ThreadPool_ForceMinWorkerThreads",
            "DOTNET_ThreadPool_ForceMaxWorkerThreads",
            "COMPlus_ThreadPool_ForceMinWorkerThreads",
            "COMPlus_ThreadPool_ForceMaxWorkerThreads"
        } {
            start.Environment.Remove(name)
        }
        using let process = Process.Start(start)!!
        try {
            let output = process.StandardOutput.ReadToEndAsync()
            let errors = process.StandardError.ReadToEndAsync()
            await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(20))
            let stdout = await output
            let stderr = await errors
            Assert.True(process.ExitCode == 0, stdout + stderr)
            Assert.Contains(expected, stdout)
        } finally {
            if !process.HasExited {
                process.Kill(true)
            }
        }
    }

    private func Deadline(response HttpResponseMessage) {
        Assert.Equal(504, int32(response.StatusCode))
        let body = response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        Assert.Equal("deadline_exceeded", Js.Str(Js.Parse(body)!!["error"]!!["code"]))
    }
}
