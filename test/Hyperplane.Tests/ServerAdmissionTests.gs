package Hyperplane.Tests

import Hyperplane
import Hyperplane.Server
import System
import System.Collections.Concurrent
import System.IO
import System.Net.Http
import System.Net.Sockets
import System.Text
import System.Threading
import System.Threading.Tasks
import Xunit

// Observe admission without guessing when a socket has been accepted. Each HTTP
// operation has its own timer, including an operation still waiting for a worker.
internal class AdmissionClock : TimeProvider {
    private let timers BlockingCollection[ControlledDeadlineTimer] = BlockingCollection[ControlledDeadlineTimer]()

    public override func CreateTimer(callback TimerCallback, state object?, dueTime TimeSpan, period TimeSpan) ITimer {
        let timer = ControlledDeadlineTimer(callback, state)
        timers.Add(timer)
        return timer
    }

    public func Next() ControlledDeadlineTimer {
        if timers.TryTake(out let timer, 3000) {
            return timer
        }
        throw TimeoutException("Expected a newly admitted HTTP request")
    }
}

public class ServerAdmissionTests {
    @Fact
    public func LimitsValidateHostAndCliSettings() {
        let options = ServerOptions.Parse(
            []string{"--max-requests", "3", "--max-pending", "0", "--max-fits", "2", "--max-streams", "1"}
        )
        using let server = HyperplaneServer(options.Limits, DecisionService())
        Assert.Equal(3, server.Limits.MaxRequests)
        Assert.Equal(0, server.Limits.MaxPending)
        Assert.Equal(2, server.Limits.MaxFits)
        Assert.Equal(1, server.Limits.MaxStreams)
        for name in[]string{"--max-requests", "--max-fits", "--max-streams"} {
            Assert.Throws[ArgumentException](() -> ServerOptions.Parse([]string{name, "0"}))
        }
        for text in[]string{"-1", "foo", "2147483648"} {
            Assert.Throws[ArgumentException](() -> ServerOptions.Parse([]string{"--max-pending", text}))
        }
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerLimits(0))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerLimits(1, Int32.MaxValue))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerLimits(maxFits: 0))
        Assert.Throws[ArgumentOutOfRangeException](() -> ServerLimits(maxStreams: 0))
    }

    @Fact
    public async func QueueRejectsExcessAndExpiredWorkDoesNotWaitForAnActiveRequest() {
        let clock = AdmissionClock()
        let reader = BlockingEmbedder()
        let service = DecisionService(embedder: reader)
        service.CommitFamily(ProbeRegressionFamily(service.TextTag))
        using let server = HyperplaneServer(
            ServerLimits(1, 1),
            service,
            defaultRequestTimeout: TimeSpan.FromSeconds(10),
            timeProvider: clock
        )
        using let client = Client(server.Start())
        let active = Block(client, service)
        try {
            Assert.True(await TestWorker.Run(() -> reader.Started.Wait(3000)))
            clock.Next()
            let queued = client.DeleteAsync("families/probe")
            let deadline = await TestWorker.Run(() -> clock.Next())
            using let rejected = await client.GetAsync("health")
            Busy(rejected, "server_busy")
            deadline.Fire()
            using let expired = await queued
            Assert.Equal(504, int32(expired.StatusCode))
            Assert.Equal("deadline_exceeded", Code(expired))
            Assert.False(reader.Completed.IsSet)
            let replacement = client.GetAsync("health")
            await TestWorker.Run(() -> clock.Next())
            reader.Resume.Set()
            using let first = await active
            using let last = await replacement
            Assert.Equal(200, int32(first.StatusCode))
            Assert.Equal(200, int32(last.StatusCode))
            Assert.NotNull(service.Family("probe"))
        } finally {
            reader.Resume.Set()
        }
    }

    @Fact
    public async func NoQueueRejectsBeforeReadingAnIncompleteBody() {
        let clock = AdmissionClock()
        using let server = HyperplaneServer(
            ServerLimits(1, 0),
            DecisionService(),
            defaultRequestTimeout: TimeSpan.FromSeconds(10),
            timeProvider: clock
        )
        let port = server.Start()
        let bytes = Encoding.UTF8.GetBytes(
            "POST /indexes HTTP/1.1\r\nHost: 127.0.0.1:$port\r\nContent-Length: 100\r\n\r\n{"
        )
        using let active = TcpClient()
        await active.ConnectAsync("127.0.0.1", port)
        await active.GetStream().WriteAsync(bytes, 0, bytes.Length)
        await TestWorker.Run(() -> clock.Next())
        using let excess = TcpClient()
        await excess.ConnectAsync("127.0.0.1", port)
        await excess.GetStream().WriteAsync(bytes, 0, bytes.Length)
        using let reader = StreamReader(excess.GetStream(), Encoding.UTF8)
        let status = await reader.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(3))
        Assert.Contains("503", status)
    }

    @Fact
    public async func StopCancelsActiveAndQueuedWorkAndWaitAllowsFreshAdmission() {
        let clock = AdmissionClock()
        let reader = BlockingEmbedder()
        let service = DecisionService(embedder: reader)
        service.CommitFamily(ProbeRegressionFamily(service.TextTag))
        using let server = HyperplaneServer(
            ServerLimits(1, 1),
            service,
            defaultRequestTimeout: TimeSpan.FromSeconds(10),
            timeProvider: clock
        )
        using let client = Client(server.Start())
        let active = Block(client, service)
        try {
            Assert.True(await TestWorker.Run(() -> reader.Started.Wait(3000)))
            clock.Next()
            let queued = client.DeleteAsync("families/probe")
            await TestWorker.Run(() -> clock.Next())
            server.Stop()
            server.Stop()
            await TestWorker.Run(() -> server.Wait()).WaitAsync(TimeSpan.FromSeconds(5))
            Assert.True(reader.Completed.IsSet)
            Assert.NotNull(service.Family("probe"))
            for request in[]Task[HttpResponseMessage]{active, queued} {
                try {
                    using let response = await request
                } catch (HttpRequestException) { } catch (OperationCanceledException) { }
            }
            using let next = Client(server.Start())
            using let health = await next.GetAsync("health")
            Assert.Equal(200, int32(health.StatusCode))
        } finally {
            reader.Resume.Set()
        }
    }

    @Fact
    public async func FitsShareOneSlotAndReleaseOnDeadlineAndContractError() {
        let clock = AdmissionClock()
        let reader = BlockingEmbedder()
        let service = DecisionService(embedder: reader)
        using let server = HyperplaneServer(
            ServerLimits(2, 0, 1, 1),
            service,
            defaultRequestTimeout: TimeSpan.FromSeconds(10),
            timeProvider: clock
        )
        using let client = Client(server.Start())
        let body = Js.Parse(
            `{"objective":"regress","target":"value","alphas":[1],"cv":{"folds":2,"repeats":1},"examples":[]}`
        )!!
        for i in 0 ... 30 {
            Js.Add(body["examples"]!!.AsArray(), Js.Parse("{\"state\":\"block\",\"value\":$i}"))
        }
        let fitting = client.PutAsync("families/train", Content(Js.Write(body)))
        try {
            Assert.True(await TestWorker.Run(() -> reader.Started.Wait(3000)))
            let deadline = clock.Next()
            using let rejected = await client.PutAsync("calibrations/train", Content("{}"))
            Busy(rejected, "fit_busy")
            using let health = await client.GetAsync("health")
            Assert.Equal(200, int32(health.StatusCode))
            deadline.Fire()
            using let expired = await fitting
            Assert.Equal(504, int32(expired.StatusCode))
            Assert.Null(service.Family("train"))
            for i in 0 ... 2 {
                using let validation = await client.PutAsync("calibrations/train", Content("{}"))
                Assert.Equal("calibration_fields", Code(validation))
            }
        } finally {
            reader.Resume.Set()
        }
    }

    @Fact
    public async func StreamSlotCoversDeferredRowsAndIsReturnedAfterFailureAndSuccess() {
        let service = DecisionService(embedder: DeterministicEmbedder(2))
        let family = ProbeRegressionFamily(service.TextTag)
        family.BlockAfter = 1
        family.Resume.Reset()
        service.CommitFamily(family)
        let handle = service.RegisterIndex(Js.Parse(`[[1,0],[0,1]]`), Js.Parse(`["a","b"]`))
        using let server = HyperplaneServer(ServerLimits(2, 0, 1, 1), service)
        using let client = Client(server.Start())
        let path = "index-apply/$handle"
        let body = `{"type":"index_apply","family":"probe","batch_size":1}`
        let first = client.PostAsync(path, Content(body))
        try {
            Assert.True(await TestWorker.Run(() -> family.Blocked.Wait(3000)))
            using let rejected = await client.PostAsync(path, Content(body))
            Busy(rejected, "stream_busy")
            Assert.Equal(1, family.Calls)
            family.Resume.Set()
            using let ok = await first
            Assert.Equal(200, int32(ok.StatusCode))
            using let invalid = await client.PostAsync(path, Content("{}"))
            Assert.Equal("question_type", Code(invalid))
            using let next = await client.PostAsync(path, Content(body))
            Assert.Equal(200, int32(next.StatusCode))
            Assert.Equal(4, family.Calls)
        } finally {
            family.Resume.Set()
        }
    }

    private func Client(port int32) HttpClient {
        let client = HttpClient()
        client.BaseAddress = Uri("http://127.0.0.1:$port/")
        client.Timeout = TimeSpan.FromSeconds(5)
        return client
    }

    private func Content(text string) StringContent -> StringContent(text, Encoding.UTF8, "application/json")

    private func Block(client HttpClient, service DecisionService) Task[HttpResponseMessage] {
        let body = Js.Parse(`{"state":"block","questions":{"q":{"type":"score","family":"probe"}}}`)!!
        body["model"] = service.Profile.Id
        return client.PostAsync("api/alpha/decisions", Content(Js.Write(body)))
    }

    private func Busy(response HttpResponseMessage, code string) {
        Assert.Equal(503, int32(response.StatusCode))
        Assert.Equal("1", response.Headers.RetryAfter!!.ToString())
        Assert.Equal(code, Code(response))
    }

    private func Code(response HttpResponseMessage) string? {
        let body = response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        return Js.Str(Js.Parse(body)!!["error"]!!["code"])
    }
}
