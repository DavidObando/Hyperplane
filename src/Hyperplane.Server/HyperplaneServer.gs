package Hyperplane.Server

import Hyperplane
import System
import System.Collections.Generic
import System.IO
import System.Net
import System.Text
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks

// An HTTP response from `HyperplaneServer.Handle`: a JSON or text body, or an NDJSON line stream.
public class ServerResponse {
    public let Status int32
    public let ContentType string
    public let Body string
    public let Lines IEnumerable[string]?

    public init(status int32, contentType string, body string, lines IEnumerable[string]? = nil) {
        Status = status
        ContentType = contentType
        Body = body
        Lines = lines
    }

    shared {
        public func Json(node JsonNode?, status int32 = 200) ServerResponse -> ServerResponse(
            status,
            "application/json",
            Js.Write(node)
        )

        public func Error(code string, message string, status int32) ServerResponse {
            let detail = JsonObject()
            detail["code"] = code
            detail["message"] = message
            let o = JsonObject()
            o["error"] = detail
            return Json(o, status)
        }

        public func Text(message string, status int32) ServerResponse -> ServerResponse(
            status,
            "text/plain; charset=utf-8",
            message
        )
    }
}

// Request headers the routes read. Names are matched case-insensitively.
public class ServerRequest {
    public let Method string
    public let Path string
    public let Body string
    public let Headers Dictionary[string, List[string]] = Dictionary[string, List[string]](
        StringComparer.OrdinalIgnoreCase
    )
    public var Scheme string = "http"

    public init(method string, path string, body string = "") {
        Method = method.ToUpperInvariant()
        Path = path
        Body = body
    }

    public func With(name string, value string) ServerRequest {
        if !Headers.ContainsKey(name) {
            Headers[name] = List[string]()
        }
        Headers[name].Add(value)
        return this
    }

    public func Header(name string) string? {
        if Headers.TryGetValue(name, out let values) {
            if values.Count > 0 {
                return values[0]
            }
        }
        return nil
    }

    public func HeaderCount(name string) int32 {
        if Headers.TryGetValue(name, out let values) {
            return values.Count
        }
        return 0
    }
}

// Venn-compatible local HTTP host for a `DecisionService`.
//
// Routes: POST /api/alpha/decisions, POST /decide-batch, PUT|DELETE /families/{name}, POST /indexes,
// DELETE /indexes/{handle}, POST /questions/{name}, POST /index-apply/{handle} (NDJSON), PUT|DELETE
// /calibrations/{family}, GET /health. Hosts default to loopback names and browser requests must be
// same-origin; this is not authentication for network deployments. The service snapshots its registries.
public class HyperplaneServer : IDisposable {
    public const MaxBodyBytes int64 = 8000000

    public let Service DecisionService
    public let DefaultRequestTimeout TimeSpan
    public let Limits ServerLimits
    private let timeProvider TimeProvider
    private let allowedHosts HashSet[string]
    private let lifecycleGate Object = Object()
    private var currentRun ServerRun? = nil

    public convenience init(
        service DecisionService,
        allowedHosts[]?string = nil,
        defaultRequestTimeout TimeSpan = default(TimeSpan),
        timeProvider TimeProvider? = nil
    ) {
        init(ServerLimits(), service, allowedHosts, defaultRequestTimeout, timeProvider)
    }

    public init(
        limits ServerLimits,
        service DecisionService,
        allowedHosts[]?string = nil,
        defaultRequestTimeout TimeSpan = default(TimeSpan),
        timeProvider TimeProvider? = nil
    ) {
        if (defaultRequestTimeout < TimeSpan.Zero && defaultRequestTimeout != Timeout.InfiniteTimeSpan) ||
            defaultRequestTimeout.TotalMilliseconds > float64(Int32.MaxValue) {
            throw ArgumentOutOfRangeException(
                "defaultRequestTimeout",
                "Use a positive timeout up to Int32.MaxValue milliseconds, or zero/infinite to disable"
            )
        }
        Service = service
        Limits = limits
        DefaultRequestTimeout = defaultRequestTimeout
        this.timeProvider = timeProvider ?? TimeProvider.System
        let hosts = allowedHosts ?? []string{"127.0.0.1", "localhost", "::1"}
        this.allowedHosts = HashSet[string](StringComparer.OrdinalIgnoreCase)
        for h in hosts {
            if h.Length == 0 || h.Contains('*') {
                throw ArgumentException("Provide explicit allowed hostnames, without wildcards")
            }
            this.allowedHosts.Add(h.Trim('[', ']').ToLowerInvariant())
        }
        if this.allowedHosts.Count == 0 {
            throw ArgumentException("Provide explicit allowed hostnames, without wildcards")
        }
    }

    // ---- Routing -------------------------------------------------------------------------------------------

    public func Handle(
        request ServerRequest,
        cancellationToken CancellationToken = default(CancellationToken)
    ) ServerResponse -> Dispatch(request, cancellationToken, nil)

    private func Dispatch(request ServerRequest, cancellationToken CancellationToken, slot RouteSlot?) ServerResponse {
        cancellationToken.ThrowIfCancellationRequested()
        if let rejected = Guard(request) {
            return rejected
        }
        try {
            return Route(request, cancellationToken, slot)
        } catch (e ContractError) {
            return ServerResponse.Error(e.Code, e.Message, e.Status)
        }
    }

    private func Route(request ServerRequest, cancellationToken CancellationToken, slot RouteSlot?) ServerResponse {
        let path = request.Path.Split('?')[0].TrimEnd('/')
        let parts = path.Split('/', StringSplitOptions.RemoveEmptyEntries)
        let method = request.Method
        if parts.Length == 1 && parts[0] == "health" {
            return Only(method, "GET") ?? Health()
        }
        if parts.Length == 3 && parts[0] == "api" && parts[1] == "alpha" && parts[2] == "decisions" {
            return Only(method, "POST") ?? Decisions(request, cancellationToken)
        }
        if parts.Length == 1 && parts[0] == "decide-batch" {
            return Only(method, "POST") ?? DecideBatch(request, cancellationToken)
        }
        if parts.Length == 1 && parts[0] == "indexes" {
            return Only(method, "POST") ?? RegisterIndex(request, cancellationToken)
        }
        if parts.Length == 2 {
            let name = Uri.UnescapeDataString(parts[1])
            switch parts[0] {
                case "families" {
                    if method == "PUT" {
                        slot?.AcquireFit()
                        let body = Body(request)
                        return ServerResponse.Json(Service.RegisterFamily(name, body, cancellationToken))
                    }
                    return Only(method, "DELETE") ?? Deleted(() -> Service.DeleteFamily(name, cancellationToken))
                }
                case "indexes" {
                    return Only(method, "DELETE") ??
                        Deleted(
                        () -> {
                            if !Service.DeleteIndex(name, cancellationToken) {
                                throw ContractError("index_handle", "Missing or stale index handle", 404)
                            }
                        }
                    )
                }
                case "questions" {
                    if let m = Only(method, "POST") {
                        return m
                    }
                    let question = StreamingQuestion(Body(request))
                    let o = JsonObject()
                    o["question_ref"] = Service.RegisterQuestion(question, cancellationToken)
                    return ServerResponse.Json(o)
                }
                case "index-apply" {
                    if let m = Only(method, "POST") {
                        return m
                    }
                    slot?.AcquireStream()
                    let question = StreamingQuestion(Body(request))
                    let lines = Service.StreamIndex(name, question, cancellationToken)
                    return ServerResponse(200, "application/x-ndjson", "", lines)
                }
                case "calibrations" {
                    if method == "PUT" {
                        slot?.AcquireFit()
                        return Calibrate(name, Body(request), cancellationToken)
                    }
                    if method == "GET" {
                        let report = Service.ScopedCalibrationReport(name, cancellationToken)
                        if report == nil {
                            throw ContractError("calibration_missing", "No compatible scoped calibration", 404)
                        }
                        return ServerResponse.Json(report)
                    }
                    if let m = Only(method, "DELETE") {
                        return m
                    }
                    let kind = Query(request.Path, "type") ?? "Choice"
                    return Deleted(() -> Service.DeleteCalibration(name, kind, cancellationToken))
                }
                default { }
            }
        }
        return ServerResponse.Error("not_found", "No route for ${request.Path}", 404)
    }

    private func Only(method string, allowed string) ServerResponse? {
        if method == allowed {
            return nil
        }
        return ServerResponse.Error("method_not_allowed", "Use $allowed", 405)
    }

    private func Deleted(action Action) ServerResponse {
        action()
        let o = JsonObject()
        o["deleted"] = true
        return ServerResponse.Json(o)
    }

    // ---- Route bodies --------------------------------------------------------------------------------------

    private func Health() ServerResponse {
        let o = JsonObject()
        o["status"] = "ok"
        o["profile"] = Service.Profile.Id
        o["revision"] = Service.Revision
        o["reader_loaded"] = Service.Embedder != nil
        o["reader"] = if Service.Embedder != nil {
            "ready"
        } else {
            "none"
        }
        o["head"] = if Service.Bundle.IsHeuristic {
            "heuristic"
        } else {
            "venn-1"
        }
        o["note"] = "Without a reader, send vectors; text states need a configured reader."
        return ServerResponse.Json(o)
    }

    private func Decisions(request ServerRequest, cancellationToken CancellationToken) ServerResponse {
        let body = Parse(request)
        let result = DecisionsApi.Decide(Service, body, cancellationToken)
        let returnVector = (
            request.Header("X-Hyperplane-Return-Vector") ?? request.Header("X-Venn-Return-Vector") ?? ""
        ).ToLowerInvariant()
        if returnVector != "1" && returnVector != "true" {
            for key in[]string{"hyperplane", "venn"} {
                if let meta = Js.Obj(Js.Get(result, key)) {
                    meta.Remove("vector")
                }
            }
        }
        return ServerResponse.Json(result)
    }

    private func DecideBatch(request ServerRequest, cancellationToken CancellationToken) ServerResponse {
        let contentType = (request.Header("Content-Type") ?? "").Split(';')[0].Trim()
        if contentType == "application/octet-stream" {
            throw ContractError("media_unsupported", "Hyperplane decides over tagged vector states; send JSON", 415)
        }
        guard let body = Js.Obj(Parse(request)) else {
            throw ContractError("outcome_request", "Provide states and questions")
        }
        let model = Js.Str(Js.Get(body, "model")) ?? Service.Profile.Id
        if model != Service.Profile.Id {
            throw ContractError("decision_model", "Use ${Service.Profile.Id}", 400)
        }
        var epsilon[]?float64 = nil
        if let e = Js.Get(body, "epsilon") {
            if let one = Js.Num(e) {
                epsilon = []float64{one}
            } else {
                epsilon = Js.Vector64(e)
                if epsilon == nil {
                    throw ContractError("outcome_request", "epsilon must be a number or a list of numbers")
                }
            }
        }
        let eps = epsilon
        return ServerResponse.Json(
            Service.DecideBatch(
                Js.Get(body, "states"),
                Js.Get(body, "questions"),
                eps,
                cancellationToken: cancellationToken
            )
        )
    }

    private func RegisterIndex(request ServerRequest, cancellationToken CancellationToken) ServerResponse {
        let body = Body(request)
        if !body.ContainsKey("vectors") || !body.ContainsKey("ids") {
            throw ContractError("index_fields", "Provide vectors and IDs")
        }
        let o = JsonObject()
        o["index_ref"] = Service.RegisterIndex(
            body["vectors"],
            body["ids"],
            Js.Get(body, "outcomes"),
            cancellationToken
        )
        return ServerResponse.Json(o)
    }

    private func Calibrate(family string, body JsonObject, cancellationToken CancellationToken) ServerResponse {
        if body.ContainsKey("question") {
            return ServerResponse.Json(Service.RegisterScopedCalibration(family, body, cancellationToken))
        }
        if !body.ContainsKey("logits") || !body.ContainsKey("targets") {
            throw ContractError("calibration_fields", "Provide logits and targets")
        }
        let kind = Js.Str(Js.Get(body, "type")) ?? "Choice"
        let o = JsonObject()
        o["temperature"] = Service.RegisterCalibration(family, body["logits"], body["targets"], kind, cancellationToken)
        o["active"] = Service.AllowUnboundCalibration
        o["warning"] = "Unbound legacy calibration; provide question and states for safe scoped calibration"
        return ServerResponse.Json(o)
    }

    private func StreamingQuestion(value JsonObject) JsonObject {
        let fallback = if value.ContainsKey("question_ref") {
            "index_apply"
        } else {
            ""
        }
        if (Js.Str(Js.Get(value, "type")) ?? fallback) != "index_apply" {
            throw ContractError("question_type", "Streaming routes take index_apply questions")
        }
        let q = Js.Clone(value)!!.AsObject()
        q["type"] = "IndexApply"
        return q
    }

    // ---- Parsing and guards --------------------------------------------------------------------------------

    private func Parse(request ServerRequest) JsonNode? {
        if int64(Encoding.UTF8.GetByteCount(request.Body)) > MaxBodyBytes {
            throw ContractError("request_size", "Request exceeds 8MB", 413)
        }
        try {
            return Js.Parse(request.Body)
        } catch (e System.Text.Json.JsonException) {
            throw ContractError("request_json", "Invalid JSON")
        }
    }

    private func Body(request ServerRequest) JsonObject {
        guard let o = Js.Obj(Parse(request)) else {
            throw ContractError("request_shape", "Body must be a JSON object")
        }
        return o
    }

    private func Query(path string, key string) string? {
        let q = path.IndexOf('?')
        if q < 0 {
            return nil
        }
        for pair in path.Substring(q + 1).Split('&') {
            let eq = pair.IndexOf('=')
            if eq > 0 && Uri.UnescapeDataString(pair.Substring(0, eq)) == key {
                return Uri.UnescapeDataString(pair.Substring(eq + 1))
            }
        }
        return nil
    }

    // Rejects unapproved Host headers (400) and foreign browser origins (403).
    private func Guard(request ServerRequest) ServerResponse? {
        if request.HeaderCount("Host") != 1 {
            return ServerResponse.Text("Invalid Host header", 400)
        }
        guard let own = Origin(request.Scheme + "://" + request.Header("Host")!!) else {
            return ServerResponse.Text("Invalid Host header", 400)
        }
        if !allowedHosts.Contains(own.Host) {
            return ServerResponse.Text("Invalid Host header", 400)
        }
        let origins = request.HeaderCount("Origin")
        if origins > 0 {
            let theirs = Origin(request.Header("Origin")!!)
            if origins != 1 || theirs == nil || theirs != own {
                return ServerResponse.Text("Invalid Origin header", 403)
            }
        }
        return nil
    }

    // Parses a bare `scheme://host[:port]` origin; nil when it has a path, credentials or control characters.
    private func Origin(value string) OriginParts? {
        for c in value {
            if Char.IsWhiteSpace(c) || int32(c) < 32 || int32(c) == 127 {
                return nil
            }
        }
        if value.EndsWith(":") {
            return nil
        }
        var parsed Uri? = nil
        try {
            parsed = Uri(value, UriKind.Absolute)
        } catch (e UriFormatException) {
            return nil
        }
        let uri = parsed
        if (uri.Scheme != "http" && uri.Scheme != "https") ||
            uri.UserInfo.Length > 0 ||
            uri.Query.Length > 0 ||
            uri.Fragment.Length > 0 {
            return nil
        }
        let authority = value.Substring(value.IndexOf("//") + 2)
        if authority.Contains('/') || authority.Length == 0 {
            return nil
        }
        return OriginParts(uri.Scheme, uri.Host.Trim('[', ']').ToLowerInvariant(), uri.Port)
    }

    // ---- HTTP listener -------------------------------------------------------------------------------------

    // Listens on http://host:port/ (port 0 picks a free loopback port); returns the bound port.
    public func Start(host string = "127.0.0.1", port int32 = 0) int32 {
        lock lifecycleGate {
            if currentRun != nil {
                throw InvalidOperationException("Server is already running")
            }
        }
        let bound = if host.Contains(':') {
            "[" + host + "]"
        } else {
            host
        }
        // A probed free port can be taken before we bind it; retry with a fresh one when the caller asked for any port.
        var attempt = 0
        while true {
            let chosen = if port == 0 {
                FreePort()
            } else {
                port
            }
            let l = HttpListener()
            l.Prefixes.Add("http://$bound:$chosen/")
            // HttpListener answers 404 itself for Host headers that match no prefix; the guard then checks the rest.
            if (host == "127.0.0.1" || host == "::1") && allowedHosts.Contains("localhost") {
                l.Prefixes.Add("http://localhost:$chosen/")
            }
            try {
                l.Start()
            } catch (e HttpListenerException) {
                l.Close()
                attempt += 1
                if port != 0 || attempt >= 10 {
                    rethrow
                }
                continue
            }
            let cts = CancellationTokenSource()
            let run = ServerRun(l, cts, Limits)
            lock lifecycleGate {
                if currentRun != nil {
                    cts.Dispose()
                    l.Close()
                    throw InvalidOperationException("Server is already running")
                }
                currentRun = run
                run.Loop = Task.Run(() -> AcceptLoop(run))
            }
            return chosen
        }
    }

    public func Stop() {
        var run ServerRun? = nil
        var activeListener HttpListener? = nil
        lock lifecycleGate {
            if let current = currentRun {
                run = current
                current.Stopping = true
                activeListener = current.Listener
                current.Listener = nil
            }
        }
        if let active = run {
            try {
                active.Cancellation.Cancel()
            } catch (ObjectDisposedException) { }
        }
        if let l = activeListener {
            try {
                l.Stop()
                l.Close()
            } catch (e Exception) { }
        }
    }

    public func Dispose() {
        Stop()
        Wait()
    }

    // Blocks until the listener stops and all in-flight requests finish.
    public func Wait() {
        var run ServerRun? = nil
        var activeLoop Task? = nil
        lock lifecycleGate {
            run = currentRun
            activeLoop = run?.Loop
        }
        guard let target = run else {
            return
        }
        if let t = activeLoop {
            t.Wait()
        }
        Task.WhenAll(target.InFlight).GetAwaiter().GetResult()
        var disposeCts CancellationTokenSource? = nil
        lock lifecycleGate {
            if target.Stopping && !target.Disposed {
                target.Disposed = true
                disposeCts = target.Cancellation
                if Object.ReferenceEquals(currentRun, target) {
                    currentRun = nil
                }
            }
        }
        if let cts = disposeCts {
            cts.Dispose()
            target.Requests.Dispose()
            target.Fits.Dispose()
            target.Streams.Dispose()
        }
    }

    private async func AcceptLoop(run ServerRun) {
        let l = run.OriginalListener
        let token = run.Cancellation.Token
        while !token.IsCancellationRequested && l.IsListening {
            try {
                let ctx = await l.GetContextAsync().ConfigureAwait(false)
                // Only this loop mutates the list. Never schedule a task or read the body
                // of excess work, and keep at most one rejection in progress.
                run.InFlight.RemoveAll(t -> t.IsCompleted)
                if run.InFlight.Count >= Limits.MaxRequests + Limits.MaxPending {
                    await Reject(ctx.Response, token).ConfigureAwait(false)
                } else {
                    run.InFlight.Add(Serve(ctx, run))
                }
            } catch (e HttpListenerException) {
                return
            } catch (e ObjectDisposedException) {
                return
            } catch (e InvalidOperationException) {
                return
            }
        }
    }

    private async func Reject(response HttpListenerResponse, stopping CancellationToken) {
        try {
            using let feedback = CancellationTokenSource.CreateLinkedTokenSource(stopping)
            feedback.CancelAfter(250)
            response.KeepAlive = false
            let error = ServerResponse.Error("server_busy", "Request queue full", 503)
            await Write(response, error, () -> { }, feedback.Token).ConfigureAwait(false)
            response.Close()
        } catch (e Exception) {
            try {
                response.Abort()
            } catch (ignored Exception) { }
        }
    }

    private async func Serve(ctx HttpListenerContext, run ServerRun) {
        let stopping = run.Cancellation.Token
        let response = ctx.Response
        let timeout = if DefaultRequestTimeout > TimeSpan.Zero {
            DefaultRequestTimeout
        } else {
            Timeout.InfiniteTimeSpan
        }
        using let deadline = CancellationTokenSource(timeout, timeProvider)
        using let requestCancellation = CancellationTokenSource.CreateLinkedTokenSource(stopping, deadline.Token)
        let slot = RouteSlot(run)
        var active = false
        var writing = false
        var streaming = false
        var aborted = false
        let markStarted Action = () -> {
            writing = true
        }
        try {
            await run.Requests.WaitAsync(requestCancellation.Token).ConfigureAwait(false)
            active = true
            // A completed wait must not run synchronous scoring on the accept loop.
            await Task.Yield()
            requestCancellation.Token.ThrowIfCancellationRequested()
            let req = ctx.Request
            var result ServerResponse
            if req.ContentLength64 > MaxBodyBytes {
                result = ServerResponse.Error("request_size", "Request exceeds 8MB", 413)
            } else {
                let body = if !req.HasEntityBody {
                    ""
                } else {
                    await ReadBody(req.InputStream, requestCancellation.Token).ConfigureAwait(false)
                }
                if let b = body {
                    let request = ServerRequest(req.HttpMethod, req.RawUrl ?? "/", b)
                    request.Scheme = req.Url!!.Scheme
                    for name in req.Headers.AllKeys {
                        if let n = name {
                            if let values = req.Headers.GetValues(n) {
                                for v in values {
                                    request.With(n, v)
                                }
                            }
                        }
                    }
                    if request.HeaderCount("Host") == 0 {
                        // HttpListener surfaces Host through the URL when the header collection omits it.
                        request.With("Host", req.Url!!.Authority)
                    }
                    result = Dispatch(request, requestCancellation.Token, slot)
                } else {
                    result = ServerResponse.Error("request_size", "Request exceeds 8MB", 413)
                }
            }
            streaming = result.Lines != nil
            await Write(response, result, markStarted, requestCancellation.Token).ConfigureAwait(false)
        } catch (e OperationCanceledException) {
            let expired = deadline.IsCancellationRequested && !stopping.IsCancellationRequested
            let error = if expired {
                ServerResponse.Error("deadline_exceeded", "Request deadline exceeded", 504)
            } else {
                ServerResponse.Error("request_canceled", "Request canceled", 408)
            }
            if writing && streaming {
                await StreamError(response, error).ConfigureAwait(false)
            }
            if expired && !writing {
                try {
                    await Write(response, error, markStarted).ConfigureAwait(false)
                } catch (inner Exception) {
                    aborted = true
                    try {
                        response.Abort()
                    } catch (ignored Exception) { }
                }
            } else {
                aborted = true
                try {
                    response.Abort()
                } catch (inner Exception) { }
            }
        } catch (e Exception) {
            requestCancellation.Cancel()
            Console.Error.WriteLine(e.ToString())
            if writing {
                if streaming {
                    // Managed HttpListener on Unix may emit a final chunk even on Abort.
                    // An explicit error record also makes that transport's failure observable.
                    await StreamError(
                        response,
                        ServerResponse.Error("internal_error", "Internal server error", 500)
                    ).ConfigureAwait(false)
                }
                aborted = true
                try {
                    response.Abort()
                } catch (ignored Exception) { }
            } else {
                try {
                    await Write(
                        response,
                        ServerResponse.Error("internal_error", "Internal server error", 500),
                        markStarted
                    ).ConfigureAwait(false)
                } catch (inner Exception) {
                    aborted = true
                    try {
                        response.Abort()
                    } catch (ignored Exception) { }
                }
            }
        } finally {
            if !aborted {
                try {
                    response.Close()
                } catch (e Exception) { }
            }
            slot.Dispose()
            if active {
                run.Requests.Release()
            }
        }
    }

    private async func StreamError(response HttpListenerResponse, error ServerResponse) {
        try {
            using let feedback = CancellationTokenSource(TimeSpan.FromMilliseconds(250))
            let bytes = Encoding.UTF8.GetBytes(error.Body + "\n")
            await WriteBytes(response.OutputStream, bytes, feedback.Token).ConfigureAwait(false)
            await response.OutputStream.FlushAsync(feedback.Token).WaitAsync(feedback.Token).ConfigureAwait(false)
        } catch (e Exception) { }
    }

    private async func WriteBytes(stream Stream, bytes[]byte, cancellationToken CancellationToken) {
        await stream
            .WriteAsync(bytes, 0, bytes.Length, cancellationToken)
            .WaitAsync(cancellationToken)
            .ConfigureAwait(false)
    }

    private async func ReadBody(stream Stream, cancellationToken CancellationToken) string? {
        using let buffer = MemoryStream()
        let chunk = System.Buffers.ArrayPool[byte].Shared.Rent(81920)
        var pendingRead Task[int32]? = nil
        try {
            while true {
                cancellationToken.ThrowIfCancellationRequested()
                let readTask = stream.ReadAsync(chunk, 0, chunk.Length, cancellationToken)
                pendingRead = readTask
                let n = await readTask.WaitAsync(cancellationToken).ConfigureAwait(false)
                pendingRead = nil
                if n <= 0 {
                    break
                }
                if buffer.Length + int64(n) > MaxBodyBytes {
                    return nil
                }
                buffer.Write(chunk, 0, n)
            }
            return Encoding.UTF8.GetString(buffer.GetBuffer(), 0, int32(buffer.Length))
        } finally {
            // Return the pooled buffer only after any abandoned ReadAsync completes.
            if let read = pendingRead && !read.IsCompleted {
                read.ContinueWith(
                    t -> {
                        let ignored = t.Exception
                        System.Buffers.ArrayPool[byte].Shared.Return(chunk)
                    },
                    CancellationToken.None,
                    TaskContinuationOptions.ExecuteSynchronously,
                    TaskScheduler.Default
                )
            } else {
                System.Buffers.ArrayPool[byte].Shared.Return(chunk)
            }
        }
    }

    private async func Write(
        response HttpListenerResponse,
        result ServerResponse,
        started Action,
        cancellationToken CancellationToken = default(CancellationToken)
    ) {
        cancellationToken.ThrowIfCancellationRequested()
        response.StatusCode = result.Status
        response.ContentType = result.ContentType
        response.Headers["X-Content-Type-Options"] = "nosniff"
        if result.Status == 503 {
            response.Headers["Retry-After"] = "1"
        }
        if let lines = result.Lines {
            response.SendChunked = true
            let output = response.OutputStream
            for line in lines {
                cancellationToken.ThrowIfCancellationRequested()
                let bytes = Encoding.UTF8.GetBytes(line)
                started()
                await WriteBytes(output, bytes, cancellationToken).ConfigureAwait(false)
                await output.FlushAsync(cancellationToken).WaitAsync(cancellationToken).ConfigureAwait(false)
            }
            return
        }
        response.SendChunked = false
        let payload = Encoding.UTF8.GetBytes(result.Body)
        response.ContentLength64 = int64(payload.Length)
        started()
        await WriteBytes(response.OutputStream, payload, cancellationToken).ConfigureAwait(false)
    }

    private func FreePort() int32 {
        let probe = System.Net.Sockets.TcpListener(IPAddress.Loopback, 0)
        probe.Start()
        let port = (probe.LocalEndpoint as IPEndPoint)!!.Port
        probe.Stop()
        return port
    }
}

public data class OriginParts(Scheme string, Host string, Port int32)

internal class ServerRun(listener HttpListener, cancellation CancellationTokenSource, limits ServerLimits) {
    public let OriginalListener HttpListener = listener
    public var Listener HttpListener? = listener
    public let Cancellation CancellationTokenSource = cancellation
    public let InFlight List[Task] = List[Task]()
    public let Requests SemaphoreSlim = SemaphoreSlim(limits.MaxRequests, limits.MaxRequests)
    public let Fits SemaphoreSlim = SemaphoreSlim(limits.MaxFits, limits.MaxFits)
    public let Streams SemaphoreSlim = SemaphoreSlim(limits.MaxStreams, limits.MaxStreams)
    public var Loop Task? = nil
    public var Stopping bool = false
    public var Disposed bool = false
}
