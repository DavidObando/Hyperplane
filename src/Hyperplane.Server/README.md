# Hyperplane.Server

`hyperplane-server` is a local HTTP host for [Hyperplane](https://github.com/DavidObando/Hyperplane)
Vector Decision Models. It serves the Decisions API and Venn-compatible routes.

```sh
dotnet tool install --global Hyperplane.Server
hyperplane-server quickstart                                # outcome-store example; nothing is downloaded
hyperplane-server download-head                             # fetch and verify the venn-1 head
hyperplane-server --port 8000                               # vectors-only server on the venn-1 profile
hyperplane-server --reader deterministic --heuristic        # text states via the hash reader (demo only)
hyperplane-server --self-test                               # start on a free port, exercise every route
```

## Options

| Option | Meaning |
| --- | --- |
| `--host <addr>` | Listen address (default `127.0.0.1`). |
| `--port <n>` | Port (default `8000`; `0` picks a free port). |
| `--request-timeout-ms <n>` | Per-request timeout, integer `0..2147483647` milliseconds (default `0`: disabled). |
| `--allowed-host <name>` | Accept this `Host` header (repeatable; default loopback names). Wildcards are rejected. |
| `--home <dir>` | Persist families and calibrations under `<dir>/registry`. |
| `--head-dir <dir>` | Load the `venn-1` head from `<dir>` (else `HYPERPLANE_HEAD_DIR`, else the default cache when present). |
| `--download-head` | Download the `venn-1` head before serving. |
| `--heuristic` | Use the uncalibrated centered-cosine head. |
| `--reader none\|deterministic` | `none` accepts vectors only; `deterministic` hashes text (not semantic). |
| `--dimensions <n>` | Deterministic reader dimensions (default 64). |

The server has no semantic text reader of its own. Embed text with the pinned `venn-1` reader (or a
`Hyperplane.Cider` embedder in your own host) and send vectors.

## Routes

| Route | Purpose |
| --- | --- |
| `POST /api/alpha/decisions` | Decisions API (`choice`, `score`, `noul` plus Venn extensions). Vectors are omitted from metadata unless `X-Hyperplane-Return-Vector: 1`. |
| `POST /decide-batch` | Outcome-store decisions over historical cases. |
| `PUT` / `DELETE /families/{name}` | Train and register, or remove, a family. |
| `POST /indexes`, `DELETE /indexes/{handle}` | Register or drop a vector index. |
| `POST /questions/{name}` | Prepare a question; returns a `question_ref`. |
| `POST /index-apply/{handle}` | Stream a question over an index as NDJSON. |
| `PUT` / `GET` / `DELETE /calibrations/{family}` | Fit, inspect or remove a scoped Choice/IndexApply calibration. |
| `GET /health` | Profile, head and reader status. |

Errors are `{"error": {"code", "message"}}` with 4xx/5xx statuses. Bodies are capped at 8 MB.
Deleting a missing/stale index returns `404 / index_handle`, including the losing request of concurrent deletes.
Option answers expose `scorer_type` as `family` or `generic` (in Decisions API `hyperplane`/`venn`
metadata or each index-stream row). Set `require_family_scorer: true` on the question or question reference
to reject a generic fallback with `422 / scorer_unavailable` before streaming starts; see the
[library README](../Hyperplane/README.md#deciding) for details.

For calibration, send `question`, 200..10000 plural `states`, and integer `targets` in option order
(the final index is `none`). Choose `method: "temperature"`, `"platt"` or `"none"`; optionally provide
`target_accuracy` and independent `report_states` / `report_targets`. The response reports fitted parameters,
threshold/coverage when requested, and calibration criteria. See [DESIGN](../../docs/DESIGN.md#scoped-calibration)
for the complete calibration semantics and limitations. Legacy logits-only requests are retained but inactive
by default; the response explicitly reports this. GET returns the stored report for the current model binding;
each answer's `calibration_method` indicates whether its question and input also matched.

## Limits, concurrency and failures

Population shift and set membership accept at most 512 state rows, including index-backed states
(`413 / space_rows`); each shift population has that cap. Regression kernel ridge accepts at most
512 examples (`413 / family_examples`). CV folds are integers 2..20, repeats 1..10, and alpha grids
contain 1..32 finite positive values. Combined budgets and other limits are in the
[library README](../Hyperplane/README.md#families). Inline prepared scorers are capped at 1024 entries;
registered question handles are not evicted.

The server does not hold a global work lock around requests: embedding, fitting and scoring run outside
the service's registry lock. Family writes serialize with each other, but weight staging and question
rebinding do not block registry readers; only their final manifest/registry publication is atomic under the lock.
In-flight answers/streams retain their captured family generation. A slow reader serializes only reader calls.
Corrupt calibration files and bad family manifests are skipped and preserved, so healthy state can start.
Listener accepts and body/output I/O are awaited asynchronously; idle connections and incomplete bodies do
not occupy pool workers needed by HTTP completions or deadline timers. Cooperative scoring/training remains
synchronous CPU work.

Unexpected exceptions are logged to stderr with type, message and stack, without logging request bodies.
Failures before the response starts return a typed `500 / internal_error`. Started streams emit a best-effort
terminal `{"error":{"code":"internal_error","message":"Internal server error"}}` NDJSON record and call
`HttpListenerResponse.Abort()`, never a normal close. Clients must reject error records **and** broken
transports: managed HttpListener on Unix can send a final HTTP chunk even during `Abort`, so an aborted
transport is not reliably distinguishable from a clean close on that platform. A failed stream is not a
successful result set; do not silently accept the rows preceding an error.

`Handle(request, cancellationToken)` forwards cancellation through embedding, decisions, fitting and streaming.
HTTP request tokens are linked to server shutdown and canceled on detected body/output I/O failures.
Canceled started streams attempt a terminal `request_canceled` record and abort; normal cancellation is not
logged as an unexpected exception.

Set `--request-timeout-ms 30000` to bound HTTP requests to 30 seconds; the default `0` preserves unlimited
request duration. Embedded HTTP hosts can pass `defaultRequestTimeout: TimeSpan.FromSeconds(30)` to the
constructor and inspect `DefaultRequestTimeout` (zero or `Timeout.InfiniteTimeSpan` disables it).
Embedded hosts can optionally supply `timeProvider` (default `TimeProvider.System`) to control deadline
timers, including deterministic phase-driven tests without racing HTTP startup against a wall clock.
The timeout starts in the HTTP handler and covers body reads, cooperative embedding/training, writer-lock
waits, and stream enumeration/output. Before output starts it returns `504 / deadline_exceeded`; started
streams attempt a terminal `deadline_exceeded` error record and abort. Error-record writes are best effort
and bounded so an unresponsive client cannot delay abort indefinitely.
Cancellation before family publication leaves the previous family/manifest unchanged; a manifest switch
that already won the race completes its matching registry publication. Custom blocking adapters still
need to honor the token. Direct `Handle` callers supply their own cancellation/deadline token.

HttpListener exposes no client-disconnect token: an otherwise silent disconnect during synchronous CPU work
cannot be detected until the next I/O. Hosts needing immediate disconnect cancellation should supply their
transport's token through `Handle`. Detected body/output I/O failures cancel HTTP work.

Use only one live `DecisionService` per persistence `home`. Its writer lock serializes family commits,
deletion and generation cleanup. Independent services/stores sharing the directory do not share that lock
or refresh each other's registries; concurrent access through them is unsupported.

## Security

The server is for local use. It accepts only allowed `Host` headers and same-origin browser requests,
which prevents DNS-rebinding and cross-site calls, but it has no authentication. Do not expose it on a network.
