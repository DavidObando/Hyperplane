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
| `PUT` / `DELETE /calibrations/{family}` | Fit or remove a temperature calibration. |
| `GET /health` | Profile, head and reader status. |

Errors are `{"error": {"code", "message"}}` with 4xx statuses. Bodies are capped at 8 MB.

## Security

The server is for local use. It accepts only allowed `Host` headers and same-origin browser requests,
which prevents DNS-rebinding and cross-site calls, but it has no authentication. Do not expose it on a network.
