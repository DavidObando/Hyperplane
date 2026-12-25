# Dispatch: route a ticket and learn from its outcome

This .NET 10 app serves an [interactive routing lab](index.html) on loopback. The
[documentation site](https://davidobando.github.io/Hyperplane/docs/together/dispatch) walks through it.
Run from the repository root:

```sh
dotnet run --project samples/Dispatch -c Release
```

Open [127.0.0.1:5078](http://127.0.0.1:5078/). Set `-- --port 5080` for another port.
The default runs `DecisionService`, `HybridRouter`, Cider's `DecisionClient` and an outcome
store. It uses transparent keyword features, scripted fallback logits and a template instead
of weights. The page needs the running app; the documentation site has a
[browser-only illustration](https://davidobando.github.io/Hyperplane/docs/together/hybrid-routing).

1. Route **Duplicate charge**. The vector decision selects billing.
2. Choose **Mixed signals**. Billing and support tie below 80%, so the two options go to Cider.
3. Lower the threshold to 30% and rerun. The first tied label now wins without a fallback.
4. Restore 80%, route again and press **Yes**. Rerun to see the successful case ID.
5. Choose **Locked out**. This new state has no matching evidence.

## Local models

```sh
ollama pull qwen3:0.6b
dotnet run --project samples/Dispatch -c Release -p:DispatchNative=true -- --gguf qwen3:0.6b
```

The build flag references the matching Cider runtime package for the build host. An existing GGUF
path works instead of a tag. When providing your own matching native libraries, omit the flag and
set `CIDER_LLAMA_LIB` to the absolute library path. Keep the associated ggml files beside it.
The app does not start or call the Ollama server.

The C# sample explicitly references `Gsharp.Runtime.Channels` from the G# SDK because Cider
0.1.62's generation session depends on it. This dependency is implicit in G# projects.

In native mode `CiderEmbedder` reads the descriptions and tickets. Pass `--embedding-gguf /path/to/reader.gguf`
to use a separate embedding model; otherwise it borrows the decision backend. `LlamaSession` loads a
second copy of the generative model for grammar-constrained priority generation. Pick a small model first.
The fixed ticket ID and selected route are application data. The app does **not** perform a tool action.
Real model labels and confidence will vary. The proposed arguments need human or application validation.

## Repeatable check

```sh
dotnet run --project samples/Dispatch -c Release -- --check true
```

The check prints three traces and verifies fallback, single-use feedback and recall. You can also add
`--check true` after the native model argument. All examples share one single-user session, one
outstanding feedback ID and a bounded in-memory ledger. Restart to reset it. The four closest cases per
route are filtered to squared L2 below 0.005; a unique mean reward of at least 0.75 enables reuse.
These thresholds illustrate policy, not measured accuracy. The example does not retrain a model on
its own predictions. For labeled online fitting and policy evaluation see [Learning](../../docs/LEARNING.md).
