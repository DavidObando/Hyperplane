# Hyperplane.Cider

Optional reader adapter for [Hyperplane.NET](https://github.com/DavidObando/Hyperplane): `CiderEmbedder` turns any
[Cider.NET](https://github.com/DavidObando/Cider) `IEmbeddingBackend` — including Cider.Native's in-process llama.cpp
`LlamaEmbedder` over GGUF models — into a Hyperplane `IEmbedder`, so a `DecisionService` can answer questions over raw
text without a Python reader.

## Quick start (G#)

```gsharp
import Hyperplane
import Hyperplane.Cider

// Loads a GGUF file (or a local Ollama model name) in-process; the embedder owns and disposes the model.
using let reader = CiderEmbedder.FromGguf("/models/Qwen3-Embedding-0.6B-Q8_0.gguf")
let service = DecisionService(embedder: reader) // heuristic head sized to the reader's dimensions
Console.WriteLine(reader.Profile.Id)            // experimental:cider/qwen3-embedding-0.6b-q8_0/last
```

Any other backend works too: `CiderEmbedder(backend)` wraps an existing `IEmbeddingBackend` (for example a shared
`LlamaCppBackend`) without taking ownership unless `ownsBackend: true`.

## Profiles: honest by default

Vectors are only comparable within one profile. By default the profile is derived from Cider's `EmbeddingProvenance`
(discovered by embedding one probe text, or passed explicitly):

| Field | Value |
| --- | --- |
| `Id` | `experimental:cider/<model-slug>/<pooling>` (override with `profileId:`, which must start with `experimental:`) |
| `Reader` | the Cider model id (GGUF path or model name) |
| `Revision` | first 40 hex digits of the model's SHA-256 digest (SHA-256 of the digest when it is not hex) |
| `Dimensions` | the backend's embedding dimensions |
| `Prompt` | `promptName:`, else the `promptPrefix:`, else `none` |

Every batch is checked against the pinned provenance (model digest, pooling, dimensions) and every row against the
profile's dimensions (`ContractError` codes `reader_provenance`, `reader_rows`, `reader_dimensions`); rows are returned
L2-normalized.

### Asserting venn-1 (opt-in)

`assertVenn1: true` reports the pinned `venn-1` profile (google/embeddinggemma-2, 768 dimensions, `Classification`
prompt — prefix `task: classification | query: ` unless `promptPrefix:` is given) so the vectors can be scored by the
published venn-1 head and mixed with venn-1 vectors from other readers. Only opt in deliberately: GGUF / llama.cpp
embeddings (quantization, kernels, tokenizer and pooling differences) are **not bit-identical** to the PyTorch
sentence-transformers reader that defines venn-1, so decisions can drift near thresholds. The backend must produce
768-dimensional vectors.

## Native runtime

`FromGguf` uses Cider.Native, which needs libllama. The matching `Cider.Native.Runtime.<rid>` package is restored
automatically for supported RIDs (`linux-x64`, `linux-arm64`, `linux-musl-*`, `win-x64`, `win-arm64`, `osx-*`); see the
Cider.Native README to supply your own build (`CiderUseBundledLlamaRuntime=false`, `CIDER_LLAMA_LIB`).
