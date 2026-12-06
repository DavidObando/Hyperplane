# venn-1 reader parity experiment

Measured 2026-11-26 on Ubuntu 26.04, x86-64, Intel Core i7-13800H CPU for **both** readers:

| Item | Pin / configuration |
| --- | --- |
| Reference | `google/embeddinggemma-2` revision `f9972ac22e696a105c482202646979e33e4b5a1e`; `model.safetensors` SHA-256 `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79` |
| GGUF | `ggml-org/embeddinggemma-2-GGUF` revision `6ea3e3a309d12a4779cfda98b8c19800d2d5da71`, `embeddinggemma-2-BF16.gguf`, SHA-256 `68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216`; BF16, not low-bit quantized |
| Head | `markrussinovich/venn-1` revision `e618a6919e5a15c6ced46c9874424363c2955283`; weights SHA-256 `03c62c7fbc5f5d6b49e171084c9b64291a1201b4cf967b5abbc9ebcfa3137aa9`, config SHA-256 `bc0a852fd28ff2112e32be26e40b7f5ce1b2429feb2a8c992ac81fe8e16024f1` |
| Reference execution | Python 3.14.4, PyTorch 2.15.0+cpu, SentenceTransformers 6.3.0, Transformers 5.24.1, tokenizers 0.23.3, torchvision 0.29.2+cpu, NumPy 2.5.5; float32 model, batch size 1, `OMP_NUM_THREADS=4`, vision/audio disabled |
| GGUF execution (measured) | Hyperplane.Cider and Cider.Native 0.1.33, bundled llama.cpp b12110, `LlamaDeviceOptions.Cpu()`, `assertVenn1: true`, auto pooling resolved to mean, 2048 context and batch, truncation enabled; .NET 10.0.15 / SDK 10.0.404 |
| GGUF execution (current runner) | Cider.Native 0.1.52, bundled llama.cpp b12977, `LlamaDeviceOptions.ExplicitCpu()` by default; the other reader settings remain the same |
| Prompt | SentenceTransformers `Classification`; Cider prefix exactly `task: classification \| query: ` |

`cases.json` (SHA-256 `81a4ef5cb448d84a2e97522a3b23cfa199bd55dc70fa1edb1b24596d0c71b2dc`)
contains all 33 text inputs: four questions, nine options and 20 states. Both readers encode every input
independently; their output vectors are L2-normalized. Each cosine compares the two vectors for the *same* text.
For each question, each reader supplies its own question, option and state vectors to the **same loaded head**.
The decision is the first maximum among the option logits followed by `none`, with no additional threshold;
agreement means the same option index or both `none`. Choice temperature is positive and does not change argmax.

| Measure | Result |
| --- | ---: |
| Same-text cosine, mean / min / max (33 texts) | 0.99999315 / 0.99998153 / 0.99999850 |
| Head decision agreement | 20 / 20 (100%) |
| `none` decisions, GGUF / reference | 0 / 0 |

These are observations on a small, hand-authored set, **not** accuracy, calibration, statistical guarantees or
evidence of parity at a threshold. Neither abstention nor boundary behavior is exercised here. Results do not
establish parity for other GGUF conversions, low-bit quantization, devices, kernels, longer inputs or task data.
The PyTorch run uses float32, not Venn's optional BF16/float16-cache production path. The current runner uses
different Cider and llama.cpp versions from the measured run, so a reproduction may produce different results.
`assertVenn1` is an assertion by the caller, not proof of reader equivalence.

## Reproduce

Requires .NET 10, Python, the listed packages and access to the public Apache-2.0 models. Install compatible CPU
PyTorch/torchvision builds and `sentence-transformers`, `transformers`, `huggingface_hub`, `numpy` and
`safetensors` in an isolated Python environment. Pin the versions above to reproduce this run. From the repository
root, download the pinned snapshots to an untracked local directory (weights are not included in this repository):

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("google/embeddinggemma-2", revision="f9972ac22e696a105c482202646979e33e4b5a1e",
                  local_dir="models/reference", allow_patterns=["*.json", "*.model", "*.safetensors", "*.jinja"])
snapshot_download("ggml-org/embeddinggemma-2-GGUF", revision="6ea3e3a309d12a4779cfda98b8c19800d2d5da71",
                  local_dir="models/gguf", allow_patterns=["embeddinggemma-2-BF16.gguf"])
snapshot_download("markrussinovich/venn-1", revision="e618a6919e5a15c6ced46c9874424363c2955283",
                  local_dir="models/head", allow_patterns=["assets/config.json", "assets/manifest.json", "assets/universal.safetensors"])
PY
sha256sum models/reference/model.safetensors models/gguf/embeddinggemma-2-BF16.gguf
OMP_NUM_THREADS=4 python bench/ReaderParity/reference.py models/reference models/reference-vectors.json
dotnet run --project bench/ReaderParity/ReaderParity.csproj -- \
  models/gguf/embeddinggemma-2-BF16.gguf models/head/assets \
  bench/ReaderParity/cases.json models/reference-vectors.json
```

Compare the two model hashes against the table. The runner checks the pinned head hashes and its manifest.
Its output also reports the loaded GGUF hash, resolved pooling and device. An optional fifth argument selects
the device: omit it or pass `cpu` for explicit CPU execution, or pass a Cider GPU device name such as `Vulkan1`
or a backend name such as `vulkan`. Device names are machine-specific; an unavailable GPU is an error, not a
CPU fallback. The GGUF argument must be a local file path, not an Ollama model name.
To run the separate Vulkan example:
`dotnet run --project bench/ReaderParity/DeviceExample/DeviceExample.gsproj -- /absolute/path/to/model.gguf`.
Device names are machine-specific; edit the example if needed.
