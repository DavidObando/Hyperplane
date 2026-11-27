import Cider
import Cider.Native
import Hyperplane.Cider
import System

let path = Environment.GetCommandLineArgs()[1]
let device = LlamaDeviceOptions.Gpu("Vulkan1", gpuLayers: -1, requireGpu: true)
device.Backend = "vulkan"
let options = EmbeddingOptions()
options.TruncateToContext = true
let backend = LlamaEmbedder(path, nCtx: 2048U, nBatch: 2048U, device: device)
using let reader = CiderEmbedder(backend, assertVenn1: true, options: options, ownsBackend: true)
let vectors = reader.Embed([]string{"A short example."})
Console.WriteLine("${reader.Profile.Id}: ${vectors.Length} vector(s), ${vectors[0].Length} dimensions")
