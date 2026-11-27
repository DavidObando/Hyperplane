import Cider.Native
import Hyperplane.Cider
import System

let path = Environment.GetCommandLineArgs()[1]
let device = LlamaDeviceOptions.ExplicitGpu("Vulkan1")
using let reader = CiderEmbedder.FromGguf(path, device: device, assertVenn1: true)
let vectors = reader.Embed([]string{"A short example."})
Console.WriteLine("${reader.Profile.Id}: ${vectors.Length} vector(s), ${vectors[0].Length} dimensions")
