package Hyperplane.Tests

import Hyperplane
import Hyperplane.Cider
import Hyperplane.Server
import System
import System.IO
import System.Net.Http
import System.Text
import Xunit

@Collection("Cider environment")
public class ServerReaderTests {
    @Fact
    public func NativeConfigurationRequiresDeliberateLocalOptIn() {
        let path = Path.GetFullPath("does-not-exist.gguf")
        for args in[][]string{
            []string{"--reader", "unknown"},
            []string{"--gguf", path},
            []string{"--reader", "deterministic", "--native-library", path},
            []string{"--assert-venn1"},
            []string{"--device", "cpu"},
            []string{"--reader", "cider"},
            []string{"--reader", "cider", "--gguf", "model.gguf"},
            []string{"--reader", "cider", "--gguf", path, "--native-library", "libllama.so"},
            []string{"--reader", "cider", "--gguf", path, "--dimensions", "768"},
            []string{"--reader", "cider", "--gguf", path, "--head-dir", "head"},
            []string{"--reader", "cider", "--gguf", path, "--download-head"}
        } {
            Assert.Throws[ArgumentException](() -> ServerOptions.Parse(args))
        }
        let asserted = ServerOptions.Parse(
            []string{"--reader", "cider", "--gguf", path, "--assert-venn1", "--head-dir", "head"}
        )
        Assert.True(asserted.AssertVenn1)
        Assert.Throws[FileNotFoundException](() -> Launcher.Service(asserted, TextWriter.Null))
    }

    @Fact
    public func ManagedModesDoNotRequireALocalModelOrRuntime() {
        let vectors = Launcher.Service(ServerOptions.Parse([]string{"--heuristic"}), TextWriter.Null)
        Assert.Null(vectors.Embedder)
        let demo = Launcher.Service(
            ServerOptions.Parse([]string{"--reader", "deterministic", "--dimensions", "16"}),
            TextWriter.Null
        )
        Assert.Equal(16, demo.Embedder!!.Embed([]string{"demo"})[0].Length)
    }

    @GgufFact
    public async func NativeReaderServesTextWithoutClaimingVennParityOrLoadingAnAmbientHead() {
        let path = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_GGUF")!!
        let options = ServerOptions.Parse([]string{"--reader", "cider", "--device", "cpu", "--gguf", path})
        options.NativeLibrary = Environment.GetEnvironmentVariable("HYPERPLANE_TEST_NATIVE_LIBRARY")
        let service = Launcher.Service(options, TextWriter.Null, "missing-head")
        using let reader = Assert.IsType[CiderEmbedder](service.Embedder)
        Assert.Equal("cpu", reader.ReaderIdentity!!.Device)
        Assert.StartsWith("experimental:cider/", service.Profile.Id)
        Assert.True(service.Bundle.IsHeuristic)
        using let server = HyperplaneServer(options.Limits, service)
        let port = server.Start()
        using let client = HttpClient()
        let body = Js.Parse(
            `{"state":"An overdue invoice","questions":{"q":{"type":"noul","instructions":"Is it late?"}}}`
        )!!
        body["model"] = service.Profile.Id
        using let result = await client.PostAsync(
            "http://127.0.0.1:$port/api/alpha/decisions",
            StringContent(Js.Write(body), Encoding.UTF8, "application/json")
        )
        Assert.Equal(200, int32(result.StatusCode))
        let response = Js.Parse(await result.Content.ReadAsStringAsync())!!
        Assert.Equal(service.Profile.Id, Js.Str(response["model"]))
        Assert.NotNull(response["answers"]!!["q"])
        Assert.True(service.EmbedCount > 0L)
    }
}
