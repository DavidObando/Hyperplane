package Hyperplane.Server

import Cider.Native
import Hyperplane
import Hyperplane.Cider
import System
import System.Collections.Generic
import System.IO
import System.Net.Http
import System.Text
import System.Text.Json.Nodes

// Parsed command line. `Command` is serve, quickstart or download-head.
public class ServerOptions {
    public var Command string = "serve"
    public var Host string = "127.0.0.1"
    public var Port int32 = 8000
    public var RequestTimeoutMs int32 = 0
    public var Limits ServerLimits = ServerLimits()
    public let AllowedHosts List[string] = List[string]()
    public var Home string? = nil
    public var HeadDir string? = nil
    public var DownloadHead bool = false
    public var Heuristic bool = false
    public var Reader string = "none"
    public var Gguf string? = nil
    public var NativeLibrary string? = nil
    public var Device string? = nil
    public var AssertVenn1 bool = false
    public var Dimensions int32 = 64
    public var SelfTest bool = false
    public var ShowHelp bool = false

    internal func ValidateReader() {
        if Reader != "cider" {
            if Reader != "none" && Reader != "deterministic" {
                throw ArgumentException("--reader must be none, deterministic or cider")
            }
            if Gguf != nil || NativeLibrary != nil || Device != nil || AssertVenn1 {
                throw ArgumentException("--gguf, --native-library, --device and --assert-venn1 require --reader cider")
            }
            return
        }
        if Command != "serve" || SelfTest {
            throw ArgumentException("--reader cider applies only to serve")
        }
        if Gguf == nil || !Path.IsPathFullyQualified(Gguf!!) {
            throw ArgumentException("--reader cider requires --gguf /absolute/path/to/model.gguf")
        }
        if let library = NativeLibrary && !Path.IsPathFullyQualified(library) {
            throw ArgumentException("--native-library requires an absolute path to libllama")
        }
        if let device = Device && String.IsNullOrWhiteSpace(device) {
            throw ArgumentException("--device requires cpu or a GPU device name")
        }
        if (HeadDir != nil || DownloadHead) && (!AssertVenn1 || Heuristic) {
            throw ArgumentException("Using a venn-1 head with Cider requires --assert-venn1 and no --heuristic")
        }
    }

    shared {
        private func Limit(name string, text string, minimum int32) int32 {
            if Int32.TryParse(text, out let n) && n >= minimum {
                return n
            }
            throw ArgumentException("$name must be an integer >= $minimum")
        }

        public func Parse(args[]string) ServerOptions {
            let o = ServerOptions()
            var requests = o.Limits.MaxRequests
            var pending = o.Limits.MaxPending
            var fits = o.Limits.MaxFits
            var streams = o.Limits.MaxStreams
            var dimensionsSet = false
            var i = 0
            if args.Length > 0 && !args[0].StartsWith("-") {
                o.Command = args[0]
                i = 1
                if o.Command != "serve" && o.Command != "quickstart" && o.Command != "download-head" {
                    throw ArgumentException("Unknown command '${o.Command}'. Run with --help.")
                }
            }
            let value = (name string) -> {
                i += 1
                if i >= args.Length {
                    throw ArgumentException("$name needs a value")
                }
                return args[i]
            }
            while i < args.Length {
                let a = args[i]
                switch a {
                    case "--host" {
                        o.Host = value(a)
                    }
                    case "--port" {
                        let p = value(a)
                        if !Int32.TryParse(p, out let n) || n < 0 || n > 65535 {
                            throw ArgumentException("--port must be 0..65535")
                        }
                        o.Port = Int32.Parse(p)
                    }
                    case "--allowed-host" {
                        o.AllowedHosts.Add(value(a))
                    }
                    case "--max-requests" {
                        requests = Limit(a, value(a), 1)
                    }
                    case "--max-pending" {
                        pending = Limit(a, value(a), 0)
                    }
                    case "--max-fits" {
                        fits = Limit(a, value(a), 1)
                    }
                    case "--max-streams" {
                        streams = Limit(a, value(a), 1)
                    }
                    case "--request-timeout-ms" {
                        let milliseconds = value(a)
                        if !Int32.TryParse(milliseconds, out let n) || n < 0 {
                            throw ArgumentException(
                                "--request-timeout-ms must be an integer in 0..2147483647 (0 disables the deadline)"
                            )
                        }
                        o.RequestTimeoutMs = Int32.Parse(milliseconds)
                    }
                    case "--home" {
                        o.Home = value(a)
                    }
                    case "--head-dir" {
                        o.HeadDir = value(a)
                    }
                    case "--download-head" {
                        o.DownloadHead = true
                    }
                    case "--heuristic" {
                        o.Heuristic = true
                    }
                    case "--reader" {
                        o.Reader = value(a)
                    }
                    case "--gguf" {
                        o.Gguf = value(a)
                    }
                    case "--native-library" {
                        o.NativeLibrary = value(a)
                    }
                    case "--device" {
                        o.Device = value(a)
                    }
                    case "--assert-venn1" {
                        o.AssertVenn1 = true
                    }
                    case "--dimensions" {
                        dimensionsSet = true
                        let d = value(a)
                        if !Int32.TryParse(d, out let n) || n < 2 || n > 8192 {
                            throw ArgumentException("--dimensions must be 2..8192")
                        }
                        o.Dimensions = Int32.Parse(d)
                    }
                    case "--self-test" {
                        o.SelfTest = true
                    }
                    case "--help", "-h" {
                        o.ShowHelp = true
                    }
                    default {
                        throw ArgumentException("Unknown option '$a'. Run with --help.")
                    }
                }
                i += 1
            }
            o.Limits = ServerLimits(requests, pending, fits, streams)
            if o.Reader == "cider" && dimensionsSet {
                throw ArgumentException("Cider determines dimensions from the model; omit --dimensions")
            }
            o.ValidateReader()
            return o
        }

        public func HelpText() string {
            return String.Join(
                "\n",
                []string{
                    "hyperplane-server — local vector decision model server",
                    "",
                    "Usage:",
                    "  hyperplane-server [serve] [options]   Serve the Decisions API and Venn-compatible routes",
                    "  hyperplane-server quickstart          Run an outcome-store example on authored vectors",
                    "  hyperplane-server download-head       Download and verify the venn-1 head",
                    "  hyperplane-server --self-test         Start on a free port, exercise every route, exit",
                    "",
                    "Options:",
                    "  --host <addr>          Listen address (default 127.0.0.1)",
                    "  --port <n>             Port (default 8000; 0 picks a free port)",
                    "  --request-timeout-ms <n> Per-request deadline in milliseconds (default 0: disabled)",
                    "  --max-requests <n>     Active HTTP requests (default 16)",
                    "  --max-pending <n>      Additional queued requests (default 32; 0 disables queuing)",
                    "  --max-fits <n>         Concurrent family and calibration fits (default 1)",
                    "  --max-streams <n>      Concurrent index-apply streams (default 4)",
                    "  --allowed-host <name>  Accept this Host header (repeatable; default loopback names)",
                    "  --home <dir>           Persist families and calibrations under <dir>/registry",
                    "  --head-dir <dir>       Load the venn-1 head from <dir> (default HYPERPLANE_HEAD_DIR,",
                    "                         then the download cache when present)",
                    "  --download-head        Download the venn-1 head to the cache before serving",
                    "  --heuristic            Use the uncalibrated cosine head instead of venn-1",
                    "  --reader <kind>        none (vectors only), deterministic (demo) or cider (local GGUF)",
                    "  --dimensions <n>       Deterministic reader dimensions (default 64)",
                    "  --gguf <file>          Absolute model path required by --reader cider",
                    "  --native-library <file> Absolute libllama path; deploy matching libraries together",
                    "  --device <name>        Cider: cpu (default) or an explicit GPU such as Metal0",
                    "  --assert-venn1         Cider: assert venn-1 compatibility; NOT proof of parity",
                    "  -h, --help             Show this help",
                    "",
                    ""
                }
            )
        }
    }
}

public shared class Launcher {
    // Builds the service the options describe.
    public func Service(o ServerOptions, log TextWriter) DecisionService ->
    Service(o, log, Environment.GetEnvironmentVariable("HYPERPLANE_HEAD_DIR"))

    public func Service(o ServerOptions, log TextWriter, envHeadDir string?) DecisionService {
        o.ValidateReader()
        if o.Reader == "deterministic" {
            let embedder = DeterministicEmbedder(o.Dimensions)
            log.WriteLine(
                "Reader: deterministic hash vectors (${embedder.Profile.Id}, ${o.Dimensions} dimensions); not semantic."
            )
            return DecisionService(HeadBundle.Heuristic(o.Dimensions), embedder, o.Home)
        }
        if o.Reader == "cider" {
            return CiderService(o, log, envHeadDir)
        }
        let head = LoadHead(o, log, envHeadDir)
        log.WriteLine("Reader: none; send venn-1 vectors (text states return reader_missing).")
        return DecisionService(head, nil, o.Home)
    }

    private func CiderService(o ServerOptions, log TextWriter, envHeadDir string?) DecisionService {
        let path = o.Gguf!!
        if !File.Exists(path) {
            throw FileNotFoundException("--gguf file not found: $path")
        }
        let name = o.Device ?? "cpu"
        let device = if name.Equals("cpu", StringComparison.OrdinalIgnoreCase) {
            LlamaDeviceOptions.ExplicitCpu()
        } else {
            LlamaDeviceOptions.ExplicitGpu(name)
        }
        if let library = o.NativeLibrary {
            if !File.Exists(library) {
                throw FileNotFoundException("--native-library file not found: $library")
            }
            device.NativeLibraryPath = library
        }
        let reader = CiderEmbedder.FromGguf(path, device: device, assertVenn1: o.AssertVenn1)
        try {
            log.WriteLine("Reader: Cider (${reader.Profile.Id}, ${reader.Profile.Dimensions} dimensions)")
            if o.AssertVenn1 {
                log.WriteLine("Warning: operator-asserted venn-1 profile; GGUF parity is not verified.")
                return DecisionService(LoadHead(o, log, envHeadDir), reader, o.Home)
            }
            log.WriteLine("Head: heuristic centered cosine (experimental Cider profile; uncalibrated).")
            return DecisionService(embedder: reader, home: o.Home)
        } catch {
            reader.Dispose()
            rethrow
        }
    }

    private func LoadHead(o ServerOptions, log TextWriter, envHeadDir string?) HeadBundle {
        var head HeadBundle
        if o.Heuristic {
            head = HeadBundle.Heuristic()
        } else {
            var dir = o.HeadDir
            if dir == nil || dir.Length == 0 {
                dir = envHeadDir
            }
            if dir != nil && dir.Length == 0 {
                dir = nil
            }
            if dir == nil {
                let cached = HeadDownloader.DefaultDirectory()
                if File.Exists(Path.Combine(cached, "manifest.json")) || o.DownloadHead {
                    dir = cached
                }
            }
            if o.DownloadHead {
                log.WriteLine("Downloading the venn-1 head to ${dir!!} ...")
                HeadDownloader.DownloadAsync(dir).GetAwaiter().GetResult()
            }
            head = if let d = dir {
                HeadBundle.Load(d)
            } else {
                HeadBundle.Heuristic()
            }
        }
        if head.IsHeuristic {
            log.WriteLine(
                "Head: heuristic centered cosine (uncalibrated). Use --download-head or --head-dir for venn-1."
            )
        } else {
            log.WriteLine("Head: venn-1 from ${head.Directory ?? "?"}")
        }
        return head
    }
}

func Main(args[]string) {
    var o ServerOptions
    try {
        o = ServerOptions.Parse(args)
    } catch (e ArgumentException) {
        Console.Error.WriteLine(e.Message)
        Environment.ExitCode = 1
        return
    }
    if o.ShowHelp {
        Console.Write(ServerOptions.HelpText())
        return
    }
    try {
        if o.Command == "quickstart" {
            Console.WriteLine(Js.Write(Quickstart.Run(), indented: true))
            return
        }
        if o.Command == "download-head" {
            let dir = o.HeadDir ?? HeadDownloader.DefaultDirectory()
            let path = HeadDownloader.DownloadAsync(dir).GetAwaiter().GetResult()
            Console.WriteLine("venn-1 head verified in $path")
            return
        }
        if o.SelfTest {
            Environment.ExitCode = SelfTest.Run(Console.Out)
            return
        }
        let service = Launcher.Service(o, Console.Error)
        using let ownedReader = service.Embedder as IDisposable
        let hosts = if o.AllowedHosts.Count > 0 {
            o.AllowedHosts.ToArray()
        } else {
            nil
        }
        using let server = HyperplaneServer(o.Limits, service, hosts, TimeSpan.FromMilliseconds(o.RequestTimeoutMs))
        let port = server.Start(o.Host, o.Port)
        Console.Error.WriteLine("hyperplane-server listening on http://${o.Host}:$port (profile ${service.Profile.Id})")
        Console.CancelKeyPress += (sender, e) -> {
            e.Cancel = true
            server.Stop()
        }
        server.Wait()
    } catch (e ContractError) {
        Console.Error.WriteLine("${e.Code}: ${e.Message}")
        Environment.ExitCode = 1
    } catch (e IOException) {
        Console.Error.WriteLine(e.Message)
        Environment.ExitCode = 1
    } catch (e InvalidDataException) {
        Console.Error.WriteLine(e.Message)
        Environment.ExitCode = 1
    } catch (e HttpRequestException) {
        Console.Error.WriteLine("Download failed: ${e.Message}")
        Environment.ExitCode = 1
    } catch (e Exception) when o.Reader == "cider" {
        Console.Error.WriteLine("Cider startup failed: ${e.GetBaseException().Message}")
        Console.Error.WriteLine("Check --gguf, --device and --native-library with matching llama.cpp dependencies.")
        Environment.ExitCode = 1
    }
}
