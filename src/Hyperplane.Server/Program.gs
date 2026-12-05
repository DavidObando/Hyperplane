package Hyperplane.Server

import Hyperplane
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
    public let AllowedHosts List[string] = List[string]()
    public var Home string? = nil
    public var HeadDir string? = nil
    public var DownloadHead bool = false
    public var Heuristic bool = false
    public var Reader string = "none"
    public var Dimensions int32 = 64
    public var SelfTest bool = false
    public var ShowHelp bool = false

    shared {
        public func Parse(args[]string) ServerOptions {
            let o = ServerOptions()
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
                        if o.Reader != "none" && o.Reader != "deterministic" {
                            throw ArgumentException("--reader must be none or deterministic")
                        }
                    }
                    case "--dimensions" {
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
                    "  --allowed-host <name>  Accept this Host header (repeatable; default loopback names)",
                    "  --home <dir>           Persist families and calibrations under <dir>/registry",
                    "  --head-dir <dir>       Load the venn-1 head from <dir> (default HYPERPLANE_HEAD_DIR,",
                    "                         then the download cache when present)",
                    "  --download-head        Download the venn-1 head to the cache before serving",
                    "  --heuristic            Use the uncalibrated cosine head instead of venn-1",
                    "  --reader <kind>        none (vectors only, venn-1 profile) or deterministic",
                    "                         (hash vectors under an experimental profile, for demos)",
                    "  --dimensions <n>       Deterministic reader dimensions (default 64)",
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
    ServiceWithHeadEnv(o, log, Environment.GetEnvironmentVariable("HYPERPLANE_HEAD_DIR"))

    internal func ServiceWithHeadEnv(o ServerOptions, log TextWriter, envHeadDir string?) DecisionService {
        if o.Reader == "deterministic" {
            let embedder = DeterministicEmbedder(o.Dimensions)
            log.WriteLine(
                "Reader: deterministic hash vectors (${embedder.Profile.Id}, ${o.Dimensions} dimensions); not semantic."
            )
            return DecisionService(HeadBundle.Heuristic(o.Dimensions), embedder, o.Home)
        }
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
        log.WriteLine("Reader: none; send venn-1 vectors (text states return reader_missing).")
        return DecisionService(head, nil, o.Home)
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
        let hosts = if o.AllowedHosts.Count > 0 {
            o.AllowedHosts.ToArray()
        } else {
            nil
        }
        using let server = HyperplaneServer(service, hosts, TimeSpan.FromMilliseconds(o.RequestTimeoutMs))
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
    }
}
