package Hyperplane.Bench

import System

// Command line for the benchmark harness. Every size has a default that keeps a full run near one minute.
public class BenchOptions {
    public var Dimensions int32 = 768
    public var Clusters int32 = 8
    public var References int32 = 2000
    public var Members int32 = 500
    public var Population int32 = 200
    public var Permutations int32 = 199
    public var Rows int32 = 1024
    public var Options int32 = 8
    public var Hidden int32 = 512
    public var FitRows int32 = 600
    public var FitClasses int32 = 4
    public var Folds int32 = 3
    public var Iterations int32 = 5
    public var FitIterations int32 = 2
    public var Warmup int32 = 1
    public var Seed int64 = 7
    public var Suites string = "geometric,head,family,family-decide"
    public var ShowHelp bool = false

    shared {
        public let Usage string = "Usage: dotnet run --project bench/Hyperplane.Bench -c Release -- [options]\n"
            + "  --suite LIST        Comma-separated suites: geometric, head, family, family-decide (default: all)\n"
            + "  --quick             Small sizes and few iterations (smoke run)\n"
            + "  --dims N            Vector dimensions (default 768)\n"
            + "  --clusters N        Synthetic clusters (default 8)\n"
            + "  --refs N            NearestReference index rows (default 2000)\n"
            + "  --members N         SetMembership reference members (default 500)\n"
            + "  --population N      Rows per PopulationShift population (default 200)\n"
            + "  --permutations N    PopulationShift permutations (default 199)\n"
            + "  --rows N            Head throughput / StreamIndex rows (default 1024)\n"
            + "  --options N         Choice options for the head (default 8)\n"
            + "  --hidden N          Abstention MLP width (default 512)\n"
            + "  --fit-rows N        Family fit examples (default 600)\n"
            + "  --fit-classes N     Linear family classes (default 4)\n"
            + "  --folds N           Family CV folds (default 3)\n"
            + "  --iterations N      Timed iterations per micro benchmark (default 5)\n"
            + "  --fit-iterations N  Timed iterations per family fit (default 2)\n"
            + "  --warmup N          Untimed warmup iterations (default 1)\n"
            + "  --seed N            Data seed (default 7)\n"

        public func Parse(args []string) BenchOptions {
            let o = BenchOptions()
            var i = 0
            let next = (name string) -> {
                i += 1
                if i >= args.Length {
                    throw ArgumentException("$name needs a value")
                }
                return args[i]
            }
            let number = (name string, minimum int32) -> {
                let text = next(name)
                if !Int32.TryParse(text, out let n) || n < minimum {
                    throw ArgumentException("$name needs an integer >= $minimum")
                }
                return n
            }
            while i < args.Length {
                let a = args[i]
                switch a {
                    case "--help", "-h" {
                        o.ShowHelp = true
                    }
                    case "--quick" {
                        o.References = 500
                        o.Members = 250
                        o.Population = 60
                        o.Rows = 512
                        o.FitRows = 200
                        o.Iterations = 3
                        o.FitIterations = 1
                        o.Warmup = 1
                    }
                    case "--suite" {
                        o.Suites = next(a)
                    }
                    case "--dims" {
                        o.Dimensions = number(a, 1)
                    }
                    case "--clusters" {
                        o.Clusters = number(a, 1)
                    }
                    case "--refs" {
                        o.References = number(a, 1)
                    }
                    case "--members" {
                        o.Members = number(a, 1)
                    }
                    case "--population" {
                        o.Population = number(a, 1)
                    }
                    case "--permutations" {
                        o.Permutations = number(a, 1)
                    }
                    case "--rows" {
                        o.Rows = number(a, 1)
                    }
                    case "--options" {
                        o.Options = number(a, 1)
                    }
                    case "--hidden" {
                        o.Hidden = number(a, 1)
                    }
                    case "--fit-rows" {
                        o.FitRows = number(a, 1)
                    }
                    case "--fit-classes" {
                        o.FitClasses = number(a, 1)
                    }
                    case "--folds" {
                        o.Folds = number(a, 1)
                    }
                    case "--iterations" {
                        o.Iterations = number(a, 1)
                    }
                    case "--fit-iterations" {
                        o.FitIterations = number(a, 1)
                    }
                    case "--warmup" {
                        o.Warmup = number(a, 0)
                    }
                    case "--seed" {
                        o.Seed = int64(number(a, 1))
                    }
                    default {
                        throw ArgumentException("Unknown option '$a'. Run with --help.")
                    }
                }
                i += 1
            }
            return o
        }
    }

    public func Runs(suite string) bool {
        for s in Suites.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries) {
            if s == suite || s == "all" {
                return true
            }
        }
        return false
    }
}

func Main(args []string) {
    var options BenchOptions
    try {
        options = BenchOptions.Parse(args)
    } catch (e ArgumentException) {
        Console.Error.WriteLine(e.Message)
        Environment.ExitCode = 2
        return
    }
    if options.ShowHelp {
        Console.Write(BenchOptions.Usage)
        return
    }
    Benchmarks.Run(options, Console.Out)
}
