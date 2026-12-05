package Hyperplane

import System
import System.Threading
import System.Collections.Generic
import System.IO
import System.Net.Http
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks

// A verified head directory (`config.json`, `manifest.json`, `universal.safetensors`) plus its parsed config.
public class HeadBundle {
    public let Directory string?
    public let Head CosineAbstentionHead
    // Temperature applied to generic Choice/Score logits (venn-1 `choice_temperature`).
    public let ChoiceTemperature float64
    public let BaselineTemperature float64
    public let BaselineNoneLogit float64
    // True for the no-weights fallback (centered cosine plus a constant none logit).
    public let IsHeuristic bool
    private var verifiedHead CosineAbstentionHead? = nil
    private var verifiedConfigSha256 string? = nil
    private var verifiedWeightsSha256 string? = nil

    public init(
        directory string?,
        head CosineAbstentionHead,
        choiceTemperature float64,
        baselineTemperature float64,
        baselineNoneLogit float64,
        isHeuristic bool
    ) {
        if !(choiceTemperature > 0) || !Double.IsFinite(choiceTemperature) ||
            !(baselineTemperature > 0) ||
            !Double.IsFinite(baselineTemperature) || !Double.IsFinite(baselineNoneLogit) {
            throw ArgumentException("Head bundle temperatures must be finite and positive and none logit finite")
        }
        Directory = directory
        Head = head
        ChoiceTemperature = choiceTemperature
        BaselineTemperature = baselineTemperature
        BaselineNoneLogit = baselineNoneLogit
        IsHeuristic = isHeuristic
    }

    // Only the exact loaded head snapshot can inherit verified file provenance.
    internal func MatchesVerified(head CosineAbstentionHead) bool {
        guard let original = verifiedHead else {
            return false
        }
        if head.Dimensions != original.Dimensions || head.Hidden != original.Hidden || BitConverter.DoubleToInt64Bits(
            head.Temperature
        ) != BitConverter.DoubleToInt64Bits(original.Temperature) || BitConverter.DoubleToInt64Bits(
            head.NoneIntercept
        ) != BitConverter.DoubleToInt64Bits(original.NoneIntercept) || BitConverter.SingleToInt32Bits(
            head.B2
        ) != BitConverter.SingleToInt32Bits(original.B2) {
            return false
        }
        return EqualWeights(head.W1, original.W1) &&
            EqualWeights(head.B1, original.B1) &&
            EqualWeights(head.W2, original.W2)
    }

    private func EqualWeights(a[]float32, b[]float32) bool {
        if a.Length != b.Length {
            return false
        }
        for i in 0 ... a.Length {
            if BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i]) {
                return false
            }
        }
        return true
    }

    internal prop VerifiedConfigSha256 string? -> verifiedConfigSha256
    internal prop VerifiedWeightsSha256 string? -> verifiedWeightsSha256

    shared {
        public const BaselineTemperatureDefault float64 = 0.06702037537345655
        public const BaselineNoneLogitDefault float64 = 0.0754033085746606
        public const ChoiceTemperatureDefault float64 = 1.048267123796744

        // The no-weights fallback using venn-1's published baseline constants. Answers are not calibrated.
        public func Heuristic(dimensions int32 = 768) HeadBundle {
            let head = CosineAbstentionHead(BaselineTemperatureDefault, BaselineNoneLogitDefault, dimensions, 1)
            return HeadBundle(
                nil,
                head,
                ChoiceTemperatureDefault,
                BaselineTemperatureDefault,
                BaselineNoneLogitDefault,
                true
            )
        }

        // Checks every file named in `manifest.json` against its SHA-256. Throws when a file is missing,
        // outside the directory, or differs.
        public func Verify(directory string) {
            ReadVerified(directory)
        }

        private func ReadVerified(directory string) Dictionary[string, []byte] {
            let manifestPath = Path.Combine(directory, "manifest.json")
            if !File.Exists(manifestPath) {
                throw FileNotFoundException(
                    "No head found at $directory. Download it with `hyperplane-server --download-head` or HeadDownloader."
                )
            }
            guard let manifest = Js.Obj(JsonNode.Parse(File.ReadAllText(manifestPath))), let digests = Js.Obj(
                Js.Get(manifest, "sha256")
            ) else {
                throw InvalidDataException("Invalid head manifest")
            }
            let root = Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory))
            let artifacts = Dictionary[string, []byte]()
            for kv in digests {
                let candidate = Path.GetFullPath(Path.Combine(directory, kv.Key))
                if Path.GetDirectoryName(candidate) != root || !File.Exists(candidate) {
                    throw InvalidDataException("Invalid head artifact: ${kv.Key}")
                }
                let bytes = File.ReadAllBytes(candidate)
                if Hashing.Sha256Hex(bytes) != (Js.Str(kv.Value) ?? "") {
                    throw InvalidDataException("Invalid head artifact: ${kv.Key}")
                }
                artifacts[kv.Key] = bytes
            }
            return artifacts
        }

        // Loads a verified venn-1 head directory. The config must pin the venn-1 reader.
        public func Load(directory string) HeadBundle {
            let root = Path.GetFullPath(directory)
            let artifacts = ReadVerified(root)
            if !artifacts.ContainsKey("config.json") || !artifacts.ContainsKey("universal.safetensors") {
                throw InvalidDataException("Head manifest must verify config.json and universal.safetensors")
            }
            let configBytes = artifacts["config.json"]
            let weightsBytes = artifacts["universal.safetensors"]
            using let configReader = StreamReader(MemoryStream(configBytes))
            guard let config = Js.Obj(JsonNode.Parse(configReader.ReadToEnd())) else {
                throw InvalidDataException("Invalid head config")
            }
            let reader = Js.Obj(Js.Get(config, "reader"))
            if reader == nil || Js.Str(Js.Get(reader, "id")) != Venn1.ReaderId || Js.Str(
                Js.Get(reader, "revision")
            ) != Venn1.ReaderRevision
            || Js.Int(Js.Get(reader, "dimensions")) != Venn1.Dimensions {
                throw InvalidDataException("Venn heads require the pinned 768-dimensional reader")
            }
            guard let baseline = Js.Obj(Js.Get(config, "baseline")), let temperature = Js.Num(
                Js.Get(baseline, "temperature")
            ),
            let noneLogit = Js.Num(Js.Get(baseline, "none_logit")), let choice = Js.Num(
                Js.Get(config, "choice_temperature")
            ) else {
                throw InvalidDataException("Head config is missing baseline or choice_temperature")
            }
            if !(temperature > 0) || !Double.IsFinite(temperature) || !(choice > 0) || !Double.IsFinite(choice) ||
                !Double.IsFinite(noneLogit) {
                throw InvalidDataException("Head config temperatures must be finite and positive and none_logit finite")
            }
            let tensors = SafeTensors.Parse(weightsBytes)
            let head = CosineAbstentionHead.FromTensors(tensors)
            if head.Dimensions != Venn1.Dimensions {
                throw InvalidDataException("Head dimension does not match the venn-1 reader")
            }
            let bundle = HeadBundle(root, head, choice, temperature, noneLogit, false)
            bundle.verifiedHead = head.Clone()
            bundle.verifiedConfigSha256 = Hashing.Sha256Hex(configBytes)
            bundle.verifiedWeightsSha256 = Hashing.Sha256Hex(weightsBytes)
            return bundle
        }

        // Loads from `directory`, else `HYPERPLANE_HEAD_DIR`, else returns the heuristic head when allowed.
        public func Resolve(directory string? = nil, allowHeuristic bool = true) HeadBundle {
            let located = directory ?? Environment.GetEnvironmentVariable("HYPERPLANE_HEAD_DIR")
            if let d = located {
                if d.Length > 0 {
                    return Load(d)
                }
            }
            if allowHeuristic {
                return Heuristic()
            }
            throw FileNotFoundException("No head directory given. Set HYPERPLANE_HEAD_DIR or download the venn-1 head.")
        }
    }
}

// Downloads the published venn-1 head from Hugging Face into a directory and verifies it. Never runs implicitly.
public shared class HeadDownloader {
    public const Files string = "config.json,manifest.json,universal.safetensors"

    public func Url(
        file string,
        revision string = Venn1.HeadRevision,
        repository string = Venn1.HeadRepository
    ) string {
        return "https://huggingface.co/$repository/resolve/$revision/assets/$file"
    }

    public func DefaultDirectory() string {
        let home = Environment.GetEnvironmentVariable("HYPERPLANE_HOME")
        let root = if let h = home {
            h
        } else {
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache", "hyperplane")
        }
        return Path.Combine(root, "heads", "venn-1", Venn1.HeadRevision)
    }

    // Downloads (if needed) and verifies the pinned venn-1 head, returning its directory.
    public func DownloadAsync(
        directory string? = nil,
        client HttpClient? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[string] {
        return DownloadCore(directory ?? DefaultDirectory(), client, cancellationToken)
    }

    private async func DownloadCore(target string, client HttpClient?, cancellationToken CancellationToken) Task[
        string
    ] {
        System.IO.Directory.CreateDirectory(target)
        var owned HttpClient? = nil
        let http = if let c = client {
            c
        } else {
            let created = HttpClient()
            owned = created
            created
        }
        let staged = Dictionary[string, string]()
        let contents = Dictionary[string, []byte]()
        try {
            let files = Files.Split(',')
            for file in files {
                let path = Path.Combine(target, file)
                let pinned = PinnedDigest(file)
                if File.Exists(path) && pinned != nil && Hashing.Sha256File(path) == pinned {
                    contents[file] = await File.ReadAllBytesAsync(path, cancellationToken)
                    continue
                }
                let bytes = await http.GetByteArrayAsync(Url(file), cancellationToken)
                if let expected = pinned {
                    if Hashing.Sha256Hex(bytes) != expected {
                        throw InvalidDataException("Downloaded head file $file does not match the pinned SHA-256")
                    }
                }
                let tmp = path + "." + Guid.NewGuid().ToString("N") + ".part"
                staged[file] = tmp
                await File.WriteAllBytesAsync(tmp, bytes, cancellationToken)
                contents[file] = bytes
            }
            // Verify manifest.json against staged/existing bytes before replacing any live files.
            var manifestNode JsonObject? = nil
            var digests JsonObject? = nil
            try {
                manifestNode = Js.Obj(JsonNode.Parse(System.Text.Encoding.UTF8.GetString(contents["manifest.json"])))
                if let m = manifestNode {
                    digests = Js.Obj(Js.Get(m, "sha256"))
                }
            } catch (System.Text.Json.JsonException) {
                throw InvalidDataException("Invalid head manifest")
            } catch (ArgumentException) {
                throw InvalidDataException("Invalid head manifest")
            }
            guard let manifestDigests = digests else {
                throw InvalidDataException("Invalid head manifest")
            }
            if !manifestDigests.ContainsKey("config.json") || !manifestDigests.ContainsKey("universal.safetensors") {
                throw InvalidDataException("Head manifest must verify config.json and universal.safetensors")
            }
            for kv in manifestDigests {
                if !contents.TryGetValue(kv.Key, out let artifact) || Hashing.Sha256Hex(artifact) != (
                    Js.Str(kv.Value) ?? ""
                ) {
                    throw InvalidDataException("Downloaded head artifact '${kv.Key}' failed manifest verification")
                }
            }
            for kv in staged {
                File.Move(kv.Value, Path.Combine(target, kv.Key), true)
            }
            HeadBundle.Verify(target)
            return target
        } finally {
            for kv in staged {
                try {
                    if File.Exists(kv.Value) {
                        File.Delete(kv.Value)
                    }
                } catch (IOException) { } catch (UnauthorizedAccessException) { }
            }
            if let created = owned {
                created.Dispose()
            }
        }
    }

    private func PinnedDigest(file string) string? {
        if file == "config.json" {
            return Venn1.HeadConfigSha256
        }
        if file == "universal.safetensors" {
            return Venn1.HeadSha256
        }
        return nil
    }
}

// Post-hoc temperature scaling (Venn `fit_temperature`): minimize cross-entropy of logits / exp(clamp(log_t, -5, 5))
// by L-BFGS from log_t = 0.
public shared class TemperatureCalibration {
    public func Fit(
        logits[][]float64,
        targets[]int32,
        cancellationToken CancellationToken = default(CancellationToken)
    ) float64 {
        using let operation = OperationScope.Enter(cancellationToken)
        if logits.Length != targets.Length || logits.Length == 0 {
            throw ArgumentException("Temperature fitting needs one target per logit row")
        }
        for r in 0 ... logits.Length {
            OperationScope.Check()
            let row = logits[r]
            if targets[r] < 0 || targets[r] >= row.Length || !Double.IsFinite(row[targets[r]]) {
                throw ArgumentException("Temperature targets must name finite, unmasked logits")
            }
            for value in row {
                if Double.IsNaN(value) || Double.IsPositiveInfinity(value) {
                    throw ArgumentException("Logits must be finite or negative-infinity masks")
                }
            }
        }
        let x = [1]float64
        let opt = Lbfgs()
        opt.MaxIterations = 100
        opt.History = 100
        opt.ToleranceGrad = 1e-7
        opt.ToleranceChange = 1e-9
        opt.Minimize(
            x,
            (p, g) -> {
                let raw = p[0]
                let logT = Math.Clamp(raw, -5.0, 5.0)
                let t = Math.Exp(logT)
                var loss = 0.0
                var dLossDInvT = 0.0
                for r in 0 ... logits.Length {
                    OperationScope.Check()
                    let row = logits[r]
                    var m = Double.NegativeInfinity
                    for i in 0 ... row.Length {
                        let s = row[i] / t
                        if s > m {
                            m = s
                        }
                    }
                    var sumExp = 0.0
                    var weighted = 0.0
                    for i in 0 ... row.Length {
                        let e = Math.Exp(row[i] / t - m)
                        sumExp += e
                        if e > 0 {
                            weighted += e * row[i]
                        }
                    }
                    let lse = m + Math.Log(sumExp)
                    loss += lse - row[targets[r]] / t
                    let expected = weighted / sumExp
                    dLossDInvT += expected - row[targets[r]]
                }
                let n = float64(logits.Length)
                // d(1/t)/d(logT) = -1/t; the clamp has zero gradient outside [-5, 5].
                g[0] = if raw < -5.0 || raw > 5.0 {
                    0.0
                } else {
                    -dLossDInvT / t / n
                }
                return loss / n
            }
        )
        return Math.Exp(Math.Clamp(x[0], -5.0, 5.0))
    }
}
