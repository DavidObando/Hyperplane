package Hyperplane

import System
import System.IO
import System.Security.Cryptography
import System.Text
import System.Text.Json.Nodes

// Incremental, length-framed canonical JSON keeps training material out of manifests and bounds memory by row size.
internal class FamilyTrainingDigest : IDisposable {
    private let digest IncrementalHash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256)

    public init() {
        Add(JsonValue.Create("hyperplane-family-training-v1"))
    }

    public func Add(value JsonNode?) {
        OperationScope.Check()
        let bytes = Encoding.UTF8.GetBytes(CanonicalJson.Serialize(value))
        let prefix = Encoding.ASCII.GetBytes(
            bytes.Length.ToString(System.Globalization.CultureInfo.InvariantCulture) + ":"
        )
        digest.AppendData(prefix)
        digest.AppendData(bytes)
    }

    public func Finish() string {
        return Convert.ToHexString(digest.GetHashAndReset()).ToLowerInvariant()
    }

    public func Dispose() {
        digest.Dispose()
    }
}

internal shared class FamilyIdentity {
    public func IsSha256(value string) bool {
        if value.Length != 64 {
            return false
        }
        for ch in value {
            if !((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f')) {
                return false
            }
        }
        return true
    }

    public func Float64Sha(values[]float64) string {
        let bytes = Hashing.Float64Bytes(values)
        if !BitConverter.IsLittleEndian {
            for i in 0 ... values.Length {
                Array.Reverse(bytes, i * 8, 8)
            }
        }
        return Hashing.Sha256Hex(bytes)
    }

    public func Float32Sha(values[]float32) string {
        return Float32RowsSha([][]float32{values})
    }

    public func Float32RowsSha(values[][]float32) string {
        let bytes = Hashing.Float32Bytes(values)
        if !BitConverter.IsLittleEndian {
            for i in 0 ... bytes.Length / 4 {
                Array.Reverse(bytes, i * 4, 4)
            }
        }
        return Hashing.Sha256Hex(bytes)
    }

    public func GenericHead(head CosineAbstentionHead) string {
        let content = JsonObject()
        content["format"] = "hyperplane-generic-head-v1"
        content["dimensions"] = head.Dimensions
        content["hidden"] = head.Hidden
        content["temperature"] = head.Temperature
        content["none_intercept"] = head.NoneIntercept
        content["w1"] = Float32Sha(head.W1)
        content["b1"] = Float32Sha(head.B1)
        content["w2"] = Float32Sha(head.W2)
        content["b2"] = head.B2
        return Hashing.Sha256Hex(CanonicalJson.Serialize(content))
    }

    public func AddProvenance(manifest JsonObject, family IFamily) {
        manifest["identity"] = family.Identity
        manifest["training_sha256"] = Js.Clone(family.Report["training_sha256"])
        manifest["split_hashes"] = Js.Clone(family.Report["split_hashes"])
    }

    public func RequireVerifiedProvenance(family IFamily, verifiedIdentity string?) {
        if Js.IsNull(family.Report["training_sha256"]) && Js.IsNull(family.Report["split_hashes"]) {
            return
        }
        if verifiedIdentity == nil || verifiedIdentity != family.Identity || !HasProvenance(family.Report) {
            throw InvalidOperationException(
                "Family training provenance no longer matches its parameters; refit or remove training_sha256 and split_hashes before saving"
            )
        }
    }

    public func UnverifiedReport(report JsonObject) JsonObject {
        let result = report.DeepClone().AsObject()
        result.Remove("training_sha256")
        result.Remove("split_hashes")
        return result
    }

    public func CopyProvenance(source JsonObject, target JsonObject) {
        target["training_sha256"] = Js.Clone(source["training_sha256"])
        target["split_hashes"] = Js.Clone(source["split_hashes"])
    }

    public func HasProvenance(report JsonObject) bool {
        guard let training = Js.Str(report["training_sha256"]), let splits = Js.Obj(report["split_hashes"]) else {
            return false
        }
        if !IsSha256(training) {
            return false
        }
        for key in[]string{"train", "selection", "report"} {
            guard let digest = Js.Str(splits[key]) else {
                return false
            }
            if !IsSha256(digest) {
                return false
            }
        }
        return true
    }

    public func Verify(manifest JsonObject, family IFamily) {
        if manifest.ContainsKey("identity") {
            guard let expected = Js.Str(manifest["identity"]) else {
                throw InvalidDataException("Invalid family identity")
            }
            if !IsSha256(expected) {
                throw InvalidDataException("Invalid family identity")
            }
            let storedReport = Js.Obj(manifest["report"]) ?? JsonObject()
            if CanonicalJson.Serialize(manifest["training_sha256"]) != CanonicalJson.Serialize(
                storedReport["training_sha256"]
            ) ||
                CanonicalJson.Serialize(manifest["split_hashes"]) != CanonicalJson.Serialize(
                storedReport["split_hashes"]
            ) {
                throw InvalidDataException("Family provenance mismatch")
            }
            CopyProvenance(storedReport, family.Report)
            if expected != family.Identity {
                throw InvalidDataException("Family identity mismatch")
            }
            if (!Js.IsNull(family.Report["training_sha256"]) || !Js.IsNull(family.Report["split_hashes"])) &&
                !HasProvenance(family.Report) {
                throw InvalidDataException("Incomplete family provenance")
            }
        } else {
            // Legacy reports were not bound to a verified identity.
            family.Report.Remove("training_sha256")
            family.Report.Remove("split_hashes")
        }
    }

    public func SplitHashes(parts FamilySplit) JsonObject {
        let result = JsonObject()
        result["train"] = Hashing.Sha256Hex(CanonicalJson.Serialize(FamilyArrays.Ints(parts.Train)))
        result["selection"] = Hashing.Sha256Hex(CanonicalJson.Serialize(FamilyArrays.Ints(parts.Selection)))
        result["report"] = Hashing.Sha256Hex(CanonicalJson.Serialize(FamilyArrays.Ints(parts.Report)))
        return result
    }

    public func ChoiceTraining(
        vectors[][]float64,
        labels[]int32,
        weights[]float64,
        groups[]?string,
        texts[]?string = nil,
        optionTexts[]?string = nil,
        instructionText string? = nil
    ) string {
        using let digest = FamilyTrainingDigest()
        if optionTexts != nil || instructionText != nil {
            let context = JsonObject()
            if let options = optionTexts {
                context["option_texts"] = Js.FromStrings(options)
            }
            if let instructions = instructionText {
                context["instruction_text"] = instructions
            }
            digest.Add(context)
        }
        for i in 0 ... vectors.Length {
            let row = JsonObject()
            row["vector"] = Js.FromVector64(vectors[i])
            row["label"] = labels[i]
            row["weight"] = weights[i]
            if let g = groups {
                row["group"] = g[i]
            }
            if let t = texts {
                if t[i].Length > 0 {
                    row["text"] = t[i]
                }
            }
            digest.Add(row)
        }
        return digest.Finish()
    }

    public func ChoiceTraining32(vectors[][]float32, labels[]int32, weights[]float64, groups[]?string) string {
        using let digest = FamilyTrainingDigest()
        for i in 0 ... vectors.Length {
            let row = JsonObject()
            row["vector"] = Js.FromVector(vectors[i])
            row["label"] = labels[i]
            row["weight"] = weights[i]
            if let g = groups {
                row["group"] = g[i]
            }
            digest.Add(row)
        }
        return digest.Finish()
    }

    public func RegressionTraining(
        vectors[][]float64,
        labels[]float64,
        extra[]?[]float64,
        texts[]?string = nil
    ) string {
        using let digest = FamilyTrainingDigest()
        for i in 0 ... vectors.Length {
            let row = JsonObject()
            row["vector"] = Js.FromVector64(vectors[i])
            row["target"] = labels[i]
            if let e = extra {
                row["extra"] = Js.FromVector64(e[i])
            }
            if let t = texts {
                if t[i].Length > 0 {
                    row["text"] = t[i]
                }
            }
            digest.Add(row)
        }
        return digest.Finish()
    }

    public func FromManifest(manifest JsonObject, report JsonObject) string {
        let content = manifest.DeepClone().AsObject()
        content.Remove("name")
        content.Remove("generation")
        content.Remove("report")
        content.Remove("identity")
        // These are legacy checksums over the same arrays/scalars and have host-endian implementations.
        content.Remove("checksum")
        content.Remove("head_scalars_sha256")
        if let scorer = Js.Str(content["scorer"]) {
            if scorer.StartsWith("residual_mlp_", StringComparison.Ordinal) {
                content.Remove("rank")
            }
        }
        if let weights = Js.Obj(content["weights"]) {
            weights.Remove("file")
        } else {
            content.Remove("weights")
        }
        content["identity_format"] = "hyperplane-family-identity-v1"
        content["training_sha256"] = Js.Clone(report["training_sha256"])
        content["split_hashes"] = Js.Clone(report["split_hashes"])
        content["seed"] = Js.Clone(report["seed"])
        return Hashing.Sha256Hex(CanonicalJson.Serialize(content))
    }
}
