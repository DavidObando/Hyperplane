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
        if !Js.IsNull(family.Report["embedding_profile"]) {
            manifest["identity_format"] = "hyperplane-family-identity-v2"
            manifest["embedding_profile"] = Js.Clone(family.Report["embedding_profile"])
        }
        if !Js.IsNull(family.Report["reader_identity"]) {
            manifest["identity_format"] = "hyperplane-family-identity-v3"
            manifest["reader_identity"] = Js.Clone(family.Report["reader_identity"])
        }
        if !Js.IsNull(family.Report["reader_identity_source"]) {
            manifest["reader_identity_source"] = Js.Clone(family.Report["reader_identity_source"])
        }
    }

    public func RequireVerifiedProvenance(family IFamily, verifiedIdentity string?) {
        let training = !Js.IsNull(family.Report["training_sha256"]) || !Js.IsNull(family.Report["split_hashes"])
        let embedding = !Js.IsNull(family.Report["embedding_profile"]) || !Js.IsNull(
            family.Report["reader_identity"]
        ) ||
            !Js.IsNull(family.Report["reader_identity_source"])
        if !training && !embedding {
            return
        }
        if !CompleteReaderIdentity(family.Report) {
            throw InvalidOperationException("A family with incomplete reader identity cannot be saved")
        }
        if verifiedIdentity == nil ||
            verifiedIdentity != family.Identity ||
            (training && !HasProvenance(family.Report)) ||
            (embedding && !ValidEmbeddingProfile(family)) {
            throw InvalidOperationException(
                "Family provenance no longer matches its parameters; refit or remove training_sha256, split_hashes, embedding_profile and reader_identity before saving"
            )
        }
    }

    public func HasIncompleteReaderIdentity(report JsonObject) bool {
        return !Js.IsNull(report["reader_identity"]) && !CompleteReaderIdentity(report)
    }

    public func EmbeddingProfile(profile EmbedderProfile) JsonObject {
        let result = JsonObject()
        result["id"] = profile.Id
        result["reader"] = profile.Reader
        result["revision"] = profile.Revision
        result["dimensions"] = profile.Dimensions
        result["prompt"] = profile.Prompt
        return result
    }

    private func ValidEmbeddingProfile(family IFamily) bool {
        guard let profile = Js.Obj(family.Report["embedding_profile"]) else {
            return false
        }
        return profile.Count == 5 && Js.Str(profile["id"]) == family.Tag.Profile && Js.Str(
            profile["revision"]
        ) == family
            .Tag
            .Revision &&
            Js.Int(profile["dimensions"]) == family.Tag.Dimensions && Js.Str(profile["reader"]) != nil && Js.Str(
            profile["prompt"]
        ) != nil
    }

    public func MatchesEmbeddingProfile(family IFamily, profile EmbedderProfile) bool {
        if Js.IsNull(family.Report["embedding_profile"]) {
            return true
        }
        return ValidEmbeddingProfile(family) && CanonicalJson.Serialize(
            family.Report["embedding_profile"]
        ) == CanonicalJson.Serialize(EmbeddingProfile(profile))
    }

    public func UnverifiedReport(report JsonObject) JsonObject {
        let result = report.DeepClone().AsObject()
        result.Remove("training_sha256")
        result.Remove("split_hashes")
        result.Remove("embedding_profile")
        result.Remove("reader_identity")
        result.Remove("reader_identity_source")
        return result
    }

    public func CopyProvenance(source JsonObject, target JsonObject) {
        target["training_sha256"] = Js.Clone(source["training_sha256"])
        target["split_hashes"] = Js.Clone(source["split_hashes"])
        target["embedding_profile"] = Js.Clone(source["embedding_profile"])
        target["reader_identity"] = Js.Clone(source["reader_identity"])
        target["reader_identity_source"] = Js.Clone(source["reader_identity_source"])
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
        VerifyCore(manifest, family, nil, true)
    }

    internal func VerifyForCommit(manifest JsonObject, family IFamily, computedIdentity string?) {
        VerifyCore(manifest, family, computedIdentity, false)
    }

    private func VerifyCore(manifest JsonObject, family IFamily, precomputedIdentity string?, mutateReport bool) {
        if manifest.ContainsKey("identity") {
            guard let expected = Js.Str(manifest["identity"]) else {
                throw InvalidDataException("Invalid family identity")
            }
            if !IsSha256(expected) {
                throw InvalidDataException("Invalid family identity")
            }
            let storedReport = Js.Obj(manifest["report"]) ?? JsonObject()
            for key in[]string{
                "training_sha256",
                "split_hashes",
                "embedding_profile",
                "reader_identity",
                "reader_identity_source"
            } {
                if CanonicalJson.Serialize(manifest[key]) != CanonicalJson.Serialize(storedReport[key]) {
                    throw InvalidDataException("Family provenance mismatch")
                }
            }
            if mutateReport {
                CopyProvenance(storedReport, family.Report)
            }
            let report = if mutateReport {
                family.Report
            } else {
                storedReport
            }
            if manifest.ContainsKey("identity_format") {
                let expectedFormat = if !Js.IsNull(report["reader_identity"]) {
                    "hyperplane-family-identity-v3"
                } else if Js.IsNull(report["embedding_profile"]) {
                    "hyperplane-family-identity-v1"
                } else {
                    "hyperplane-family-identity-v2"
                }
                if Js.Str(manifest["identity_format"]) != expectedFormat {
                    throw InvalidDataException("Invalid family identity format")
                }
            }
            if !Js.IsNull(report["embedding_profile"]) &&
                (
                (
                    Js.Str(manifest["identity_format"]) != "hyperplane-family-identity-v2" && Js.Str(
                        manifest["identity_format"]
                    ) != "hyperplane-family-identity-v3"
                ) ||
                    !ValidEmbeddingProfile(family)
            ) {
                throw InvalidDataException("Invalid family embedding profile")
            }
            if !Js.IsNull(report["reader_identity"]) && Js.Obj(report["reader_identity"]) == nil {
                throw InvalidDataException("Invalid family reader identity")
            }
            if !Js.IsNull(report["reader_identity_source"]) &&
                (
                Js.Str(report["reader_identity_source"]) != "caller_asserted" || Js.IsNull(report["reader_identity"])
            ) {
                throw InvalidDataException("Invalid family reader identity source")
            }
            if !CompleteReaderIdentity(report) {
                throw InvalidDataException("Incomplete family reader identity")
            }
            let actualIdentity = precomputedIdentity ?? family.Identity
            if expected != actualIdentity {
                throw InvalidDataException("Family identity mismatch")
            }
            if (!Js.IsNull(report["training_sha256"]) || !Js.IsNull(report["split_hashes"])) && !HasProvenance(report) {
                throw InvalidDataException("Incomplete family provenance")
            }
        } else if mutateReport {
            // Legacy reports were not bound to a verified identity.
            family.Report.Remove("training_sha256")
            family.Report.Remove("split_hashes")
            family.Report.Remove("embedding_profile")
            family.Report.Remove("reader_identity")
            family.Report.Remove("reader_identity_source")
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

    private func CompleteReaderIdentity(report JsonObject) bool {
        if Js.IsNull(report["reader_identity"]) {
            return true
        }
        guard let value = Js.Obj(report["reader_identity"]) else {
            return false
        }
        let identity = ReaderIdentity(
            Js.Str(value["model_digest"]) ?? "",
            Js.Str(value["pooling"]) ?? "",
            Js.Int(value["dimensions"]) ?? 0,
            Js.Str(value["backend"]),
            Js.Str(value["device"]),
            Js.Int(value["context"]),
            Js.Int(value["batch_size"]),
            Js.Str(value["truncation"]) ?? "",
            Js.Str(value["prompt_prefix"]) ?? "",
            Js.Bool(value["add_special_tokens"]) == true,
            Js.Str(value["backend_configuration"])
        )
        return Js.Bool(value["complete"]) == true && identity.Complete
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
        content.Remove("embedding_profile")
        content.Remove("reader_identity")
        content.Remove("reader_identity_source")
        if !Js.IsNull(report["embedding_profile"]) {
            content["identity_format"] = "hyperplane-family-identity-v2"
            content["embedding_profile"] = Js.Clone(report["embedding_profile"])
        } else {
            content["identity_format"] = "hyperplane-family-identity-v1"
        }
        if !Js.IsNull(report["reader_identity"]) {
            content["identity_format"] = "hyperplane-family-identity-v3"
            content["reader_identity"] = Js.Clone(report["reader_identity"])
        }
        if !Js.IsNull(report["reader_identity_source"]) {
            content["reader_identity_source"] = Js.Clone(report["reader_identity_source"])
        }
        content["training_sha256"] = Js.Clone(report["training_sha256"])
        content["split_hashes"] = Js.Clone(report["split_hashes"])
        content["seed"] = Js.Clone(report["seed"])
        return Hashing.Sha256Hex(CanonicalJson.Serialize(content))
    }
}
