package Hyperplane

import System
import System.IO
import System.Text.Json.Nodes

// Reloads persisted families by manifest `objective`/`form`.
public shared class FamilyFormats {
    public func Loader(head CosineAbstentionHead) Func[JsonObject, string, IFamily] -> (manifest, basePath) -> Load(
        manifest,
        basePath,
        head
    )

    public func Load(manifest JsonObject, basePath string, head CosineAbstentionHead) IFamily {
        let form = Js.Str(Js.Get(manifest, "form")) ?? ""
        let objective = Js.Str(Js.Get(manifest, "objective")) ?? "choice"
        if form.Length == 0 {
            throw InvalidDataException("Family manifest is missing its form")
        }
        if objective == "pointwise" && form == "linear" {
            return PointwiseFamily.Load(manifest, basePath)
        }
        if objective == "regress" {
            if form != "ridge" && form != "kernel_ridge" {
                throw FamilyCompatibilityException("No regression family loader supports form '$form'")
            }
            return RegressionFamily.Load(manifest, basePath)
        }
        if objective != "choice" {
            throw FamilyCompatibilityException("No family loader supports objective '$objective'")
        }
        return switch form {
            case "linear": LinearChoiceFamily.Load(manifest, basePath)
            case "residual": ResidualChoiceFamily.Load(manifest, basePath, head)
            default: throw FamilyCompatibilityException("No choice family loader supports form '$form'")
        }
    }

    internal func StoredTag(node JsonNode?) VectorTag {
        try {
            return VectorTag.Parse(node)
        } catch (e ContractError) {
            var unavailable = false
            if let tag = Js.Obj(node) {
                if let profile = Js.Str(Js.Get(tag, "profile")) {
                    unavailable = !Profiles.IsExperimental(profile) && Profiles.TryGet(profile) == nil
                }
            }
            if e.Code == "profile_mismatch" || (e.Code == "vector_tag" && unavailable) {
                throw FamilyCompatibilityException("Stored family requires a compatible registered reader profile", e)
            }
            throw InvalidDataException("Invalid stored family tag: ${e.Message}", e)
        }
    }
}
