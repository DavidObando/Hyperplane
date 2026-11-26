package Hyperplane

import System
import System.IO
import System.Text.Json.Nodes

// Reloads persisted families by manifest `objective`/`form`.
public shared class FamilyFormats {
    public func Loader(head CosineAbstentionHead) Func[JsonObject, string, IFamily] -> (manifest, basePath) -> Load(manifest, basePath, head)

    public func Load(manifest JsonObject, basePath string, head CosineAbstentionHead) IFamily {
        let form = Js.Str(Js.Get(manifest, "form")) ?? ""
        let objective = Js.Str(Js.Get(manifest, "objective")) ?? "choice"
        if objective == "regress" {
            return RegressionFamily.Load(manifest, basePath)
        }
        return switch form {
            case "linear": LinearChoiceFamily.Load(manifest, basePath)
            case "residual": ResidualChoiceFamily.Load(manifest, basePath, head)
            default: throw InvalidDataException("Unknown family form '$form'")
        }
    }
}
