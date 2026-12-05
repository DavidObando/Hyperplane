package Hyperplane

import System
import System.Collections.Generic
import System.IO
import System.Text.Json
import System.Text.Json.Nodes
import System.Threading

// Durable family registry: one manifest `<sha256(name)>.json` per family pointing at an immutable weights
// generation `<sha256(name)>-<uuid>.*`. Commits write the weights first and then switch the manifest atomically,
// so a crash leaves the previous generation usable.
// Callers serialize access to each directory; instances do not coordinate with each other.
public class FamilyStore {
    public let Directory string

    public init(directory string) {
        Directory = directory
        System.IO.Directory.CreateDirectory(directory)
    }

    public func Key(name string) string -> Hashing.Sha256Hex(name)

    // Persists `family` and returns its manifest (the family's own fields plus name, objective, form, tag, report, generation).
    public func Commit(family IFamily, cancellationToken CancellationToken = default(CancellationToken)) JsonObject {
        return CommitWithPublication(family, publish -> publish(), cancellationToken)
    }

    // Stage large weights without the registry lock; publication performs only the manifest switch and registry update.
    internal func CommitWithPublication(
        family IFamily,
        publication Action[Action],
        cancellationToken CancellationToken
    ) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        let key = Key(family.Name)
        let metadata = Path.Combine(Directory, key + ".json")
        var previous string? = nil
        if File.Exists(metadata) {
            try {
                if let old = Js.Obj(Js.Parse(File.ReadAllText(metadata))) {
                    previous = Js.Str(Js.Get(old, "generation"))
                }
            } catch (JsonException) { } catch (ArgumentException) { } catch (IOException) { }
        }
        let baseName = key + "-" + Guid.NewGuid().ToString("N")
        let basePath = Path.Combine(Directory, baseName)
        let pending = basePath + ".pending"
        var published = false
        try {
            let manifest = family.Save(basePath)
            OperationScope.Check()
            let familyIdentity = family.Identity
            if family is LinearChoiceFamily ||
                family is ResidualChoiceFamily ||
                family is RegressionFamily ||
                family is PointwiseFamily {
                if FamilyIdentity.FromManifest(manifest, family.Report) != familyIdentity {
                    throw InvalidOperationException("Family changed while its weights were being staged")
                }
                FamilyIdentity.VerifyForCommit(manifest, family, familyIdentity)
            }
            manifest["name"] = family.Name
            manifest["objective"] = family.Objective
            manifest["form"] = family.Form
            manifest["tag"] = family.Tag.ToJson()
            manifest["report"] = Js.Clone(family.Report)
            if let identity = familyIdentity {
                manifest["identity"] = identity
                manifest["training_sha256"] = Js.Clone(family.Report["training_sha256"])
                manifest["split_hashes"] = Js.Clone(family.Report["split_hashes"])
            }
            manifest["generation"] = baseName
            File.WriteAllText(pending, CanonicalJson.Serialize(manifest))
            publication(
                () -> {
                    OperationScope.Check()
                    File.Move(pending, metadata, true)
                    published = true
                }
            )
            if let old = previous {
                if IsRemovableGeneration(old, key, baseName) {
                    RemoveGeneration(old)
                }
            }
            return manifest
        } catch {
            if !published {
                RemoveGeneration(baseName)
            }
            rethrow
        }
    }

    // Removes a family's manifest and every weights generation; returns false when it was not stored.
    public func Delete(name string, cancellationToken CancellationToken = default(CancellationToken)) bool {
        using let operation = OperationScope.Enter(cancellationToken)
        return DeleteWithPublication(name, publish -> publish())
    }

    internal func DeleteWithPublication(name string, publication Action[Action]) bool {
        let key = Key(name)
        let metadata = Path.Combine(Directory, key + ".json")
        let existed = File.Exists(metadata)
        publication(
            () -> {
                OperationScope.Check()
                File.Delete(metadata)
            }
        )
        RemoveGeneration(key + "-*")
        return existed
    }

    // Quarantine confirmed invalid data only; unavailable files remain in place for a later startup.
    public func LoadAll(loader Func[JsonObject, string, IFamily]) List[IFamily] {
        return LoadAllWithStatus(loader, nil)
    }

    internal func LoadAllWithStatus(loader Func[JsonObject, string, IFamily], failures List[DecisionDiagnostic]?) List[
        IFamily
    ] {
        let result = List[IFamily]()
        let files = System.IO.Directory.GetFiles(Directory, "*.json")
        Array.Sort(files, StringComparer.Ordinal)
        for path in files {
            try {
                guard let manifest = Js.Obj(Js.Parse(File.ReadAllText(path))) else {
                    throw InvalidDataException("Invalid family manifest")
                }
                let weights = ResolveWeightsBasePath(manifest, path)
                result.Add(loader(manifest, weights))
            } catch (e OperationCanceledException) {
                rethrow
            } catch (e Exception) {
                let invalid = e is InvalidDataException || e is JsonException
                var quarantined = false
                if invalid {
                    try {
                        File.Move(path, path + "." + Guid.NewGuid().ToString("N") + ".invalid")
                        quarantined = true
                    } catch (IOException) { } catch (UnauthorizedAccessException) { }
                }
                let reason = if invalid {
                    "invalid"
                } else if e is FamilyCompatibilityException {
                    "incompatible"
                } else {
                    "unavailable"
                }
                if let events = failures {
                    let filename = Path.GetFileNameWithoutExtension(path)
                    let key = if FamilyIdentity.IsSha256(filename) {
                        filename
                    } else {
                        Hashing.Sha256Hex(filename)
                    }
                    events.Add(
                        DecisionDiagnostic(
                            "family_load",
                            if invalid && quarantined {
                                "quarantined"
                            } else {
                                reason
                            },
                            key
                        )
                    )
                }
                Console.Error.WriteLine(
                    "Ignoring $reason family manifest ${Path.GetFileName(path)}: ${e.GetType().Name}: ${e.Message}"
                )
            }
        }
        return result
    }

    private func ResolveWeightsBasePath(manifest JsonObject, manifestPath string) string {
        var hasGeneration = false
        var generationNode JsonNode? = nil
        try {
            hasGeneration = manifest.ContainsKey("generation")
            if hasGeneration {
                generationNode = manifest["generation"]
            }
        } catch (ArgumentException) {
            throw InvalidDataException("Invalid family manifest")
        }
        let weights = if hasGeneration {
            guard let gen = Js.Str(generationNode) else {
                throw InvalidDataException("Invalid family generation")
            }
            if !IsSafeGeneration(gen) {
                throw InvalidDataException("Invalid family generation")
            }
            gen
        } else {
            Path.GetFileNameWithoutExtension(manifestPath)
        }
        let candidate = Path.Combine(Directory, weights)
        let root = Path.TrimEndingDirectorySeparator(Path.GetFullPath(Directory))
        if Path.GetDirectoryName(Path.GetFullPath(candidate)) != root {
            throw InvalidDataException("Invalid family generation")
        }
        return candidate
    }

    private func IsSafeGeneration(name string) bool {
        if name.Length == 0 || name == "." || name == ".." || Path.IsPathRooted(name) || Path.GetFileName(
            name
        ) != name {
            return false
        }
        for c in name {
            if c == '/' ||
                c == '\\' ||
                c == ':' ||
                c == '*' ||
                c == '?' ||
                c == '"' ||
                c == '<' ||
                c == '>' ||
                c == '|' ||
                int32(c) < 32 {
                return false
            }
        }
        return true
    }

    private func IsRemovableGeneration(candidate string, key string, currentBaseName string) bool {
        if candidate == currentBaseName || !candidate.StartsWith(key + "-", StringComparison.Ordinal) ||
            candidate.Length <= key.Length +
            1 {
            return false
        }
        return IsSafeGeneration(candidate)
    }

    private func RemoveGeneration(baseName string) {
        RemoveGenerationWithDelete(baseName, path -> File.Delete(path))
    }

    internal func RemoveGenerationWithDelete(baseName string, remove Action[string]) {
        if baseName.Length == 0 || baseName.Contains('/') || baseName.Contains('\\') || baseName.Contains("..") ||
            baseName.Contains(':') {
            return
        }
        let root = Path.TrimEndingDirectorySeparator(Path.GetFullPath(Directory))
        try {
            for path in System.IO.Directory.GetFiles(Directory, baseName + ".*") {
                if Path.GetDirectoryName(Path.GetFullPath(path)) != root {
                    continue
                }
                try {
                    remove(path)
                } catch (IOException) { } catch (UnauthorizedAccessException) { }
            }
        } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }
}
