package Hyperplane

import System
import System.Collections.Generic
import System.IO
import System.Text.Json.Nodes

// Durable family registry: one manifest `<sha256(name)>.json` per family pointing at an immutable weights
// generation `<sha256(name)>-<uuid>.*`. Commits write the weights first and then switch the manifest atomically,
// so a crash leaves the previous generation usable.
public class FamilyStore {
    public let Directory string

    public init(directory string) {
        Directory = directory
        System.IO.Directory.CreateDirectory(directory)
    }

    public func Key(name string) string -> Hashing.Sha256Hex(name)

    // Persists `family` and returns its manifest (the family's own fields plus name, objective, form, tag, report, generation).
    public func Commit(family IFamily) JsonObject {
        let key = Key(family.Name)
        let metadata = Path.Combine(Directory, key + ".json")
        var previous string? = nil
        if File.Exists(metadata) {
            if let old = Js.Obj(Js.Parse(File.ReadAllText(metadata))) {
                previous = Js.Str(Js.Get(old, "generation"))
            }
        }
        let baseName = key + "-" + Guid.NewGuid().ToString("N")
        let basePath = Path.Combine(Directory, baseName)
        let pending = basePath + ".pending"
        try {
            let manifest = family.Save(basePath)
            manifest["name"] = family.Name
            manifest["objective"] = family.Objective
            manifest["form"] = family.Form
            manifest["tag"] = family.Tag.ToJson()
            manifest["report"] = Js.Clone(family.Report)
            manifest["generation"] = baseName
            File.WriteAllText(pending, Js.Write(manifest, false, true))
            File.Move(pending, metadata, true)
            if let old = previous {
                RemoveGeneration(old)
            }
            return manifest
        } catch {
            RemoveGeneration(baseName)
            rethrow
        }
    }

    // Removes a family's manifest and every weights generation; returns false when it was not stored.
    public func Delete(name string) bool {
        let key = Key(name)
        let metadata = Path.Combine(Directory, key + ".json")
        let existed = File.Exists(metadata)
        File.Delete(metadata)
        for path in System.IO.Directory.GetFiles(Directory, key + "-*") {
            File.Delete(path)
        }
        return existed
    }

    // Loads every stored family with `loader(manifest, basePath)`.
    public func LoadAll(loader Func[JsonObject, string, IFamily]) List[IFamily] {
        let result = List[IFamily]()
        let files = System.IO.Directory.GetFiles(Directory, "*.json")
        Array.Sort(files, StringComparer.Ordinal)
        for path in files {
            guard let manifest = Js.Obj(Js.Parse(File.ReadAllText(path))) else {
                throw InvalidDataException("Invalid family manifest $path")
            }
            let weights = Js.Str(Js.Get(manifest, "generation")) ?? Path.GetFileNameWithoutExtension(path)
            result.Add(loader(manifest, Path.Combine(Directory, weights)))
        }
        return result
    }

    private func RemoveGeneration(baseName string) {
        for path in System.IO.Directory.GetFiles(Directory, baseName + ".*") {
            try {
                File.Delete(path)
            } catch (IOException) {
            }
        }
    }
}
