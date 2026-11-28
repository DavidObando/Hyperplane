package Hyperplane.Tests

import Hyperplane
import System
import System.IO
import System.Text.Json.Nodes
import Xunit

public class IncompleteFamilyIdentityTests {
    private func Option(i int32)[]float32 {
        let value = [8]float32
        value[i] = 1.0f
        value[i + 3] = 0.5f
        return value
    }

    private func Noisy(i int32, random Random)[]float32 {
        let value = Option(i)
        for j in 0 ... value.Length {
            value[j] += float32((random.NextDouble() - 0.5) * 0.3)
        }
        return value
    }

    private func FamilyBody() JsonObject {
        let names = []string{"red", "green", "blue"}
        let random = Random(7)
        let examples = JsonArray()
        for n in 0 ... 60 {
            let example = JsonObject()
            example["state"] = if n == 0 {
                "text"
            } else {
                Js.FromVector(Noisy(n % 3, random))
            }
            example["label"] = names[n % 3]
            Js.Add(examples, example)
        }
        let options = JsonArray()
        for i in 0 ... names.Length {
            let option = JsonObject()
            option["label"] = names[i]
            option["vector"] = Js.FromVector(Option(i))
            Js.Add(options, option)
        }
        let body = JsonObject()
        body["form"] = "linear"
        body["examples"] = examples
        body["options"] = options
        body["instructions_vec"] = Js.FromVector([]float32{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f})
        body["seed"] = 3
        return body
    }

    @Fact
    public func PersistentTextFamiliesRejectIncompleteReaderIdentity() {
        let home = Path.Combine(Directory.GetCurrentDirectory(), "incomplete-family-" + Guid.NewGuid().ToString("N"))
        try {
            let identity = ReaderIdentity("digest", "last", 8, nil, "cpu", 2048, 2048, "truncate", "", true)
            let reader = IdentifiedReader(identity)
            let service = DecisionService(HeadBundle.Heuristic(8), reader, home)
            let error = Assert.Throws[ContractError](() -> service.RegisterFamily("text", FamilyBody()))
            Assert.Equal("reader_identity_incomplete", error.Code)
            Assert.Contains("complete reader provenance", error.Message)
        } finally {
            if Directory.Exists(home) {
                Directory.Delete(home, true)
            }
        }
    }

    @Fact
    public func MutatedFamilyCannotDropIncompleteProvenanceBeforePersistence() {
        let home = Path.Combine(
            Directory.GetCurrentDirectory(),
            "mutated-incomplete-family-" + Guid.NewGuid().ToString("N")
        )
        try {
            let identity = ReaderIdentity("digest", "last", 8, nil, "cpu", 2048, 2048, "truncate", "", true)
            let source = DecisionService(HeadBundle.Heuristic(8), IdentifiedReader(identity))
            let _ = source.RegisterFamily("text", FamilyBody())
            let family = (source.Family("text")!!as LinearChoiceFamily)!!
            family.W[0][0] += 1.0
            let destination = DecisionService(HeadBundle.Heuristic(8), IdentifiedReader(identity), home)
            let error = Assert.Throws[ContractError](() -> destination.CommitFamily(family))
            Assert.Equal("reader_identity_incomplete", error.Code)
        } finally {
            if Directory.Exists(home) {
                Directory.Delete(home, true)
            }
        }
    }

    @Fact
    public func SerializedCompleteFlagCannotOverrideMissingBackend() {
        let home = Path.Combine(Directory.GetCurrentDirectory(), "forged-family-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(home)
        try {
            let identity = ReaderIdentity("digest", "last", 8, "cpu", "cpu", 2048, 2048, "truncate", "", true)
            let reader = IdentifiedReader(identity)
            let service = DecisionService(HeadBundle.Heuristic(8), reader)
            let _ = service.RegisterFamily("text", FamilyBody())
            let family = service.Family("text")!!
            let serializedIdentity = family.Report["reader_identity"]!!.AsObject()
            serializedIdentity["backend"] = nil
            serializedIdentity["complete"] = true
            let error = Assert.Throws[InvalidOperationException](() -> family.Save(Path.Combine(home, "family")))
            Assert.Contains("incomplete reader identity", error.Message)
        } finally {
            Directory.Delete(home, true)
        }
    }

    @Fact
    public func UpgradeRejectsLegacyNativeReaderManifest() {
        let home = Path.Combine(Directory.GetCurrentDirectory(), "legacy-native-family-" + Guid.NewGuid().ToString("N"))
        try {
            let previousIdentity = ReaderIdentity(
                "digest",
                "last",
                8,
                "cider-native-runtime/0.1.34/llama.cpp/cpu",
                "cpu",
                2048,
                2048,
                "truncate",
                "",
                true
            )
            let previousService = DecisionService(HeadBundle.Heuristic(8), IdentifiedReader(previousIdentity), home)
            let _ = previousService.RegisterFamily("text", FamilyBody())
            let family = previousService.Family("text")!!
            let readerIdentity = family.Report["reader_identity"]!!.AsObject()
            readerIdentity["backend"] = "cider-native-0.1.34/llama.cpp/cpu"
            readerIdentity["complete"] = true
            let familyDirectory = Path.Combine(home, "registry", "families")
            let metadataPath = Path.Combine(familyDirectory, FamilyStore(familyDirectory).Key("text") + ".json")
            let manifest = Js.Obj(Js.Parse(File.ReadAllText(metadataPath))) ??
                throw InvalidDataException("The saved family manifest is invalid")
            manifest["reader_identity"] = Js.Clone(family.Report["reader_identity"])
            manifest["report"]!!.AsObject()["reader_identity"] = Js.Clone(family.Report["reader_identity"])
            manifest["identity"] = family.Identity
            File.WriteAllText(metadataPath, CanonicalJson.Serialize(manifest))

            let currentIdentity = ReaderIdentity("digest", "last", 8, nil, "cpu", 2048, 2048, "truncate", "", true)
            let currentService = DecisionService(HeadBundle.Heuristic(8), IdentifiedReader(currentIdentity), home)
            Assert.Empty(currentService.FamilyNames)
            Assert.Single(Directory.GetFiles(familyDirectory, "*.invalid"))
        } finally {
            if Directory.Exists(home) {
                Directory.Delete(home, true)
            }
        }
    }
}
