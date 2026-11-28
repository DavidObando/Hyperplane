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
            let error = Assert.Throws[InvalidOperationException](() -> service.RegisterFamily("text", FamilyBody()))
            Assert.Contains("incomplete reader identity", error.Message)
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
}
