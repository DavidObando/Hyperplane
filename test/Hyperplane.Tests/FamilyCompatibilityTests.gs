package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.IO
import System.Text.Json.Nodes
import Xunit

public class FamilyCompatibilityTests {
    private func Profile() EmbedderProfile -> EmbedderProfile(
        "experimental:family-compatibility",
        "test",
        "0000000000000000000000000000000000000001",
        2,
        "none"
    )

    private func Linear(tag VectorTag) LinearChoiceFamily -> LinearChoiceFamily(
        "linear",
        tag,
        []string{"a", "b"},
        [][]float32{[]float32{1, 0}, []float32{0, 1}},
        [][]float64{[]float64{1, 0}, []float64{0, 1}},
        []float64{0, 0},
        1,
        false,
        JsonObject()
    )

    private func Residual(tag VectorTag) ResidualChoiceFamily -> ResidualChoiceFamily(
        "residual",
        tag,
        ResidualChoiceScorer(true, 2, 2, 2),
        HeadBundle.Heuristic(2).Head,
        []float32{1, 0},
        []string{"a", "b"},
        [][]float32{[]float32{1, 0}, []float32{0, 1}},
        1,
        false,
        false,
        JsonObject()
    )

    @Fact
    public func RestoringTheServiceProfileRevisionOrDimensionsReloadsEveryFamilyForm() {
        let home = Fixture.TempDir()
        let profile = Profile()
        let source = DecisionService(home: home, profile: profile)
        source.CommitFamily(Linear(source.TextTag))
        source.CommitFamily(Residual(source.TextTag))
        source.CommitFamily(
            RegressionFamily(
                "ridge",
                source.TextTag,
                RegressionHead(
                    "ridge",
                    false,
                    []float64{1, 2},
                    0,
                    nil,
                    nil,
                    nil,
                    nil,
                    nil,
                    nil,
                    nil,
                    []string{"text"},
                    []float64{-1, 1},
                    false
                ),
                JsonObject()
            )
        )
        let directory = Path.Combine(home, "registry", "families")
        let originals = Dictionary[string, string]()
        for path in Directory.GetFiles(directory, "*.json") {
            originals[path] = File.ReadAllText(path)
        }
        Assert.Equal(3, DecisionService(home: home, profile: profile).FamilyNames.Length)
        for incompatible in[]EmbedderProfile{
            EmbedderProfile("experimental:other-reader", profile.Reader, profile.Revision, 2, profile.Prompt),
            EmbedderProfile(profile.Id, profile.Reader, "0000000000000000000000000000000000000002", 2, profile.Prompt),
            EmbedderProfile(profile.Id, profile.Reader, profile.Revision, 3, profile.Prompt)
        } {
            Assert.Empty(DecisionService(home: home, profile: incompatible).FamilyNames)
            for entry in originals {
                Assert.True(File.Exists(entry.Key))
                Assert.Equal(entry.Value, File.ReadAllText(entry.Key))
            }
            Assert.Empty(Directory.GetFiles(directory, "*.invalid"))
            Assert.Equal(3, DecisionService(home: home, profile: profile).FamilyNames.Length)
        }
    }

    @Fact
    public func MissingOrReconfiguredRegisteredProfilesPreserveTheManifestUntilRestored() {
        let directory = Fixture.TempDir()
        let store = FamilyStore(directory)
        let manifest = store.Commit(Linear(VectorTag(Profile().Id, Profile().Revision, "text-classification", 2)))
        manifest.Remove("identity")
        manifest.Remove("training_sha256")
        manifest.Remove("split_hashes")
        let id = "family-compatibility-" + Guid.NewGuid().ToString("N")
        manifest["tag"]!!["profile"] = id
        let path = Path.Combine(directory, store.Key("linear") + ".json")
        let original = Js.Write(manifest)
        File.WriteAllText(path, original)
        let loader = FamilyFormats.Loader(HeadBundle.Heuristic(2).Head)
        Assert.Empty(store.LoadAll(loader))
        Assert.True(File.Exists(path))
        Assert.Equal(original, File.ReadAllText(path))
        let profile = EmbedderProfile(id, "test", Profile().Revision, 2, "none")
        Profiles.Register(profile)
        Assert.Single(store.LoadAll(loader))
        Profiles.Register(EmbedderProfile(id, "test", "0000000000000000000000000000000000000002", 2, "none"))
        try {
            Assert.Empty(store.LoadAll(loader))
            Assert.True(File.Exists(path))
            Assert.Equal(original, File.ReadAllText(path))
        } finally {
            Profiles.Register(profile)
        }
        Assert.Single(store.LoadAll(loader))
        Assert.Empty(Directory.GetFiles(directory, "*.invalid"))
    }

    @Fact
    public func LoaderContractFailuresAloneDoNotProveManifestCorruption() {
        let directory = Fixture.TempDir()
        let store = FamilyStore(directory)
        store.Commit(Linear(VectorTag(Profile().Id, Profile().Revision, "text-classification", 2)))
        let path = Path.Combine(directory, store.Key("linear") + ".json")
        let original = File.ReadAllText(path)
        Assert.Empty(
            store.LoadAll(
                (manifest, basePath) -> {
                    throw ContractError("profile_mismatch", "The configured adapter is incompatible")
                }
            )
        )
        Assert.True(File.Exists(path))
        Assert.Equal(original, File.ReadAllText(path))
        Assert.Single(store.LoadAll(FamilyFormats.Loader(HeadBundle.Heuristic(2).Head)))
    }

    @Fact
    public func CorruptTagContractsStillQuarantineTheManifest() {
        let directory = Fixture.TempDir()
        let store = FamilyStore(directory)
        let manifest = store.Commit(Linear(VectorTag(Profile().Id, Profile().Revision, "text-classification", 2)))
        let path = Path.Combine(directory, store.Key("linear") + ".json")
        manifest["tag"]!!["dimensions"] = 0
        File.WriteAllText(path, Js.Write(manifest))
        let basePath = Path.Combine(directory, Js.Str(manifest["generation"])!!)
        Assert.Throws[InvalidDataException](() -> LinearChoiceFamily.Load(manifest, basePath))
        Assert.Empty(store.LoadAll(FamilyFormats.Loader(HeadBundle.Heuristic(2).Head)))
        Assert.False(File.Exists(path))
        Assert.Single(Directory.GetFiles(directory, "*.invalid"))
    }

    @Fact
    public func UnavailableCustomFamilyLoadersPreserveTheirManifests() {
        let directory = Fixture.TempDir()
        let store = FamilyStore(directory)
        let manifest = store.Commit(Linear(VectorTag(Profile().Id, Profile().Revision, "text-classification", 2)))
        manifest["form"] = "app-linear"
        let path = Path.Combine(directory, store.Key("linear") + ".json")
        let original = Js.Write(manifest)
        File.WriteAllText(path, original)
        Assert.Empty(store.LoadAll(FamilyFormats.Loader(HeadBundle.Heuristic(2).Head)))
        Assert.True(File.Exists(path))
        Assert.Equal(original, File.ReadAllText(path))
        Assert.Single(
            store.LoadAll(
                (m, p) -> {
                    let decoded = m.DeepClone().AsObject()
                    decoded["form"] = "linear"
                    return LinearChoiceFamily.Load(decoded, p)
                }
            )
        )
        Assert.Equal(original, File.ReadAllText(path))
        Assert.Empty(Directory.GetFiles(directory, "*.invalid"))
    }

    @Fact
    public func StoredResidualHeadDimensionCorruptionIsStillQuarantined() {
        let directory = Fixture.TempDir()
        let store = FamilyStore(directory)
        let valid = Residual(VectorTag(Profile().Id, Profile().Revision, "text-classification", 2))
        store.Commit(
            ResidualChoiceFamily(
                "residual",
                valid.Tag,
                valid.Scorer,
                HeadBundle.Heuristic(3).Head,
                valid.Question,
                valid.Labels,
                valid.OptionVectors,
                1,
                false,
                false,
                JsonObject()
            )
        )
        Assert.Empty(store.LoadAll(FamilyFormats.Loader(HeadBundle.Heuristic(2).Head)))
        Assert.False(File.Exists(Path.Combine(directory, store.Key("residual") + ".json")))
        Assert.Single(Directory.GetFiles(directory, "*.invalid"))
    }

    @Fact
    public func LegacyResidualFamiliesRetryMissingOrIncompatibleFallbackHeads() {
        let directory = Fixture.TempDir()
        let store = FamilyStore(directory)
        let manifest = store.Commit(Residual(VectorTag(Profile().Id, Profile().Revision, "text-classification", 2)))
        let otherHead = HeadBundle.Heuristic(3).Head
        let modern = Assert.IsType[ResidualChoiceFamily](Assert.Single(store.LoadAll(FamilyFormats.Loader(otherHead))))
        Assert.Equal(2, modern.Universal.Dimensions)
        let basePath = Path.Combine(directory, Js.Str(manifest["generation"])!!)
        let tensors = SafeTensors.Read(basePath + ".safetensors")
        for key in List[string](tensors.Keys) {
            if key.StartsWith("universal.", StringComparison.Ordinal) {
                tensors.Remove(key)
            }
        }
        SafeTensors.Write(basePath + ".safetensors", tensors.Values)
        let names = List[string](tensors.Keys)
        names.Sort(StringComparer.Ordinal)
        let rows = [names.Count][]float32
        for i in 0 ... names.Count {
            let key = names[i]
            rows[i] = tensors[key].Data
        }
        manifest["sha256"] = Hashing.Sha256Hex(Hashing.Float32Bytes(rows))
        manifest.Remove("identity")
        manifest.Remove("training_sha256")
        manifest.Remove("split_hashes")
        manifest.Remove("scorer_f64_sha256")
        manifest.Remove("universal_temperature")
        manifest.Remove("universal_none_intercept")
        let path = Path.Combine(directory, store.Key("residual") + ".json")
        let original = Js.Write(manifest)
        File.WriteAllText(path, original)
        Assert.Empty(store.LoadAll((m, p) -> ResidualChoiceFamily.Load(m, p)))
        Assert.True(File.Exists(path))
        Assert.Equal(original, File.ReadAllText(path))
        Assert.Empty(store.LoadAll(FamilyFormats.Loader(otherHead)))
        Assert.True(File.Exists(path))
        Assert.Equal(original, File.ReadAllText(path))
        let recovered = Assert.IsType[ResidualChoiceFamily](
            Assert.Single(store.LoadAll(FamilyFormats.Loader(HeadBundle.Heuristic(2).Head)))
        )
        Assert.Equal(2, recovered.Universal.Dimensions)
        Assert.Equal(
            3,
            recovered
                .Bind([]float32{1, 0}, []string{"a", "b"}, [][]float32{[]float32{1, 0}, []float32{0, 1}})
                .Logits([]float32{1, 0})
                .Length
        )
        Assert.Empty(Directory.GetFiles(directory, "*.invalid"))
    }
}
