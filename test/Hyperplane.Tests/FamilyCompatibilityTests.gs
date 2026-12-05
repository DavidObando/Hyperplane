package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.IO
import System.Text.Json.Nodes
import Xunit

public class FamilyCompatibilityTests {
    @Fact
    public func GenericScorerAndCalibrationBindTheFullEmbeddingProfile() {
        let home = Fixture.TempDir()
        let profile = Profile()
        let original = DecisionService(HeadBundle.Heuristic(2), home: home, profile: profile)
        let request = Js.Parse(
            "{\"state\":[1,0],\"questions\":{\"q\":{\"type\":\"Choice\",\"instructions_vec\":[1,0],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        )!!
        let identity = Js.Str(original.Decide(request)["answers"]!!["q"]!!["scorer_identity"])
        original.SetCalibration("generic", "Choice", 2.0)
        for incompatible in[]EmbedderProfile{
            EmbedderProfile(profile.Id, "other-reader", profile.Revision, 2, profile.Prompt),
            EmbedderProfile(profile.Id, profile.Reader, profile.Revision, 2, "other-prompt")
        } {
            let service = DecisionService(HeadBundle.Heuristic(2), home: home, profile: incompatible)
            Assert.Null(service.Calibration("generic"))
            Assert.NotEqual(identity, Js.Str(service.Decide(request)["answers"]!!["q"]!!["scorer_identity"]))
        }
        Assert.Equal(
            2.0,
            DecisionService(HeadBundle.Heuristic(2), home: home, profile: profile).Calibration("generic")!!
        )
        let oldConfiguration = JsonObject()
        oldConfiguration["format"] = "hyperplane-generic-configuration-v1"
        oldConfiguration["head"] = FamilyIdentity.GenericHead(original.Bundle.Head)
        oldConfiguration["choice_temperature"] = original.GenericTemperature
        let oldRecord = JsonObject()
        oldRecord["temperature"] = 2.0
        oldRecord["binding"] = "generic:" + Hashing.Sha256Hex(CanonicalJson.Serialize(oldConfiguration))
        let oldCalibrations = JsonObject()
        oldCalibrations["generic/Choice"] = oldRecord
        let path = Path.Combine(home, "registry", "calibrations.json")
        File.WriteAllText(path, CanonicalJson.Serialize(oldCalibrations))
        Assert.Null(DecisionService(HeadBundle.Heuristic(2), home: home, profile: profile).Calibration("generic"))
        File.WriteAllText(path, "{\"generic/Choice\":2.0}")
        Assert.Equal(
            2.0,
            DecisionService(HeadBundle.Heuristic(2), home: home, profile: profile).Calibration("generic")!!
        )
    }

    @Fact
    public func FittedFamiliesBindReaderAndPromptAndPreserveIncompatibleFiles() {
        let home = Fixture.TempDir()
        let profile = Profile()
        let readerChanged = EmbedderProfile(profile.Id, "another-reader", profile.Revision, 2, profile.Prompt)
        let promptChanged = EmbedderProfile(profile.Id, profile.Reader, profile.Revision, 2, "another-prompt")
        let original = DecisionService(HeadBundle.Heuristic(2), home: home, profile: profile)
        let changed = DecisionService(HeadBundle.Heuristic(2), profile: readerChanged)
        for form in[]string{"linear", "residual", "ridge", "kernel_ridge"} {
            let body = TrainingBody(form)
            let first = original.RegisterFamily(form, body)
            let second = changed.RegisterFamily(form, body)
            Assert.Equal(Js.Str(first["training_sha256"]), Js.Str(second["training_sha256"]))
            Assert.NotEqual(Js.Str(first["identity"]), Js.Str(second["identity"]))
            Assert.Equal(profile.Reader, Js.Str(original.Family(form)!!.Report["embedding_profile"]!!["reader"]))
        }
        let changedPrompt = DecisionService(HeadBundle.Heuristic(2), profile: promptChanged)
        Assert.NotEqual(
            original.Family("linear")!!.Identity,
            Js.Str(changedPrompt.RegisterFamily("linear", TrainingBody("linear"))["identity"])
        )
        let directory = Path.Combine(home, "registry", "families")
        Assert.Equal(4, DecisionService(HeadBundle.Heuristic(2), home: home, profile: profile).FamilyNames.Length)
        for incompatible in[]EmbedderProfile{readerChanged, promptChanged} {
            let service = DecisionService(HeadBundle.Heuristic(2), home: home, profile: incompatible)
            Assert.Empty(service.FamilyNames)
            Assert.Empty(Directory.GetFiles(directory, "*.invalid"))
            Assert.Equal(4, Directory.GetFiles(directory, "*.json").Length)
            Assert.Equal(
                "embedder_revision",
                Assert.Throws[ContractError](() -> service.CommitFamily(original.Family("linear")!!)).Code
            )
            let regression = (original.Family("ridge") as IRegressionFamily)!!
            Assert.Equal(
                "embedder_revision",
                Assert.Throws[ContractError](() -> service.RegressionAnswers(regression, [][]float32{[]float32{1, 0}}))
                    .Code
            )
        }
        Assert.Equal(4, DecisionService(HeadBundle.Heuristic(2), home: home, profile: profile).FamilyNames.Length)
    }

    @Fact
    public func OlderFittedIdentityWithoutReaderBindingRemainsUsableAndUnchanged() {
        let home = Fixture.TempDir()
        let profile = Profile()
        let vectors = [30][]float64
        let targets = [30]int32
        for i in 0 ... 30 {
            targets[i] = i % 2
            vectors[i] = if targets[i] == 0 {
                []float64{1, float64(i) / 100.0}
            } else {
                []float64{float64(i) / 100.0, 1}
            }
        }
        let tag = VectorTag(profile.Id, profile.Revision, "text-classification", 2)
        let family = LinearChoiceFamily.Fit(
            "old",
            tag,
            vectors,
            targets,
            []string{"a", "b"},
            [][]float32{[]float32{1, 0}, []float32{0, 1}},
            0,
            nil,
            nil,
            2
        )
        let identity = family.Identity
        let store = FamilyStore(Path.Combine(home, "registry", "families"))
        let manifest = store.Commit(family)
        Assert.True(Js.IsNull(manifest["embedding_profile"]))
        Assert.True(Js.IsNull(manifest["identity_format"]))
        let differentReader = EmbedderProfile(profile.Id, "other-reader", profile.Revision, 2, "other-prompt")
        let reloaded = DecisionService(HeadBundle.Heuristic(2), home: home, profile: differentReader).Family("old")!!
        Assert.Equal(identity, reloaded.Identity)
        Assert.True(Js.IsNull(reloaded.Report["embedding_profile"]))
        Assert.NotNull(Js.Str(reloaded.Report["training_sha256"]))
    }

    @Fact
    public func TamperedOrForgedEmbeddingProfilesCannotClaimVerifiedProvenance() {
        let home = Fixture.TempDir()
        let service = DecisionService(HeadBundle.Heuristic(2), home: home, profile: Profile())
        service.RegisterFamily("linear", TrainingBody("linear"))
        let family = (service.Family("linear") as LinearChoiceFamily)!!
        family.Report["embedding_profile"]!!["reader"] = "forged"
        Assert.Throws[InvalidOperationException](() -> family.Save(Path.Combine(home, "forged")))
        service.CommitFamily(family)
        let caller = service.Family("linear")!!
        Assert.True(Js.IsNull(caller.Report["embedding_profile"]))
        Assert.True(Js.IsNull(caller.Report["training_sha256"]))
        Assert.Null(service.FamilyLineageHead("linear"))

        service.RegisterFamily("linear", TrainingBody("linear"))
        let directory = Path.Combine(home, "registry", "families")
        let path = Path.Combine(directory, Hashing.Sha256Hex("linear") + ".json")
        let manifest = Js.Parse(File.ReadAllText(path))!!.AsObject()
        manifest["embedding_profile"]!!["reader"] = "forged"
        manifest["report"]!!["embedding_profile"]!!["reader"] = "forged"
        File.WriteAllText(path, CanonicalJson.Serialize(manifest))
        Assert.Null(DecisionService(HeadBundle.Heuristic(2), home: home, profile: Profile()).Family("linear"))
        Assert.Single(Directory.GetFiles(directory, "*.invalid"))
    }

    private func TrainingBody(form string) JsonObject {
        let examples = JsonArray()
        for i in 0 ... 30 {
            let row = JsonObject()
            row["state"] = if i % 2 == 0 {
                Js.FromVector([]float32{1, float32(i) / 100.0f})
            } else {
                Js.FromVector([]float32{float32(i) / 100.0f, 1})
            }
            if form == "linear" || form == "residual" {
                row["label"] = if i % 2 == 0 {
                    "a"
                } else {
                    "b"
                }
            } else {
                row["value"] = i % 2
            }
            Js.Add(examples, row)
        }
        let body = JsonObject()
        body["examples"] = examples
        body["form"] = form
        if form == "linear" || form == "residual" {
            body["options"] = Js.Parse("[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]")
            body["instructions_vec"] = Js.Parse("[1,0]")
            body["cv"] = Js.Parse("{\"folds\":2,\"max_epochs\":1}")
        } else {
            body["objective"] = "regress"
            body["target"] = "value"
            body["alphas"] = Js.Parse("[1]")
            body["gammas"] = Js.Parse("[1]")
            body["cv"] = Js.Parse("{\"folds\":2,\"repeats\":1}")
        }
        return body
    }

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

    @Fact
    public func FamilyLoadersRejectMalformedManifestsNonfiniteWeightsAndOverflow() {
        let dir = Fixture.TempDir()
        try {
            let tag = VectorTag("experimental:test", "0123456789abcdef0123456789abcdef01234567", "unit", 2)
            // LinearChoiceFamily.Load rejects mismatched dims, non-positive temp, duplicate labels, and NaN weights independently.
            let finiteWeights = []float64{1.0, 0.0, 0.0, 1.0, 0.0, 0.0}
            let validBasePath = Path.Combine(dir, "lin-valid")
            let validSha = FamilyArrays.WriteFloat64(validBasePath + LinearChoiceFamily.WeightsSuffix, finiteWeights)
            let validManifest = Js.Parse(
                "{\"name\":\"lin\",\"objective\":\"choice\",\"form\":\"linear\",\"labels\":[\"a\",\"b\"],\"options\":[[1,0],[0,1]],\"temperature\":1.0,\"calibrated\":false,\"report\":{},\"weights\":{\"classes\":2,\"dimensions\":2,\"sha256\":\"$validSha\"}}"
            )!!.AsObject()
            validManifest["tag"] = tag.ToJson()

            let badTemp = validManifest.DeepClone().AsObject()
            badTemp["temperature"] = 0.0
            Assert.Throws[InvalidDataException](() -> LinearChoiceFamily.Load(badTemp, validBasePath))

            let dupLabels = validManifest.DeepClone().AsObject()
            dupLabels["labels"] = Js.Parse("[\"a\",\"a\"]")
            Assert.Throws[InvalidDataException](() -> LinearChoiceFamily.Load(dupLabels, validBasePath))

            let badDims = validManifest.DeepClone().AsObject()
            badDims["weights"]!!["dimensions"] = 3
            Assert.Throws[InvalidDataException](() -> LinearChoiceFamily.Load(badDims, validBasePath))

            let nanWeights = []float64{Double.NaN, 0.0, 0.0, 0.0, 0.0, 0.0}
            let nanBasePath = Path.Combine(dir, "lin-nan")
            let nanSha = FamilyArrays.WriteFloat64(nanBasePath + LinearChoiceFamily.WeightsSuffix, nanWeights)
            let nanManifest = validManifest.DeepClone().AsObject()
            nanManifest["weights"]!!["sha256"] = nanSha
            Assert.Throws[InvalidDataException](() -> LinearChoiceFamily.Load(nanManifest, nanBasePath))

            // Finite float64 weights that overflow float32 must also be rejected.
            let hugeWeights = []float64{1e300, 0.0, 0.0, 1.0, 0.0, 0.0}
            let hugeBasePath = Path.Combine(dir, "lin-huge")
            let hugeSha = FamilyArrays.WriteFloat64(hugeBasePath + LinearChoiceFamily.WeightsSuffix, hugeWeights)
            let hugeManifest = validManifest.DeepClone().AsObject()
            hugeManifest["weights"]!!["sha256"] = hugeSha
            Assert.Throws[InvalidDataException](() -> LinearChoiceFamily.Load(hugeManifest, hugeBasePath))

            // RegressionFamily.Load rejects bad intercept shape, narrow coef width, missing extended predictors, and shape overflow.
            let regBase = Path.Combine(dir, "reg")
            let regSha = FamilyArrays.WriteFloat64(regBase + RegressionFamily.WeightsSuffix, []float64{1.0, 2.0})
            let badIntercept = Js.Parse(
                "{\"name\":\"reg\",\"objective\":\"regress\",\"form\":\"ridge\",\"extended\":false,\"inputs\":[],\"report\":{},\"head_scalars\":{\"offsets\":[-1.0,1.0],\"calibrated\":false},\"weights\":{\"arrays\":[{\"name\":\"coef\",\"shape\":[2]},{\"name\":\"intercept\",\"shape\":[0]}],\"sha256\":\"$regSha\"}}"
            )!!.AsObject()
            badIntercept["tag"] = tag.ToJson()
            Assert.Throws[InvalidDataException](() -> RegressionFamily.Load(badIntercept, regBase))

            let narrowCoef = Js.Parse(
                "{\"name\":\"reg\",\"objective\":\"regress\",\"form\":\"ridge\",\"extended\":false,\"inputs\":[],\"report\":{},\"head_scalars\":{\"offsets\":[-1.0,1.0],\"calibrated\":false},\"weights\":{\"arrays\":[{\"name\":\"coef\",\"shape\":[1]},{\"name\":\"intercept\",\"shape\":[1]}],\"sha256\":\"$regSha\"}}"
            )!!.AsObject()
            narrowCoef["tag"] = tag.ToJson()
            Assert.Throws[InvalidDataException](() -> RegressionFamily.Load(narrowCoef, regBase))

            let emptyBase = Path.Combine(dir, "reg-empty")
            let emptySha = FamilyArrays.WriteFloat64(emptyBase + RegressionFamily.WeightsSuffix, [0]float64)
            let missingExtRidge = Js.Parse(
                "{\"name\":\"reg\",\"objective\":\"regress\",\"form\":\"ridge\",\"extended\":true,\"inputs\":[],\"report\":{},\"head_scalars\":{\"offsets\":[-1.0,1.0],\"calibrated\":false},\"weights\":{\"arrays\":[],\"sha256\":\"$emptySha\"}}"
            )!!.AsObject()
            missingExtRidge["tag"] = tag.ToJson()
            Assert.Throws[InvalidDataException](() -> RegressionFamily.Load(missingExtRidge, emptyBase))

            let missingExtKernel = Js.Parse(
                "{\"name\":\"reg\",\"objective\":\"regress\",\"form\":\"kernel_ridge\",\"extended\":true,\"inputs\":[],\"report\":{},\"head_scalars\":{\"offsets\":[-1.0,1.0],\"calibrated\":false},\"weights\":{\"arrays\":[],\"sha256\":\"$emptySha\"}}"
            )!!.AsObject()
            missingExtKernel["tag"] = tag.ToJson()
            Assert.Throws[InvalidDataException](() -> RegressionFamily.Load(missingExtKernel, emptyBase))

            let overflowBase = Path.Combine(dir, "reg-overflow")
            let overflowSha = FamilyArrays.WriteFloat64(overflowBase + RegressionFamily.WeightsSuffix, []float64{0.0})
            let regOverflow = Js.Parse(
                "{\"name\":\"reg\",\"objective\":\"regress\",\"form\":\"ridge\",\"extended\":false,\"inputs\":[],\"report\":{},\"head_scalars\":{\"offsets\":[-1.0,1.0],\"calibrated\":false},\"weights\":{\"arrays\":[{\"name\":\"coef\",\"shape\":[65536,65536]},{\"name\":\"intercept\",\"shape\":[1]}],\"sha256\":\"$overflowSha\"}}"
            )!!.AsObject()
            regOverflow["tag"] = tag.ToJson()
            Assert.Throws[InvalidDataException](() -> RegressionFamily.Load(regOverflow, overflowBase))

            // ResidualChoiceFamily.Load rejects missing manifest fields with InvalidDataException instead of NRE.
            let scorer = ResidualChoiceScorer(true, 2, 2, 4)
            let residualBase = Path.Combine(dir, "res")
            SafeTensors.Write(residualBase + ".safetensors", scorer.ToTensors())
            let resTensors = scorer.ToTensors()
            resTensors.Sort((a, b) -> String.CompareOrdinal(a.Name, b.Name))
            let resRows = [resTensors.Count][]float32
            for i in 0 ... resTensors.Count {
                resRows[i] = resTensors[i].Data
            }
            let resSha = FamilyIdentity.Float32RowsSha(resRows)
            let resManifest = Js.Parse(
                "{\"objective\":\"choice\",\"form\":\"residual\",\"low_rank\":true,\"dimensions\":2,\"rank\":2,\"hidden\":4,\"sha256\":\"$resSha\"}"
            )!!.AsObject()
            resManifest["tag"] = tag.ToJson()
            Assert.Throws[InvalidDataException](
                () -> ResidualChoiceFamily.Load(resManifest, residualBase, HeadBundle.Heuristic(2).Head)
            )
        } finally {
            Directory.Delete(dir, true)
        }
    }
}
