package Hyperplane.Tests

import Hyperplane
import System
import System.IO
import System.Text.Json.Nodes
import Xunit

public class HeadTests {
    @RealHeadFact
    public func RealVenn1NativeAndDecisionsApiMatchGoldenAnswersWhenAvailable() {
        let directory = Environment.GetEnvironmentVariable("HYPERPLANE_VENN1_DIR")
        let bundle = HeadBundle.Load(directory!!)
        let fixture = Fixture.Load("venn1_decisions.json")
        let labels = []string{"alpha", "beta", "gamma", "delta", "epsilon"}
        let vectors = fixture["options"]!!.AsArray()
        let options = JsonArray()
        let table = JsonObject()
        table["q"] = Js.Clone(fixture["question"])
        let criteria = JsonObject()
        let levels = JsonArray()
        for i in 0 ... labels.Length {
            let option = JsonObject()
            option["label"] = labels[i]
            option["vector"] = Js.Clone(vectors[i])
            Js.Add(options, option)
            table["opt-$i"] = Js.Clone(vectors[i])
            criteria[labels[i]] = "opt-$i"
            Js.Add(levels, "opt-$i")
        }
        criteria["none"] = nil
        let service = DecisionService(bundle, TableEmbedder(table, 768))
        let questions = JsonObject()
        for item in fixture["answers"]!!.AsObject() {
            let question = JsonObject()
            question["type"] = if item.Key.StartsWith("choice") {
                "Choice"
            } else if item.Key.StartsWith("score") {
                "Score"
            } else {
                "Noul"
            }
            question["instructions_vec"] = Js.Clone(fixture["question"])
            question["options"] = Js.Clone(options)
            if item.Key == "score_custom" {
                question["scores"] = Js.Parse("[-2,-0.5,0,1.5,4]")
            }
            if item.Key == "choice_thr" {
                question["threshold"] = 0.99
            }
            if item.Key == "noul_thr" {
                question["threshold"] = 0.25
            }
            questions[item.Key] = question
        }
        let state = JsonObject()
        state["vector"] = Js.Clone(fixture["state"])
        let request = JsonObject()
        request["state"] = state
        request["questions"] = questions
        let answers = service.Decide(request)["answers"]!!.AsObject()
        for item in fixture["answers"]!!.AsObject() {
            Fixture.JsonClose(
                item.Value,
                answers[item.Key],
                []string{"family_identity", "family_provenance", "scorer_type", "scorer_identity"},
                tolerance: 1e-6
            )
        }
        let apiQuestions = JsonObject()
        apiQuestions["choice"] = Js.Parse("{\"type\":\"choice\",\"instructions\":\"q\"}")
        apiQuestions["choice"]!!["criteria"] = criteria
        apiQuestions["score"] = Js.Parse("{\"type\":\"score\",\"instructions\":\"q\"}")
        apiQuestions["score"]!!["criteria"] = levels
        apiQuestions["noul"] = Js.Parse(
            "{\"type\":\"noul\",\"instructions\":\"q\",\"criteria\":{\"false\":\"opt-0\",\"true\":\"opt-1\"}}"
        )
        let api = JsonObject()
        api["model"] = "venn-1"
        api["state"] = Js.Clone(state)
        api["questions"] = apiQuestions
        let actual = DecisionsApi.Decide(service, api)["answers"]!!.AsObject()
        Fixture.JsonClose(
            fixture["answers"]!!["choice"]!!["probabilities"],
            actual["choice"]!!["probabilities"],
            []string{},
            tolerance: 1e-6
        )
        Assert.Equal(
            Js.Num(fixture["answers"]!!["score_default"]!!["expected_score"])!!,
            Js.Num(actual["score"]!!["score"])!!,
            6
        )
        Assert.Equal(Js.Num(fixture["api_noul_probability"])!!, Js.Num(actual["noul"]!!["noul"])!!, 6)
    }

    private func TinyHead() CosineAbstentionHead -> CosineAbstentionHead.FromTensors(
        SafeTensors.Read(Fixture.Path("tiny_head.safetensors"))
    )

    @Fact
    public func PreparedQuestionMatchesTorchLogitsAndProbabilities() {
        let f = Fixture.Load("tiny_head.json")
        let head = TinyHead()
        Assert.Equal(8, head.Dimensions)
        Assert.Equal(6, head.Hidden)
        let prepared = head.Prepare(Fixture.Vec(f["question"]), Fixture.Mat(f["options"]), 1.3)
        let expectedOptions = Fixture.Mat64(f["prepared_options"])
        for i in 0 ... expectedOptions.Length {
            Fixture.Close(expectedOptions[i], VectorMath.ToFloat64(prepared.Options[i]), 1e-6)
        }
        let states = Fixture.Mat(f["states"])
        let logits = Fixture.Mat64(f["logits"])
        let probabilities = Fixture.Mat64(f["probabilities"])
        let actual = prepared.Probabilities(states)
        for r in 0 ... states.Length {
            Fixture.Close(logits[r], prepared.Logits(states[r]), 1e-5)
            Fixture.Close(probabilities[r], actual[r], 1e-5)
        }
    }

    @Fact
    public func TemperatureFitMatchesTorch() {
        let f = Fixture.Load("tiny_head.json")
        let targets = Js.Vector64(f["fit_targets"])!!
        let t = [targets.Length]int32
        for i in 0 ... t.Length {
            t[i] = int32(targets[i])
        }
        let fitted = TemperatureCalibration.Fit(Fixture.Mat64(f["logits"]), t)
        Assert.Equal(Js.Num(f["fit_temperature"])!!, fitted, 4)
    }

    @Fact
    public func SafeTensorsRoundTrip() {
        let head = TinyHead()
        let bytes = SafeTensors.Encode(head.ToTensors())
        let again = CosineAbstentionHead.FromTensors(SafeTensors.Parse(bytes))
        Assert.Equal(head.W1, again.W1)
        Assert.Equal(head.NoneIntercept, again.NoneIntercept, 6)
    }

    @Fact
    public func SafeTensorsRejectsOverflowFractionalAndMalformedHeaders() {
        let build = (headerJson string, payloadLength int32) -> {
            let header = System.Text.Encoding.UTF8.GetBytes(headerJson)
            let bytes = [8 + header.Length + payloadLength]byte
            System
                .Buffers
                .Binary
                .BinaryPrimitives
                .WriteUInt64LittleEndian(Span[byte](bytes, 0, 8), uint64(header.Length))
            Array.Copy(header, 0, bytes, 8, header.Length)
            return bytes
        }
        // Shape product overflow (2^32 * 2^32 wraps to 0 in unchecked int64).
        Assert.Throws[InvalidDataException](
            () -> SafeTensors.Parse(
                build("{\"t\":{\"dtype\":\"F32\",\"shape\":[4294967296,4294967296],\"data_offsets\":[0,0]}}", 0)
            )
        )
        // count * width overflow (2^61 + 1) * 8 == 8 in unchecked int64.
        Assert.Throws[InvalidDataException](
            () -> SafeTensors.Parse(
                build("{\"t\":{\"dtype\":\"F64\",\"shape\":[2305843009213693953],\"data_offsets\":[0,8]}}", 8)
            )
        )
        // End offset overflow in start + end.
        Assert.Throws[InvalidDataException](
            () -> SafeTensors.Parse(
                build("{\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,9223372036854775807]}}", 4)
            )
        )
        // Fractional shape and offset values must not silently truncate.
        Assert.Throws[InvalidDataException](
            () -> SafeTensors.Parse(build("{\"t\":{\"dtype\":\"F32\",\"shape\":[1.5],\"data_offsets\":[0,4]}}", 4))
        )
        Assert.Throws[InvalidDataException](
            () -> SafeTensors.Parse(build("{\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4.5]}}", 8))
        )
        // Unaligned byte range for F32 (5 % 4 != 0).
        Assert.Throws[InvalidDataException](
            () -> SafeTensors.Parse(build("{\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,5]}}", 8))
        )
        // Duplicate header keys, duplicate spec keys, and invalid JSON throw InvalidDataException.
        Assert.Throws[InvalidDataException](
            () -> SafeTensors.Parse(
                build(
                    "{\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
                    4
                )
            )
        )
        Assert.Throws[InvalidDataException](
            () -> SafeTensors.Parse(
                build("{\"t\":{\"dtype\":\"F32\",\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", 4)
            )
        )
        Assert.Throws[InvalidDataException](() -> SafeTensors.Parse(build("{", 0)))

        // Encode validates shape/data length, negative dims, duplicate names, and reserved __metadata__.
        Assert.Throws[ArgumentException](
            () -> SafeTensors.Encode([]SafeTensor{SafeTensor("w", []int64{2, 2}, []float32{1, 2})})
        )
        Assert.Throws[ArgumentException](
            () -> SafeTensors.Encode([]SafeTensor{SafeTensor("w", []int64{-1}, []float32{})})
        )
        Assert.Throws[ArgumentException](
            () -> SafeTensors.Encode(
                []SafeTensor{SafeTensor("w", []int64{1}, []float32{1}), SafeTensor("w", []int64{1}, []float32{2})}
            )
        )
        Assert.Throws[ArgumentException](
            () -> SafeTensors.Encode([]SafeTensor{SafeTensor("__metadata__", []int64{1}, []float32{1})})
        )

        // Valid zero-length tensors round-trip cleanly regardless of zero position, preserving int64 dims > 2^53.
        let empty = SafeTensors.Parse(
            SafeTensors.Encode(
                []SafeTensor{
                    SafeTensor("empty", []int64{0, 9007199254740993L}, []float32{}),
                    SafeTensor("trailing-zero", []int64{4294967296L, 4294967296L, 0L}, []float32{})
                }
            )
        )
        Assert.Empty(empty["empty"].Data)
        Assert.Equal([]int64{0, 9007199254740993L}, empty["empty"].Shape)
        Assert.Empty(empty["trailing-zero"].Data)
        Assert.Equal([]int64{4294967296L, 4294967296L, 0L}, empty["trailing-zero"].Shape)
    }

    @Fact
    public func HeuristicHeadHasConstantNoneLogit() {
        let bundle = HeadBundle.Heuristic(4)
        Assert.True(bundle.IsHeuristic)
        let service = DecisionService(bundle, DeterministicEmbedder(4))
        Assert.Null(service.HeadDirectory)
        Assert.Null(service.HeadConfigSha256)
        Assert.Null(service.HeadWeightsSha256)
        let prepared = bundle.Head.Prepare(
            []float32{1, 0, 0, 0},
            []([]float32){[]float32{1, 0, 0, 0}, []float32{0, 1, 0, 0}}
        )
        let logits = prepared.Logits([]float32{1, 0, 0, 0})
        Assert.Equal(HeadBundle.BaselineNoneLogitDefault / HeadBundle.BaselineTemperatureDefault, logits[2], 9)
        Assert.True(logits[0] > logits[1])

        // PreparedQuestion validates state dimensions, HeadBundle validates temperatures, and FromTensors rejects bad tensors.
        Assert.Throws[ArgumentException](() -> prepared.Logits([]float32{1, 0}))
        Assert.Throws[ArgumentException](() -> prepared.NoneLogit([]float32{1, 0}))
        Assert.Throws[ArgumentException](() -> HeadBundle(nil, bundle.Head, 0.0, 0.5, 0.0, true))
        Assert.Throws[ArgumentException](() -> HeadBundle(nil, bundle.Head, 1.0, -0.5, 0.0, true))
        Assert.Throws[ArgumentException](() -> HeadBundle(nil, bundle.Head, 1.0, 0.5, Double.NaN, true))
        let badTempTensors = SafeTensors.Parse(SafeTensors.Encode(bundle.Head.ToTensors()))
        badTempTensors["temperature"] = SafeTensor("temperature", []int64{0}, [0]float32)
        Assert.Throws[InvalidDataException](() -> CosineAbstentionHead.FromTensors(badTempTensors))
        let nanWeightTensors = SafeTensors.Parse(SafeTensors.Encode(bundle.Head.ToTensors()))
        nanWeightTensors["none.0.weight"].Data[0] = Single.NaN
        Assert.Throws[InvalidDataException](() -> CosineAbstentionHead.FromTensors(nanWeightTensors))
        // Mismatched W1 shape vs data length must fail before allocating W1.
        let giantEmptyW1 = SafeTensors.Parse(SafeTensors.Encode(bundle.Head.ToTensors()))
        giantEmptyW1["none.0.weight"] = SafeTensor("none.0.weight", []int64{16384, 65536}, [0]float32)
        Assert.Throws[InvalidDataException](() -> CosineAbstentionHead.FromTensors(giantEmptyW1))
        // Clone must reject a mutated non-finite NoneIntercept.
        let mutated = bundle.Head.Clone()
        mutated.NoneIntercept = Double.NaN
        Assert.Throws[ArgumentException](() -> mutated.Clone())
    }

    @Fact
    public func SimdDotAndPreparedQuestionNoneLogitMatchScalarReference() {
        let rng = Random(42)
        for len in[]int32{0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 33, 129, 768} {
            let a = [len]float32
            let b = [len]float32
            var expected = 0.0
            for i in 0 ... len {
                a[i] = float32(rng.NextDouble() * 2.0 - 1.0)
                b[i] = float32(rng.NextDouble() * 2.0 - 1.0)
                expected += float64(a[i]) * float64(b[i])
            }
            Assert.Equal(expected, VectorMath.Dot(a, b), 11)
        }
        for dims in[]int32{1, 7, 33, 64} {
            let hidden = 13
            let head = CosineAbstentionHead(0.35, -0.2, dims, hidden)
            for i in 0 ... head.W1.Length {
                head.W1[i] = float32((rng.NextDouble() - 0.5) * 0.4)
            }
            for j in 0 ... hidden {
                head.B1[j] = float32((rng.NextDouble() - 0.5) * 0.2)
                head.W2[j] = float32((rng.NextDouble() - 0.5) * 0.3)
            }
            head.B2 = 0.15F
            let q = [dims]float32
            let o0 = [dims]float32
            let o1 = [dims]float32
            let state = [dims]float32
            for i in 0 ... dims {
                q[i] = float32(rng.NextDouble() - 0.5)
                o0[i] = float32(rng.NextDouble() - 0.5)
                o1[i] = float32(rng.NextDouble() - 0.5)
                state[i] = float32(rng.NextDouble() - 0.5)
            }
            let unitState = VectorMath.Normalize(state)
            let prepared = head.Prepare(q, []([]float32){o0, o1})
            let width = 2 * dims
            var expectedNone = head.NoneIntercept + float64(head.B2)
            for j in 0 ... hidden {
                var h = float64(head.B1[j])
                for i in 0 ... dims {
                    h += float64(head.W1[j * width + dims + i]) * float64(prepared.Question[i])
                }
                for i in 0 ... dims {
                    h += float64(head.W1[j * width + i]) * float64(unitState[i])
                }
                expectedNone += float64(head.W2[j]) * Prob.Gelu(h)
            }
            Assert.Equal(expectedNone, prepared.NoneLogit(unitState), 11)
        }
    }

    @Fact
    public func LoadedHeadProvenanceTracksVerifiedInferenceSnapshot() {
        let dir = Path.Combine(Directory.GetCurrentDirectory(), "head-provenance-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(dir)
        let previous = Environment.GetEnvironmentVariable("HYPERPLANE_HEAD_DIR")
        try {
            let config = "{\"reader\":{\"id\":\"${Venn1.ReaderId}\",\"revision\":\"${Venn1.ReaderRevision}\",\"dimensions\":768},\"baseline\":{\"temperature\":0.5,\"none_logit\":0.1},\"choice_temperature\":1.2}"
            File.WriteAllText(Path.Combine(dir, "config.json"), config)
            let head = CosineAbstentionHead(0.5, 0.1, 768, 2)
            head.W2[0] = 0.5F
            SafeTensors.Write(Path.Combine(dir, "universal.safetensors"), head.ToTensors())
            let configHash = Hashing.Sha256File(Path.Combine(dir, "config.json"))
            let weightHash = Hashing.Sha256File(Path.Combine(dir, "universal.safetensors"))
            File.WriteAllText(
                Path.Combine(dir, "manifest.json"),
                "{\"sha256\":{\"config.json\":\"$configHash\",\"universal.safetensors\":\"$weightHash\"}}"
            )
            let relative = Path.GetRelativePath(Directory.GetCurrentDirectory(), dir)
            let bundle = HeadBundle.Load(relative)
            let wrong = DeterministicEmbedder(Venn1.Dimensions)
            let error = Assert.Throws[ContractError](() -> DecisionService(bundle, wrong))
            Assert.Equal("head_profile", error.Code)
            Assert.Throws[ContractError](() -> DecisionService(bundle, profile: Venn1.Profile.copy(Prompt: "query")))
            Assert.NotNull(DecisionService(HeadBundle.Heuristic(), wrong))
            let service = DecisionService(bundle)
            Assert.Equal(Path.GetFullPath(dir), service.HeadDirectory)
            Assert.Equal(configHash, service.HeadConfigSha256)
            Assert.Equal(weightHash, service.HeadWeightsSha256)
            Environment.SetEnvironmentVariable("HYPERPLANE_HEAD_DIR", dir)
            let resolved = DecisionService(HeadBundle.Resolve())
            Assert.Equal(service.HeadDirectory, resolved.HeadDirectory)
            Assert.Equal(weightHash, resolved.HeadWeightsSha256)
            Assert.Equal(weightHash, DecisionService(HeadBundle.Resolve(relative, false)).HeadWeightsSha256)
            let home = Path.Combine(dir, "home")
            Assert.Equal(weightHash, DecisionService(HeadBundle.Load(dir), nil, home).HeadWeightsSha256)
            Assert.Equal(weightHash, DecisionService(HeadBundle.Load(dir), nil, home).HeadWeightsSha256)
            Environment.SetEnvironmentVariable("HYPERPLANE_HEAD_DIR", "")
            Assert.Null(DecisionService(HeadBundle.Resolve()).HeadWeightsSha256)
            Assert.Throws[FileNotFoundException](() -> HeadBundle.Resolve(nil, false))
            let copy = HeadBundle(
                bundle.Directory,
                bundle.Head.Clone(),
                bundle.ChoiceTemperature,
                bundle.BaselineTemperature,
                bundle.BaselineNoneLogit,
                false
            )
            Assert.Null(DecisionService(copy).HeadDirectory)
            bundle.Head.W2[0] = 0.75F
            let changed = DecisionService(bundle)
            Assert.Null(changed.HeadDirectory)
            Assert.Null(changed.HeadConfigSha256)
            Assert.Null(changed.HeadWeightsSha256)
            Assert.Equal(weightHash, service.HeadWeightsSha256)
            File.WriteAllText(Path.Combine(dir, "config.json"), "{}")
            Assert.Equal(configHash, service.HeadConfigSha256)
            Assert.Throws[InvalidDataException](() -> HeadBundle.Load(dir))
            File.WriteAllText(Path.Combine(dir, "config.json"), config)
            File.WriteAllText(Path.Combine(dir, "manifest.json"), "{\"sha256\":{\"config.json\":\"$configHash\"}}")
            Assert.Throws[InvalidDataException](() -> HeadBundle.Load(dir))
        } finally {
            Environment.SetEnvironmentVariable("HYPERPLANE_HEAD_DIR", previous)
            Directory.Delete(dir, true)
        }
    }

    @Fact
    public func HeadBundleRejectsTamperedArtifacts() {
        let dir = Fixture.TempDir()
        File.WriteAllText(Path.Combine(dir, "config.json"), "{}")
        File.WriteAllText(Path.Combine(dir, "manifest.json"), "{\"sha256\":{\"config.json\":\"00\"}}")
        Assert.Throws[InvalidDataException](() -> HeadBundle.Verify(dir))
        File.WriteAllText(Path.Combine(dir, "manifest.json"), "{\"sha256\":{\"../x\":\"00\"}}")
        Assert.Throws[InvalidDataException](() -> HeadBundle.Verify(dir))
        Directory.Delete(dir, true)
    }

    @RealHeadFact
    public func RealVenn1HeadLoadsWhenAvailable() {
        let dir = Environment.GetEnvironmentVariable("HYPERPLANE_VENN1_DIR")
        let bundle = HeadBundle.Load(dir!!)
        Assert.Equal(768, bundle.Head.Dimensions)
        Assert.Equal(512, bundle.Head.Hidden)
        Assert.False(bundle.IsHeuristic)
        let service = DecisionService(bundle)
        Assert.Equal(Path.GetFullPath(dir!!), service.HeadDirectory)
        Assert.Equal(Venn1.HeadConfigSha256, service.HeadConfigSha256)
        Assert.Equal(Venn1.HeadSha256, service.HeadWeightsSha256)
        Assert.Equal(HeadBundle.ChoiceTemperatureDefault, bundle.ChoiceTemperature, 12)
        let f = Fixture.Load("venn1_head.json")
        let prepared = bundle.Head.Prepare(Fixture.Vec(f["question"]), Fixture.Mat(f["options"]))
        let states = Fixture.Mat(f["states"])
        let logits = Fixture.Mat64(f["logits"])
        for r in 0 ... states.Length {
            Fixture.Close(logits[r], prepared.Logits(states[r]), 1e-4)
        }
    }
}
