package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.IO
import System.Text.Json.Nodes
import Xunit

public class ResidualFamilyTests {
    @Fact
    public func FitParallelismPreservesPersistedWeights() {
        let (states, labels, options, question) = Synthetic(48, 12, 4, 5)
        let head = CosineAbstentionHead(0.5, 0.0, 12, 8)
        let dir = Path.Combine(Environment.CurrentDirectory, "fit-parallel-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(dir)
        try {
            var expected[]?byte = nil
            for degree in[]int32{1, 2, Math.Max(3, Environment.ProcessorCount)} {
                let family = ResidualChoiceFamily.Fit(
                    "same",
                    Tag(12),
                    head,
                    question,
                    states,
                    labels,
                    Names(4),
                    options,
                    seed: 3,
                    folds: 2,
                    maxEpochs: 2,
                    fitOptions: FitOptions(degree)
                )
                let path = Path.Combine(dir, "$degree")
                family.Save(path)
                let bytes = File.ReadAllBytes(path + ".safetensors")
                if let baseline = expected {
                    Assert.Equal(baseline, bytes)
                } else {
                    expected = bytes
                }
            }
        } finally {
            Directory.Delete(dir, true)
        }
    }

    @Fact
    public func DirectResidualFitRejectsOverlapsAndGroupsSpanningSlices() {
        let states = [30][]float32
        let labels = [30]int32
        let groups = [30]string
        for i in 0 ... states.Length {
            states[i] = []float32{float32(i + 1), 1}
            labels[i] = i % 2
            groups[i] = "group-$i"
        }
        let options = [][]float32{[]float32{1, 0}, []float32{0, 1}}
        let head = HeadBundle.Heuristic(2).Head
        let names = []string{"a", "b"}
        let train = [20]int32
        for i in 0 ... train.Length {
            train[i] = i
        }
        let overlap = FamilySplit(train, []int32{}, []int32{0, 1, 2})
        Assert.Equal(
            "family_split",
            Assert.Throws[ContractError](
                () -> ResidualChoiceFamily.Fit(
                    "overlap",
                    Tag(2),
                    head,
                    options[0],
                    states,
                    labels,
                    names,
                    options,
                    split: overlap
                )
            )
                .Code
        )
        let split = FamilySplit(train, []int32{20, 21, 22, 23}, []int32{24, 25, 26, 27, 28, 29})
        groups[20] = groups[0]
        Assert.Equal(
            "family_split",
            Assert.Throws[ContractError](
                () -> ResidualChoiceFamily.Fit(
                    "leak",
                    Tag(2),
                    head,
                    options[0],
                    states,
                    labels,
                    names,
                    options,
                    split: split,
                    groups: groups
                )
            )
                .Code
        )
    }

    private func Tag(dims int32) VectorTag -> VectorTag(
        "experimental:test",
        "0123456789abcdef0123456789abcdef01234567",
        "unit",
        dims
    )

    private func FixtureHead(f JsonObject) CosineAbstentionHead {
        let u = f["universal"]!!.AsObject()
        let d = Js.Int(f["dimensions"])!!
        let hu = Js.Int(f["universal_hidden"])!!
        let t = Fixture.Vec64(u["temperature"])[0]
        let intercept = Fixture.Vec64(u["none_intercept"])[0]
        let head = CosineAbstentionHead(t, intercept * t, d, hu)
        head.NoneIntercept = intercept
        Array.Copy(Fixture.Vec(u["none.0.weight"]), head.W1, head.W1.Length)
        Array.Copy(Fixture.Vec(u["none.0.bias"]), head.B1, head.B1.Length)
        Array.Copy(Fixture.Vec(u["none.2.weight"]), head.W2, head.W2.Length)
        head.B2 = Fixture.Vec(u["none.2.bias"])[0]
        return head
    }

    private func FixtureScorer(f JsonObject, variant string) ResidualChoiceScorer {
        let v = f["variants"]!![variant]!!.AsObject()
        let sc = ResidualChoiceScorer(
            variant == "bilinear",
            Js.Int(f["dimensions"])!!,
            Js.Int(f["rank"])!!,
            Js.Int(f["hidden"])!!
        )
        let names = sc.ParameterNames
        let ps = sc.Parameters
        for i in 0 ... names.Length {
            let values = Fixture.Vec64(v["params"]!![names[i]])
            Assert.Equal(ps[i].Length, values.Length)
            Array.Copy(values, ps[i], values.Length)
        }
        return sc
    }

    private func FixtureEpisodes(f JsonObject) Episodes {
        let opts = Js.Arr(f["options"])!!
        let masks = Js.Arr(f["mask"])!!
        let options = [opts.Count][]int32
        let mask = [opts.Count][]bool
        for i in 0 ... opts.Count {
            let o = Fixture.Vec64(opts[i])
            let m = Js.Arr(masks[i])!!
            options[i] = [o.Length]int32
            mask[i] = [o.Length]bool
            for j in 0 ... o.Length {
                options[i][j] = int32(o[j])
                mask[i][j] = Js.Bool(m[j])!!
            }
        }
        return Episodes(Ints(f["rows"]), options, mask, Ints(f["targets"]), options[0].Length)
    }

    private func Ints(node JsonNode?)[]int32 {
        let v = Fixture.Vec64(node)
        let r = [v.Length]int32
        for i in 0 ... v.Length {
            r[i] = int32(v[i])
        }
        return r
    }

    @Fact
    public func ForwardAndGradientsMatchTorch() {
        let f = Fixture.Load("residual.json")
        let head = FixtureHead(f)
        let question = Fixture.Vec(f["question"])
        let optionVectors = Fixture.Mat(f["option_vectors"])
        let states = Fixture.Mat(f["states"])
        let episodes = FixtureEpisodes(f)
        let weights = Fixture.Vec64(f["weights"])
        for variant in[]string{"bilinear", "mlp"} {
            let v = f["variants"]!![variant]!!.AsObject()
            let sc = FixtureScorer(f, variant)
            let batch = sc.Evaluate(head, question, optionVectors, states, episodes, weights, true)
            let expected = Fixture.Mat64(v["logits"])
            for i in 0 ... expected.Length {
                Fixture.Close(expected[i], batch.Logits[i], 1e-6)
            }
            Assert.Equal(Js.Num(v["loss"])!!, batch.Loss, 6)
            let grads = batch.Gradients!!
            let names = sc.ParameterNames
            for i in 0 ... names.Length {
                Fixture.Close(Fixture.Vec64(v["grads"]!![names[i]]), grads[i], 1e-6)
            }
        }
    }

    @Fact
    public func BoundQuestionMatchesTorch() {
        let f = Fixture.Load("residual.json")
        let head = FixtureHead(f)
        let question = Fixture.Vec(f["question"])
        let optionVectors = Fixture.Mat(f["option_vectors"])
        let states = Fixture.Mat(f["states"])
        let names = []string{"a", "b", "c", "d", "e"}
        let bound = Ints(f["bound"])
        let labels = [bound.Length]string
        let options = [bound.Length][]float32
        for i in 0 ... bound.Length {
            labels[i] = names[bound[i]]
            options[i] = optionVectors[bound[i]]
        }
        for variant in[]string{"bilinear", "mlp"} {
            let family = ResidualChoiceFamily(
                "fixture",
                Tag(states[0].Length),
                FixtureScorer(f, variant),
                head,
                question,
                names,
                optionVectors,
                1.0,
                false,
                false,
                JsonObject()
            )
            let scorer = family.Bind(question, labels, options)
            let expected = Fixture.Mat64(f["variants"]!![variant]!!["bound_logits"])
            for r in 0 ... states.Length {
                Fixture.Close(expected[r], scorer.Logits(states[r]), 1e-5)
            }
        }
    }

    // Each class's states sit near the *next* class's option vector, so the universal head is systematically wrong.
    private func Synthetic(n int32, d int32, classes int32, seed int64)([][]float32, []int32, [][]float32, []float32) {
        let rng = Rng(seed)
        let directions = [classes][]float32
        let options = [classes][]float32
        for c in 0 ... classes {
            directions[c] = Gaussian(rng, d, 1.0)
        }
        for c in 0 ... classes {
            options[c] = VectorMath.Normalize(directions[(c + 1) % classes])
        }
        let states = [n][]float32
        let labels = [n]int32
        for i in 0 ... n {
            let label = i % classes
            let noise = Gaussian(rng, d, 0.35)
            let unit = VectorMath.Normalize(directions[label])
            for j in 0 ... d {
                noise[j] += unit[j]
            }
            states[i] = VectorMath.Normalize(noise)
            labels[i] = label
        }
        return (states, labels, options, VectorMath.Normalize(Gaussian(rng, d, 1.0)))
    }

    private func Gaussian(rng Rng, d int32, scale float64)[]float32 {
        let v = [d]float32
        for j in 0 ... d {
            v[j] = float32(rng.NextNormal() * scale)
        }
        return v
    }

    private func Accuracy(scorer IChoiceScorer, states[][]float32, labels[]int32) float64 {
        var hits = 0
        for i in 0 ... states.Length {
            if Prob.ArgMax(scorer.Logits(states[i])) == labels[i] {
                hits += 1
            }
        }
        return float64(hits) / float64(states.Length)
    }

    private func Names(classes int32)[]string {
        let r = [classes]string
        for c in 0 ... classes {
            r[c] = "label$c"
        }
        return r
    }

    private func FitSmall(n int32, maxEpochs int32, folds int32)(
        ResidualChoiceFamily,
        [][]float32,
        []int32,
        CosineAbstentionHead
    ) {
        let d = 12
        let classes = 4
        let (states, labels, options, question) = Synthetic(n, d, classes, 5)
        let head = CosineAbstentionHead(0.5, 0.0, d, 8)
        let family = ResidualChoiceFamily.Fit(
            "toy",
            Tag(d),
            head,
            question,
            states,
            labels,
            Names(classes),
            options,
            0,
            nil,
            nil,
            folds,
            maxEpochs
        )
        let (testStates, testLabels, _, _) = Synthetic(200, d, classes, 5)
        return (family, testStates, testLabels, head)
    }

    @Fact
    public func FitBilinearBeatsUniversalHead() {
        let (family, states, labels, head) = FitSmall(160, 12, 3)
        Assert.Equal("rank16_bilinear", Js.Str(family.Report["scorer"]))
        let names = family.Labels
        let universal = Accuracy(head.Prepare(family.Question, family.OptionVectors), states, labels)
        let learned = Accuracy(family.Bind(family.Question, names, family.OptionVectors), states, labels)
        Assert.True(learned > universal + 0.3, "learned $learned vs universal $universal")
        Assert.True(learned > 0.6, "learned $learned")
        let report = family.Report
        Assert.Equal(160, Js.Int(report["examples"]))
        Assert.NotNull(report["settings"]!!["weight_decay"])
        Assert.Equal(12, Js.Arr(report["cv_loss_by_weight_decay"]!!["0.01"])!!.Count)
        Assert.Equal(2, Js.Arr(report["k2_gain_ci95"])!!.Count)
        Assert.False(family.K2Fallback)
        Assert.True(Js.Num(report["cv_accuracy"])!!> 0.5)
        // ResidualQuestion.Logits rejects mismatched state dimensions.
        let bound = family.Bind(family.Question, names, family.OptionVectors)
        Assert.Throws[ArgumentException](() -> bound.Logits([]float32{1, 0}))
    }

    @Fact
    public func FitValidatesPatienceFoldsClassWeightsAndClampsUngroupedFolds() {
        let (states, labels, options, question) = Synthetic(10, 4, 2, 11)
        let head = CosineAbstentionHead(0.5, 0.0, 4, 4)
        let names = Names(2)

        Assert.Equal(
            "family_cv",
            Assert.Throws[ContractError](
                () -> ResidualChoiceFamily.Fit(
                    "bad",
                    Tag(4),
                    head,
                    question,
                    states,
                    labels,
                    names,
                    options,
                    maxEpochs: 2,
                    patience: 0
                )
            )
                .Code
        )
        Assert.Equal(
            "family_cv",
            Assert.Throws[ContractError](
                () -> ResidualChoiceFamily.Fit(
                    "bad",
                    Tag(4),
                    head,
                    question,
                    states,
                    labels,
                    names,
                    options,
                    folds: 1,
                    maxEpochs: 2
                )
            )
                .Code
        )
        let badClassKey = Dictionary[int32, float64]()
        badClassKey[99] = 1.0
        Assert.Equal(
            "family_weights",
            Assert.Throws[ContractError](
                () -> ResidualChoiceFamily.Fit(
                    "bad",
                    Tag(4),
                    head,
                    question,
                    states,
                    labels,
                    names,
                    options,
                    maxEpochs: 2,
                    classWeights: badClassKey
                )
            )
                .Code
        )
        let badClassWeight = Dictionary[int32, float64]()
        badClassWeight[0] = -1.0
        Assert.Equal(
            "family_weights",
            Assert.Throws[ContractError](
                () -> ResidualChoiceFamily.Fit(
                    "bad",
                    Tag(4),
                    head,
                    question,
                    states,
                    labels,
                    names,
                    options,
                    maxEpochs: 2,
                    classWeights: badClassWeight
                )
            )
                .Code
        )

        // With 4 ungrouped train rows and folds=5, k must clamp to 4 instead of emitting an empty 5th fold.
        let split = FamilySplit([]int32{0, 1, 2, 3}, []int32{4, 5, 6, 7}, []int32{8, 9})
        let fitted = ResidualChoiceFamily.Fit(
            "clamped",
            Tag(4),
            head,
            question,
            states,
            labels,
            names,
            options,
            seed: 0,
            split: split,
            folds: 5,
            maxEpochs: 2
        )
        Assert.StartsWith("4-fold", Js.Str(fitted.Report["settings"]!!["chosen_by"])!!)
    }

    @Fact
    public func FitMlpBeatsUniversalHead() {
        let (family, states, labels, head) = FitSmall(1000, 6, 2)
        Assert.Equal("residual_mlp_hidden64", Js.Str(family.Report["scorer"]))
        let universal = Accuracy(head.Prepare(family.Question, family.OptionVectors), states, labels)
        let learned = Accuracy(family.Bind(family.Question, family.Labels, family.OptionVectors), states, labels)
        Assert.True(learned > universal + 0.05, "learned $learned vs universal $universal")
    }

    @Fact
    public func BindSubsetAndSaveLoadRoundTrip() {
        let f = Fixture.Load("residual.json")
        let head = FixtureHead(f)
        let question = Fixture.Vec(f["question"])
        let optionVectors = Fixture.Mat(f["option_vectors"])
        let states = Fixture.Mat(f["states"])
        let names = []string{"a", "b", "c", "d", "e"}
        let scorer = FixtureScorer(f, "mlp")
        scorer.Parameters[0][0] += 1e-10
        let report = JsonObject()
        report["scorer"] = scorer.Kind
        let family = ResidualChoiceFamily(
            "fixture",
            Tag(states[0].Length),
            scorer,
            head,
            question,
            names,
            optionVectors,
            1.25,
            true,
            false,
            report
        )
        let initialIdentity = family.Identity
        let originalParameter = scorer.Parameters[0][0]
        scorer.Parameters[0][0] += 1e-10
        Assert.NotEqual(initialIdentity, family.Identity)
        scorer.Parameters[0][0] = originalParameter
        let originalTemperature = head.Temperature
        head.Temperature += 0.000001
        Assert.NotEqual(initialIdentity, family.Identity)
        head.Temperature = originalTemperature
        Assert.Equal(initialIdentity, family.Identity)
        let subset = family.Bind(question, []string{"e", "b"}, [][]float32{optionVectors[4], optionVectors[1]})
        Assert.Equal(3, subset.Logits(states[0]).Length)
        Assert.Throws[ContractError](() -> family.Bind(question, []string{"zzz"}, [][]float32{optionVectors[0]}))
        let changed = [optionVectors[0].Length]float32
        Array.Copy(optionVectors[0], changed, changed.Length)
        changed[0] += 0.01f
        Assert.Throws[ContractError](() -> family.Bind(question, []string{"a"}, [][]float32{changed}))
        let dir = Fixture.TempDir()
        let basePath = Path.Combine(dir, "family")
        let manifest = family.Save(basePath)
        Assert.Equal("residual", Js.Str(manifest["form"]))
        Assert.Equal("choice", Js.Str(manifest["objective"]))
        let reread = JsonNode.Parse(Js.Write(manifest))!!.AsObject()
        let loaded = ResidualChoiceFamily.Load(reread, basePath)
        Assert.Equal(family.Identity, loaded.Identity)
        Assert.Equal(1.25, loaded.Temperature)
        Assert.True(loaded.Calibrated)
        Assert.Equal(names, loaded.Labels)
        let a = family.Bind(
            question,
            []string{"d", "a", "c"},
            [][]float32{optionVectors[3], optionVectors[0], optionVectors[2]}
        )
        let b = loaded.Bind(
            question,
            []string{"d", "a", "c"},
            [][]float32{optionVectors[3], optionVectors[0], optionVectors[2]}
        )
        for s in states {
            Assert.Equal(a.Logits(s), b.Logits(s))
        }
        let path = basePath + ".safetensors"
        let bytes = File.ReadAllBytes(path)
        bytes[bytes.Length - 3] = uint8(bytes[bytes.Length - 3] ^ uint8(0x40))
        File.WriteAllBytes(path, bytes)
        Assert.Throws[InvalidDataException](() -> ResidualChoiceFamily.Load(reread, basePath))
        Directory.Delete(dir, true)
    }
}
