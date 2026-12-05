package Hyperplane.Tests

import Hyperplane
import System
import System.IO
import System.Text.Json.Nodes
import System.Threading
import Xunit

public class LinearFamilyTests {
    @Fact
    public func FitParallelismPreservesPersistedWeights() {
        let (x, y, options) = Clusters(10, 4)
        let dir = Path.Combine(Environment.CurrentDirectory, "fit-parallel-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(dir)
        try {
            var expected[]?byte = nil
            for degree in[]int32{1, 2, Math.Max(3, Environment.ProcessorCount)} {
                let family = LinearChoiceFamily.Fit(
                    "same",
                    Tag(8),
                    x,
                    y,
                    Names(),
                    options,
                    3,
                    folds: 3,
                    cs: Cs(),
                    fitOptions: FitOptions(degree)
                )
                let path = Path.Combine(dir, "$degree")
                family.Save(path)
                let bytes = File.ReadAllBytes(path + LinearChoiceFamily.WeightsSuffix)
                if let baseline = expected {
                    Assert.Equal(baseline, bytes)
                } else {
                    expected = bytes
                }
            }
        } finally {
            Directory.Delete(dir, true)
        }
        Assert.Throws[ArgumentOutOfRangeException](() -> FitOptions(0))
        Assert.Throws[ArgumentOutOfRangeException](() -> FitOptions(-2))
        using let cancelled = CancellationTokenSource()
        cancelled.Cancel()
        Assert.Throws[OperationCanceledException](
            () -> LinearChoiceFamily.Fit(
                "cancelled",
                Tag(8),
                x,
                y,
                Names(),
                options,
                cancellationToken: cancelled.Token,
                fitOptions: FitOptions(1)
            )
        )
        let body = JsonObject()
        body["max_degree_of_parallelism"] = 0
        let service = DecisionService()
        Assert.Equal("family_cv", Assert.Throws[ContractError](() -> service.RegisterFamily("invalid", body)).Code)
        body["max_degree_of_parallelism"] = 1.5
        Assert.Equal("family_cv", Assert.Throws[ContractError](() -> service.RegisterFamily("invalid", body)).Code)
    }

    @Fact
    public func IdentityChangesWithSeedSplitWeightsAndOptions() {
        let (x, y, options) = Clusters(12, 4)
        let names = Names()
        let baseline = LinearChoiceFamily.Fit(
            "a",
            Tag(8),
            x,
            y,
            names,
            options,
            3,
            nil,
            nil,
            3,
            nil,
            nil,
            []float64{1.0}
        )
        let repeated = LinearChoiceFamily.Fit(
            "b",
            Tag(8),
            x,
            y,
            names,
            options,
            3,
            nil,
            nil,
            3,
            nil,
            nil,
            []float64{1.0}
        )
        Assert.Equal(baseline.Identity, repeated.Identity)
        let manual = LinearChoiceFamily(
            "manual",
            Tag(8),
            names,
            options,
            baseline.W,
            baseline.B,
            baseline.Temperature,
            baseline.Calibrated,
            baseline.Report
        )
        Assert.Null(Js.Str(manual.Report["training_sha256"]))
        Assert.NotEqual(baseline.Identity, manual.Identity)
        let seeded = LinearChoiceFamily.Fit("a", Tag(8), x, y, names, options, 4, nil, nil, 3, nil, nil, []float64{1.0})
        Assert.NotEqual(baseline.Identity, seeded.Identity)
        let split = FamilyMath.SplitLabels(y, 3)
        let partitioned = LinearChoiceFamily.Fit(
            "a",
            Tag(8),
            x,
            y,
            names,
            options,
            3,
            split,
            nil,
            3,
            nil,
            nil,
            []float64{1.0}
        )
        Assert.NotEqual(baseline.Identity, partitioned.Identity)
        let rowWeights = [x.Length]float64
        Array.Fill(rowWeights, 1.0)
        rowWeights[0] = 2.0
        let weighted = LinearChoiceFamily.Fit(
            "a",
            Tag(8),
            x,
            y,
            names,
            options,
            3,
            nil,
            nil,
            3,
            rowWeights,
            nil,
            []float64{1.0}
        )
        Assert.NotEqual(baseline.Identity, weighted.Identity)
        let before = baseline.Identity
        baseline.W[0][0] += 0.125
        Assert.NotEqual(before, baseline.Identity)
        let changedOption = LinearChoiceFamily.Fit(
            "a",
            Tag(8),
            x,
            y,
            names,
            options,
            3,
            nil,
            nil,
            3,
            nil,
            nil,
            []float64{1.0}
        )
        let prior = changedOption.Identity
        changedOption.OptionVectors[0][0] += 0.125f
        Assert.NotEqual(prior, changedOption.Identity)
    }

    private func Tag(dims int32) VectorTag -> VectorTag(
        "experimental:test",
        "0123456789abcdef0123456789abcdef01234567",
        "unit",
        dims
    )

    private func Labels(node JsonNode?)[]int32 {
        let v = Fixture.Vec64(node)
        let r = [v.Length]int32
        for i in 0 ... r.Length {
            r[i] = int32(v[i])
        }
        return r
    }

    // Three well-separated clusters in 8 dimensions, `perClass` rows each.
    private func Clusters(perClass int32, seed int64)([][]float64, []int32, [][]float32) {
        let rng = Rng(seed)
        let d = 8
        let options = [3][]float32
        for c in 0 ... 3 {
            options[c] = [d]float32
            options[c][c] = 1.0f
        }
        let x = [3 * perClass][]float64
        let y = [3 * perClass]int32
        for i in 0 ... x.Length {
            let c = i % 3
            let row = [d]float64
            for j in 0 ... d {
                row[j] = 0.25 * rng.NextNormal()
            }
            row[c] += 1.0
            x[i] = VectorMath.Normalize64(row)
            y[i] = c
        }
        return (x, y, options)
    }

    private func Names()[]string -> []string{"a", "b", "c"}

    private func Cs()[]float64 -> []float64{0.1, 1.0, 10.0}

    @Fact
    public func ScorerNormalizesWithoutMutatingAndPreservesShapeValidation() {
        let scorer = LinearChoiceScorer([]([]float32){[]float32{2.0f, -1.0f}}, []float32{0.5f})
        let state = []float32{3.0f, 4.0f}
        let expected = scorer.Logits([]float32{0.6f, 0.8f})
        Fixture.Close(expected, scorer.Logits(state), 1e-6)
        Assert.Equal([]float32{3.0f, 4.0f}, state)
        Assert.Equal(0.5, scorer.Logits([]float32{0.0f, 0.0f})[0], 6)
        let tiny = []float32{1e-13f, 0.0f}
        Assert.Equal(0.7, scorer.Logits(tiny)[0], 6)
        Assert.Equal("family_state", Assert.Throws[ContractError](() -> scorer.Logits([]float32{1.0f})).Code)
    }

    @Fact
    public func FitValidatesCsGridAndClampsUngroupedFolds() {
        let (x, y, options) = Clusters(6, 7)
        for badCs in[][]float64{
            [0]float64,
            []float64{0.0},
            []float64{-1.0},
            []float64{Double.NaN},
            []float64{Double.PositiveInfinity}
        } {
            let err = Assert.Throws[ContractError](
                () -> LinearChoiceFamily.Fit("bad", Tag(8), x, y, Names(), options, cs: badCs)
            )
            Assert.Equal("family_grid", err.Code)
        }
        // With 6 ungrouped train rows (2 per class across 3 classes) and folds=10, k clamps cleanly to 6.
        let split = FamilySplit([]int32{0, 1, 2, 3, 4, 5}, []int32{6, 7, 8, 9, 10, 11}, []int32{12, 13, 14, 15, 16, 17})
        let fitted = LinearChoiceFamily.Fit(
            "clamped",
            Tag(8),
            x,
            y,
            Names(),
            options,
            split: split,
            folds: 10,
            cs: []float64{1.0}
        )
        Assert.Equal("linear", fitted.Form)
        Assert.StartsWith("6-fold", Js.Str(fitted.Report["settings"]!!["chosen_by"])!!)
    }

    @Fact
    public func FitMultinomialMatchesTorch() {
        let f = Fixture.Load("linear_family.json")
        let x = Fixture.Mat64(f["X"])
        let y = Labels(f["y"])
        let weights = Fixture.Vec64(f["weights"])
        let test = Fixture.Mat64(f["test"])
        let classes = Js.Int(f["classes"])!!
        for node in Js.Arr(f["fits"])!! {
            let fit = node.AsObject()
            let c = Js.Num(fit["C"])!!
            let w = if Js.Bool(fit["weighted"])!! {
                weights
            } else {
                nil
            }
            let (wOut, b) = LinearChoiceFamily.FitMultinomial(x, y, classes, c, w)
            let expectedW = Fixture.Mat64(fit["W"])
            for k in 0 ... classes {
                Fixture.Close(expectedW[k], wOut[k], 1e-4)
            }
            Fixture.Close(Fixture.Vec64(fit["b"]), b, 1e-4)
            let logits = LinearChoiceFamily.LinearLogits(test, wOut, b)
            let expected = Fixture.Mat64(fit["test_logits"])
            for i in 0 ... test.Length {
                Fixture.Close(expected[i], logits[i], 1e-4)
            }
        }
    }

    @Fact
    public func FitOnSeparableClustersReportsHighAccuracy() {
        let (x, y, options) = Clusters(30, 1)
        let split = FamilyMath.SplitLabels(y, 2)
        let family = LinearChoiceFamily.Fit("topics", Tag(8), x, y, Names(), options, 0, split, nil, 5, nil, nil, Cs())
        let report = family.Report
        Assert.True(Js.Num(report["cv_accuracy"])!!> 0.95)
        Assert.True(Js.Num(report["report_accuracy"])!!> 0.95)
        Assert.Equal("selection slice", Js.Str(report["temperature_source"]))
        Assert.Equal("5-fold cross-validation log loss", Js.Str(report["settings"]!!["chosen_by"]))
        Assert.Equal(3, report["cv_log_loss_by_C"]!!.AsObject().Count)
        Assert.NotNull(report["cv_log_loss_by_C"]!!["10.0"])
        Assert.False(Js.Bool(report["calibrated"])!!)
        Assert.Equal(500 - split.Report.Length, Js.Int(report["additional_report_items_needed"])!!)
        Assert.Equal("linear_multinomial", Js.Str(report["scorer"]))
        Assert.True(Js.IsNull(report["epochs"]))
        Assert.Equal("choice", family.Objective)
        Assert.Equal("linear", family.Form)
        Assert.True(family.Temperature > 0.0)
        let scorer = family.Bind([]float32{}, Names(), options)
        var hits = 0
        for i in 0 ... x.Length {
            let logits = scorer.Logits(VectorMath.ToFloat32(x[i]))
            Assert.Equal(4, logits.Length)
            Assert.Equal(LinearChoiceFamily.NoneLogit, logits[3])
            if Prob.ArgMax(logits) == y[i] {
                hits += 1
            }
        }
        Assert.True(hits >= x.Length - 2)
    }

    @Fact
    public func GroupedFitWithoutSplitUsesOutOfFoldTemperature() {
        let (x, y, options) = Clusters(12, 4)
        let groups = [x.Length]string
        for i in 0 ... x.Length {
            groups[i] = "g${i / 2}"
        }
        let family = LinearChoiceFamily.Fit(
            "grouped",
            Tag(8),
            x,
            y,
            Names(),
            options,
            3,
            nil,
            groups,
            4,
            FamilyMath.RowWeights(y, true),
            JsonValue.Create("balanced"),
            Cs()
        )
        Assert.Equal("out-of-fold logits", Js.Str(family.Report["temperature_source"]))
        Assert.Equal(
            "4-fold cross-validation log loss grouped by group_id",
            Js.Str(family.Report["settings"]!!["chosen_by"])
        )
        Assert.Equal("balanced", Js.Str(family.Report["class_weight"]))
        Assert.True(Js.IsNull(family.Report["report_accuracy"]))
    }

    @Fact
    public func BindSelectsRowsByLabel() {
        let (x, y, options) = Clusters(10, 7)
        let family = LinearChoiceFamily.Fit(
            "bind",
            Tag(8),
            x,
            y,
            Names(),
            options,
            0,
            nil,
            nil,
            3,
            nil,
            nil,
            []float64{1.0}
        )
        let state = VectorMath.ToFloat32(x[0])
        let full = family.Bind([]float32{}, Names(), options).Logits(state)
        // Identical option vectors still bind by label.
        let subset = family.Bind([]float32{}, []string{"c", "a"}, []([]float32){options[0], options[0]}).Logits(state)
        Assert.Equal(3, subset.Length)
        Assert.Equal(full[2], subset[0], 9)
        Assert.Equal(full[0], subset[1], 9)
        Assert.Equal(LinearChoiceFamily.NoneLogit, subset[2])
        let e = Assert.Throws[ContractError](
            () -> family.Bind([]float32{}, []string{"a", "zzz"}, []([]float32){options[0], options[1]})
        )
        Assert.Equal("family_options", e.Code)
    }

    @Fact
    public func SaveLoadRoundTripsAndRejectsTampering() {
        let (x, y, options) = Clusters(10, 9)
        let family = LinearChoiceFamily.Fit(
            "saved",
            Tag(8),
            x,
            y,
            Names(),
            options,
            0,
            nil,
            nil,
            3,
            nil,
            nil,
            []float64{1.0}
        )
        let dir = Fixture.TempDir()
        let basePath = Path.Combine(dir, "saved")
        let manifest = family.Save(basePath)
        Assert.Equal(64, Js.Str(manifest["weights"]!!["sha256"])!!.Length)
        let loaded = LinearChoiceFamily.Load(JsonNode.Parse(manifest.ToJsonString())!!.AsObject(), basePath)
        Assert.Equal(family.Labels, loaded.Labels)
        Assert.Equal(family.Temperature, loaded.Temperature)
        Assert.Equal(Tag(8), loaded.Tag)
        for k in 0 ... 3 {
            Assert.Equal(family.W[k], loaded.W[k])
        }
        Assert.Equal(family.B, loaded.B)
        let state = VectorMath.ToFloat32(x[3])
        Assert.Equal(
            family.Bind([]float32{}, Names(), options).Logits(state),
            loaded.Bind([]float32{}, Names(), options).Logits(state)
        )
        let bytes = File.ReadAllBytes(basePath + LinearChoiceFamily.WeightsSuffix)
        bytes[5] ^= 1
        File.WriteAllBytes(basePath + LinearChoiceFamily.WeightsSuffix, bytes)
        Assert.Throws[InvalidDataException](() -> LinearChoiceFamily.Load(manifest, basePath))
        Directory.Delete(dir, true)
    }

    @Fact
    public func FitRejectsInvalidRegistrations() {
        let (x, y, options) = Clusters(10, 11)
        let tag = Tag(8)
        let few = Assert.Throws[ContractError](
            () -> LinearChoiceFamily.Fit("f", tag, x[.. 9], y[.. 9], Names(), options)
        )
        Assert.Equal("family_examples", few.Code)
        let thin = Assert.Throws[ContractError](
            () -> LinearChoiceFamily.Fit("f", tag, x[.. 12], y[.. 12], Names(), options)
        )
        Assert.Equal("family_examples", thin.Code)
        let repeated = [x.Length][]float64
        Array.Copy(x, repeated, x.Length)
        repeated[3] = repeated[0]
        Assert.Equal(
            "family_examples",
            Assert.Throws[ContractError](() -> LinearChoiceFamily.Fit("f", tag, repeated, y, Names(), options)).Code
        )
        let invalidWeights = [x.Length]float64
        Array.Fill(invalidWeights, 1.0)
        invalidWeights[0] = Double.NaN
        Assert.Equal(
            "family_examples",
            Assert.Throws[ContractError](
                () -> LinearChoiceFamily.Fit("f", tag, x, y, Names(), options, rowWeights: invalidWeights)
            )
                .Code
        )
        Assert.Equal(
            "family_examples",
            Assert.Throws[ContractError](
                () -> LinearChoiceFamily.Fit("f", tag, x, y, []string{"a", "none", "c"}, options)
            )
                .Code
        )
        Assert.Equal(
            "family_options",
            Assert.Throws[ContractError](() -> LinearChoiceFamily.Fit("f", tag, x, y, []string{"a"}, options[.. 1]))
                .Code
        )
        Assert.Equal(
            "family_cv",
            Assert.Throws[ContractError](() -> LinearChoiceFamily.Fit("f", tag, x, y, Names(), options, 0, nil, nil, 1))
                .Code
        )
        Assert.Equal(
            "family_examples",
            Assert.Throws[ContractError](() -> LinearChoiceFamily.Fit("f", Tag(4), x, y, Names(), options)).Code
        )
        let overlap = FamilySplit([]int32{0, 1, 2}, []int32{2}, []int32{})
        Assert.Equal(
            "family_split",
            Assert.Throws[ContractError](() -> LinearChoiceFamily.Fit("f", tag, x, y, Names(), options, 0, overlap))
                .Code
        )
        let outOfRange = FamilySplit([]int32{0, 99}, []int32{}, []int32{})
        Assert.Equal(
            "family_split",
            Assert.Throws[ContractError](() -> LinearChoiceFamily.Fit("f", tag, x, y, Names(), options, 0, outOfRange))
                .Code
        )
        let small = FamilySplit([]int32{0, 1, 2, 3}, []int32{}, []int32{})
        Assert.Equal(
            "family_examples",
            Assert.Throws[ContractError](() -> LinearChoiceFamily.Fit("f", tag, x, y, Names(), options, 0, small)).Code
        )
    }
}
