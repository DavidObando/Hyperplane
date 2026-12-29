package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.IO
import System.Text.Json.Nodes
import Xunit

public class RegressionFamilyTests {
    @Fact
    public func SubnormalRidgePenaltiesKeepZeroRankFitsFiniteWithTheMeanIntercept() {
        let x = [][]float64{[]float64{1, 0, 0}, []float64{1, 0, 0}}
        for alpha in[]float64{1e-320, Double.Epsilon} {
            for y in[][]float64{[]float64{1, -1}, []float64{4, 2}} {
                let (coef, intercept) = RegressionFamily.FitRidge(x, y, alpha)
                Fixture.Close([]float64{0, 0, 0}, coef, 0)
                Assert.Equal(Prob.Mean(y), intercept)
                Fixture.Close([]float64{intercept, intercept}, RegressionFamily.Predict(coef, intercept, x), 0)
            }
        }
    }

    @Fact
    public func TinyRidgePenaltiesRemainFiniteForCenteredSingularDualKernels() {
        let (minimal, minimalIntercept) = RegressionFamily.FitRidge(
            [][]float64{[]float64{1, 0, 0}, []float64{-1, 0, 0}},
            []float64{1, -1},
            1e-16
        )
        Fixture.Close([]float64{1, 0, 0}, minimal, 1e-12)
        Assert.Equal(0.0, minimalIntercept, 12)
        let u = []float64{-3, -1, 1, 3}
        let noise = []float64{1, -1, -1, 1}
        let x = [4][]float64
        let y = [4]float64
        for i in 0 ... 4 {
            x[i] = [4096]float64
            x[i][0] = u[i]
            x[i][1] = 2 * u[i]
            x[i][2] = -u[i]
            y[i] = 5 + 2 * u[i] + noise[i]
        }
        for alpha in[]float64{1e-16, 1e-12, 0.5} {
            let (coef, intercept) = RegressionFamily.FitRidge(x, y, alpha)
            let expected = [4096]float64
            expected[0] = 40 / (120 + alpha)
            expected[1] = 80 / (120 + alpha)
            expected[2] = -40 / (120 + alpha)
            Fixture.Close(expected, coef, 1e-9)
            Assert.Equal(5.0, intercept, 10)
        }
    }

    @Fact
    public func TinyRidgePenaltyRetainsResolvedSmallSingularDirections() {
        let delta = 1e-8
        let x = [][]float64{
            []float64{1, delta, 0, 0, 0},
            []float64{-1, delta, 0, 0, 0},
            []float64{1, -delta, 0, 0, 0},
            []float64{-1, -delta, 0, 0, 0}
        }
        let y = []float64{1 + delta, -1 + delta, 1 - delta, -1 - delta}
        for alpha in[]float64{1e-16, 1e-18} {
            let (coef, intercept) = RegressionFamily.FitRidge(x, y, alpha)
            let small = 4 * delta * delta / (4 * delta * delta + alpha)
            Fixture.Close([]float64{4 / (4 + alpha), small, 0, 0, 0}, coef, 1e-7)
            Assert.Equal(0.0, intercept, 10)
        }
    }

    @Fact
    public func RankDeficientWideRidgeMatchesAnalyticCoefficientsAndDirectCrossValidation() {
        let basis = [][]float64{[]float64{1, 2, -1}, []float64{2, -1, 0}, []float64{-1, -2, -5}}
        let x = [8][]float64
        let y = [8]float64
        for i in 0 ... 8 {
            let a = if i % 2 == 0 {
                1.0
            } else {
                -1.0
            }
            let b = if (i / 2) % 2 == 0 {
                1.0
            } else {
                -1.0
            }
            let c = if i < 4 {
                1.0
            } else {
                -1.0
            }
            x[i] = [64]float64
            for j in 0 ... 3 {
                x[i][j] = a * basis[0][j] + 0.2 * b * basis[1][j] + 0.05 * c * basis[2][j]
            }
            y[i] = 2 + 3 * a - 2 * b + c + 0.7 * a * b
        }
        for alpha in[]float64{1e-16, 1e-12, 0.5} {
            let (coef, intercept) = RegressionFamily.FitRidge(x, y, alpha)
            let expected = [64]float64
            for j in 0 ... 3 {
                expected[j] = 24 * basis[0][j] / (48 + alpha) - 3.2 * basis[1][j] / (1.6 + alpha) +
                    0.4 * basis[2][j] / (0.6 + alpha)
            }
            Fixture.Close(expected, coef, 1e-9)
            Assert.Equal(2.0, intercept, 10)
            let (_, table, oof) = RegressionFamily.ChooseAlpha(x, y, 4, 1, []float64{alpha})
            let direct = [y.Length]float64
            for fold in RegressionFamily.StratifiedFolds(y, 4, 0) {
                let train = FamilyArrays.SetDiff(FamilyArrays.Range(y.Length), fold)
                let (w, bias) = RegressionFamily.FitRidge(
                    FamilyArrays.Rows(x, train),
                    FamilyArrays.Pick64(y, train),
                    alpha
                )
                for i in fold {
                    direct[i] = VectorMath.Dot64(x[i], w) + bias
                }
            }
            Fixture.Close(direct, oof, 1e-8)
            Assert.Equal(RegressionFamily.Rmse(y, direct), table[0], 8)
        }
    }

    @Fact
    public func WideRidgeUsesDualStorageWithoutChangingPredictionsOrCrossValidation() {
        let (small, y) = Synthetic(30, 2, 39)
        let wide = [small.Length][]float64
        for i in 0 ... wide.Length {
            wide[i] = [4096]float64
            Array.Copy(small[i], wide[i], small[i].Length)
        }
        let (expected, intercept) = RegressionFamily.FitRidge(small, y, 0.5)
        let (_, _, expectedOof) = RegressionFamily.ChooseAlpha(small, y, 2, 1, []float64{0.5})
        let allocated = GC.GetAllocatedBytesForCurrentThread()
        let (actual, actualIntercept) = RegressionFamily.FitRidge(wide, y, 0.5)
        let (_, _, actualOof) = RegressionFamily.ChooseAlpha(wide, y, 2, 1, []float64{0.5})
        let bytes = GC.GetAllocatedBytesForCurrentThread() - allocated
        Assert.True(bytes < 32000000L, "Wide ridge allocated an unnecessary d-by-d Gram matrix ($bytes bytes)")
        Fixture.Close(
            RegressionFamily.Predict(expected, intercept, small),
            RegressionFamily.Predict(actual, actualIntercept, wide),
            1e-10
        )
        Fixture.Close(expectedOof, actualOof, 1e-10)
    }

    @Fact
    public func PrimalCollinearRidgeFallsBackToColumnSvdAndMatchesDirectCv() {
        let u = []float64{-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0}
        let x = [u.Length][]float64
        let y = [u.Length]float64
        for i in 0 ... u.Length {
            x[i] = []float64{u[i], 0.3 * u[i], 0.7 * u[i]}
            y[i] = 2.0 * u[i] + 1.5
        }
        let normSq = 1.0 + 0.09 + 0.49
        let alpha = 1e-16
        let (coef, intercept) = RegressionFamily.FitRidge(x, y, alpha)
        Assert.True(VectorMath.IsFinite64(coef) && Double.IsFinite(intercept))
        Assert.Equal(2.0 / normSq, coef[0], 9)
        Assert.Equal(0.6 / normSq, coef[1], 9)
        Assert.Equal(1.4 / normSq, coef[2], 9)
        Assert.Equal(1.5, intercept, 9)

        let (_, table, oof) = RegressionFamily.ChooseAlpha(x, y, 4, 1, []float64{alpha})
        let direct = [y.Length]float64
        for fold in RegressionFamily.StratifiedFolds(y, 4, 0) {
            let train = FamilyArrays.SetDiff(FamilyArrays.Range(y.Length), fold)
            let (w, bias) = RegressionFamily.FitRidge(FamilyArrays.Rows(x, train), FamilyArrays.Pick64(y, train), alpha)
            for i in fold {
                direct[i] = VectorMath.Dot64(x[i], w) + bias
            }
        }
        Fixture.Close(direct, oof, 1e-8)
        Assert.Equal(RegressionFamily.Rmse(y, direct), table[0], 8)

        // Independently resolved orthogonal small-scale columns must not be discarded by trace-based rank cutoff.
        let smallColX = [128][]float64
        let smallColY = [128]float64
        let pattern = [][]float64{
            []float64{1.0, 1e-14},
            []float64{-1.0, 1e-14},
            []float64{1.0, -1e-14},
            []float64{-1.0, -1e-14}
        }
        let targetPattern = []float64{1.0, 1.0, -1.0, -1.0}
        for i in 0 ... 128 {
            smallColX[i] = pattern[i % 4]
            smallColY[i] = targetPattern[i % 4]
        }
        let (smallCoef, smallIntercept) = RegressionFamily.FitRidge(smallColX, smallColY, 1e-30)
        Assert.Equal(0.0, smallCoef[0], 6)
        Assert.True(Math.Abs(smallCoef[1] - 1e14) < 1e10)
        Assert.Equal(0.0, smallIntercept, 9)
        let smallRmse = RegressionFamily.Rmse(smallColY, RegressionFamily.Predict(smallCoef, smallIntercept, smallColX))
        Assert.True(smallRmse < 1e-4, "Small orthogonal column was dropped: RMSE=$smallRmse")

        // Correlated small-scale second feature must also be preserved via rotation-weighted error scales.
        let corrX = [128][]float64
        for i in 0 ... 128 {
            let x0 = pattern[i % 4][0]
            corrX[i] = []float64{x0, 1e-14 * (targetPattern[i % 4] + 0.1 * x0)}
        }
        let (corrCoef, corrIntercept) = RegressionFamily.FitRidge(corrX, smallColY, 1e-30)
        let corrRmse = RegressionFamily.Rmse(smallColY, RegressionFamily.Predict(corrCoef, corrIntercept, corrX))
        Assert.True(corrRmse < 1e-3, "Small correlated column was dropped: RMSE=$corrRmse")

        // FoldPredictions must predict from centered test rows tc + yMean so shifted inputs near 1e16 avoid cancellation.
        let shiftedX = [12][]float64
        let shiftedY = [12]float64
        let offsets = []float64{-2.0, -2.0, -2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0}
        for i in 0 ... 12 {
            shiftedX[i] = []float64{1e16 + offsets[i]}
            shiftedY[i] = 0.1 + offsets[i]
        }
        let (_, _, shiftedOof) = RegressionFamily.ChooseAlpha(shiftedX, shiftedY, 4, 1, []float64{1e-16})
        for i in 4 ... 8 {
            Assert.Equal(0.1, shiftedOof[i], 6)
        }

        // Larger-row well-conditioned primal ridge with tiny alpha must converge without rounding-noise stalls.
        let largeX = [512][]float64
        let largeY = [512]float64
        for p in 0 ... 192 {
            largeX[2 * p] = []float64{1.0, 0.1}
            largeX[2 * p + 1] = []float64{-1.0, -0.1}
            largeY[2 * p] = 1.5
            largeY[2 * p + 1] = -1.5
        }
        for p in 0 ... 64 {
            let idx = 384 + 2 * p
            largeX[idx] = []float64{1.0, -0.3}
            largeX[idx + 1] = []float64{-1.0, 0.3}
            largeY[idx] = 0.5
            largeY[idx + 1] = -0.5
        }
        let (largeCoef, largeIntercept) = RegressionFamily.FitRidge(largeX, largeY, 1e-16)
        Assert.Equal(1.25, largeCoef[0], 9)
        Assert.Equal(2.5, largeCoef[1], 9)
        Assert.Equal(0.0, largeIntercept, 9)

        // Spectral FoldPredictions must divide r[j] by (eigenvalue + alpha) before multiplying by projected[t][j]
        // so large-scale ChooseExtended inputs do not overflow intermediate products.
        let hugeX = [][]float64{[]float64{1e110}, []float64{-1e110}, []float64{1e110}, []float64{-1e110}}
        let hugeY = []float64{1e110, -1e110, 1e110, -1e110}
        let (_, _, hugeTable, hugeOof) = RegressionFamily.ChooseExtended(
            hugeX,
            nil,
            hugeY,
            "ridge",
            folds: 2,
            repeats: 1,
            alphas: []float64{1e220}
        )
        Assert.True(Double.IsFinite(hugeTable[0]))
        Assert.True(VectorMath.IsFinite64(hugeOof))
        for i in 0 ... 4 {
            let expected = (2.0 / 3.0) * hugeY[i]
            Assert.True(Math.Abs(hugeOof[i] - expected) <= 1e-12 * Math.Abs(expected))
        }

        // Constant wide folds with subnormal alpha must not overflow r[j] / alpha into 0 * Inf = NaN.
        let constWideX = [][]float64{
            []float64{1.0, 2.0, 3.0, 4.0},
            []float64{1.0, 2.0, 3.0, 4.0},
            []float64{1.0, 2.0, 3.0, 4.0},
            []float64{1.0, 2.0, 3.0, 4.0}
        }
        let constWideY = []float64{1.0, 2.0, 3.0, 4.0}
        let (_, _, constTable, constOof) = RegressionFamily.ChooseExtended(
            constWideX,
            nil,
            constWideY,
            "ridge",
            folds: 2,
            repeats: 1,
            alphas: []float64{1e-320}
        )
        Assert.True(Double.IsFinite(constTable[0]))
        Assert.True(VectorMath.IsFinite64(constOof))
    }

    @Fact
    public func WideExtendedRidgeUsesDualStorageAndHandlesTinyAlpha() {
        let (small, y) = Synthetic(20, 2, 41)
        let wide = [small.Length][]float64
        let texts = [small.Length]string
        for i in 0 ... wide.Length {
            wide[i] = [2048]float64
            Array.Copy(small[i], wide[i], small[i].Length)
            texts[i] = "sample text row $i " + String('a', (i % 5) + 1)
        }
        let names = []string{"log_words"}
        let extra = RegressionFamily.InputFeatures(texts, names)
        let allocated = GC.GetAllocatedBytesForCurrentThread()
        let family = RegressionFamily.Fit(
            "wide-ext",
            Tag(2048),
            wide,
            y,
            "ridge",
            seed: 7,
            folds: 2,
            repeats: 1,
            alphas: []float64{1e-16, 0.5},
            extra: extra,
            inputNames: names,
            scales: []float64{1.0}
        )
        let bytes = GC.GetAllocatedBytesForCurrentThread() - allocated
        // One 2049x2049 primal Gram matrix alone is ~33.6 MB (and 2 folds x 2 alphas would allocate >130 MB).
        Assert.True(bytes < 32000000L, "Wide extended ridge allocated a primal Gram matrix ($bytes bytes)")
        let answers = family.Answers([]([]float32){VectorMath.ToFloat32(wide[0])}, []string{texts[0]})
        Assert.True(Double.IsFinite(Js.Num(answers[0]["score"])!!))
    }

    @Fact
    public func KernelChooseExtendedMatchesDirectKernelFits() {
        let (x, y) = Synthetic(24, 3, 17)
        let extra = [x.Length][]float64
        for i in 0 ... x.Length {
            extra[i] = []float64{Math.Sin(float64(i)), float64(i % 5) - 2.0}
        }
        let scales = []float64{0.5, 2.0}
        let alphas = []float64{0.1, 1.0}
        let gammas = []float64{0.25, 1.0}
        let folds = 3
        let repeats = 2
        let (best, keys, table, oof) = RegressionFamily.ChooseExtended(
            x,
            extra,
            y,
            "kernel_ridge",
            folds: folds,
            repeats: repeats,
            alphas: alphas,
            gammas: gammas,
            scales: scales
        )

        let direct = [keys.Count][][]float64
        for key in 0 ... keys.Count {
            direct[key] = [repeats][]float64
            for repeat in 0 ... repeats {
                direct[key][repeat] = [y.Length]float64
            }
        }
        for repeat in 0 ... repeats {
            for fold in RegressionFamily.StratifiedFolds(y, folds, int64(repeat)) {
                let train = FamilyArrays.SetDiff(FamilyArrays.Range(y.Length), fold)
                let extraTrain = FamilyArrays.Rows(extra, train)
                let (mean, sd) = RegressionFamily.ExtraStats(extraTrain)
                for key in 0 ... keys.Count {
                    let setting = keys[key]
                    let scale = setting[0]!!
                    let gamma = setting[2]!!
                    let xtr = RegressionFamily.Design(FamilyArrays.Rows(x, train), extraTrain, mean, sd, scale)
                    let xte = RegressionFamily.Design(
                        FamilyArrays.Rows(x, fold),
                        FamilyArrays.Rows(extra, fold),
                        mean,
                        sd,
                        scale
                    )
                    let (dual, mu) = RegressionFamily.FitKernel(xtr, FamilyArrays.Pick64(y, train), setting[1]!!, gamma)
                    let predicted = RegressionFamily.KernelPredict(xtr, dual, mu, gamma, xte)
                    for i in 0 ... fold.Length {
                        direct[key][repeat][fold[i]] = predicted[i]
                    }
                }
            }
        }

        Assert.Equal(scales.Length * alphas.Length * gammas.Length, keys.Count)
        let scores = [keys.Count]float64
        var directBest = 0
        for key in 0 ... keys.Count {
            for repeat in 0 ... repeats {
                scores[key] += RegressionFamily.Rmse(y, direct[key][repeat])
            }
            scores[key] /= float64(repeats)
            Assert.Equal(scores[key], table[key], 10)
            if scores[key] < scores[directBest] {
                directBest = key
            }
        }
        Assert.Same(keys[directBest], best)
        let expectedOof = [y.Length]float64
        for i in 0 ... y.Length {
            for repeat in 0 ... repeats {
                expectedOof[i] += direct[directBest][repeat][i] / float64(repeats)
            }
        }
        Fixture.Close(expectedOof, oof, 1e-10)
    }

    @Fact
    public func TrainingRejectsUnboundedKernelCvAndGrids() {
        let (large, largeY) = Synthetic(513, 2, 1)
        let error = Assert.Throws[ContractError](
            () -> RegressionFamily.Fit("large", Tag(2), large, largeY, "kernel_ridge")
        )
        Assert.Equal("family_examples", error.Code)
        Assert.Equal(413, error.Status)
        let (x, y) = Synthetic(30, 2, 1)
        for folds in[]int32{1, 21} {
            Assert.Equal(
                "family_cv",
                Assert.Throws[ContractError](() -> RegressionFamily.Fit("cv", Tag(2), x, y, folds: folds)).Code
            )
        }
        for repeats in[]int32{0, 11} {
            Assert.Equal(
                "family_cv",
                Assert.Throws[ContractError](() -> RegressionFamily.Fit("cv", Tag(2), x, y, repeats: repeats)).Code
            )
        }
        let budget = Assert.Throws[ContractError](
            () -> RegressionFamily.Fit("budget", Tag(2), x, y, folds: 20, repeats: 10)
        )
        Assert.Equal("family_cv", budget.Code)
        Assert.Equal(413, budget.Status)
        for grid in[][]float64{[33]float64, []float64{}, []float64{Double.PositiveInfinity}, []float64{-1}} {
            Assert.Equal(
                "family_grid",
                Assert.Throws[ContractError](() -> RegressionFamily.Fit("grid", Tag(2), x, y, alphas: grid)).Code
            )
        }
        Assert.Equal(
            "family_grid",
            Assert.Throws[ContractError](
                () -> RegressionFamily.Fit("grid", Tag(2), x, y, "kernel_ridge", gammas: []float64{Double.NaN})
            )
                .Code
        )
        Assert.Equal(
            "family_grid",
            Assert.Throws[ContractError](() -> RegressionFamily.Fit("grid", Tag(2), x, y, scales: [33]float64)).Code
        )
        let many = [32]float64
        let widths = [9]float64
        Array.Fill(many, 1.0)
        Array.Fill(widths, 1.0)
        Assert.Equal(
            "family_grid",
            Assert.Throws[ContractError](
                () -> RegressionFamily.Fit("grid", Tag(2), x, y, "kernel_ridge", alphas: many, gammas: widths)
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

    private func Strings(node JsonNode?)[]string {
        let a = Js.Arr(node)!!
        let r = [a.Count]string
        for i in 0 ... r.Length {
            r[i] = Js.Str(a[i])!!
        }
        return r
    }

    // Unit rows in `d` dimensions with a linear target plus a little noise.
    private func Synthetic(n int32, d int32, seed int64)([][]float64, []float64) {
        let rng = Rng(seed)
        let w = [d]float64
        for j in 0 ... d {
            w[j] = rng.NextNormal()
        }
        let x = [n][]float64
        let y = [n]float64
        for i in 0 ... n {
            let row = [d]float64
            for j in 0 ... d {
                row[j] = rng.NextNormal()
            }
            x[i] = VectorMath.Normalize64(row)
            y[i] = 4.0 * VectorMath.Dot64(x[i], w) + 2.0 + 0.05 * rng.NextNormal()
        }
        return (x, y)
    }

    private func ToFloat32(rows[][]float64)[][]float32 {
        let r = [rows.Length][]float32
        for i in 0 ... rows.Length {
            r[i] = VectorMath.ToFloat32(rows[i])
        }
        return r
    }

    @Fact
    public func RidgeAndKernelMatchNumpy() {
        let f = Fixture.Load("regression_family.json")
        let x = Fixture.Mat64(f["X"])
        let y = Fixture.Vec64(f["y"])
        let test = Fixture.Mat64(f["test"])
        let (coef, intercept) = RegressionFamily.FitRidge(x, y, Js.Num(f["ridge_alpha"])!!)
        Fixture.Close(Fixture.Vec64(f["coef"]), coef, 1e-8)
        Assert.Equal(Js.Num(f["intercept"])!!, intercept, 8)
        Fixture.Close(Fixture.Vec64(f["ridge_test"]), RegressionFamily.Predict(coef, intercept, test), 1e-8)
        Assert.Equal(Js.Num(f["rmse"])!!, RegressionFamily.Rmse(y, RegressionFamily.Predict(coef, intercept, x)), 8)
        // The checksum hashes the exact float64 bytes, so it is compared on the fixture's own weights.
        let fixtureHead = RegressionHead(
            "ridge",
            false,
            Fixture.Vec64(f["coef"]),
            Js.Num(f["intercept"]),
            nil,
            nil,
            nil,
            nil,
            nil,
            nil,
            nil,
            []string{},
            []float64{0.0, 0.0},
            false
        )
        Assert.Equal(Js.Str(f["ridge_checksum"]), fixtureHead.Checksum())
        let gamma = Js.Num(f["kernel_gamma"])!!
        let (dual, mu) = RegressionFamily.FitKernel(x, y, Js.Num(f["kernel_alpha"])!!, gamma)
        Fixture.Close(Fixture.Vec64(f["dual"]), dual, 1e-7)
        Assert.Equal(Js.Num(f["mu"])!!, mu, 10)
        Fixture.Close(Fixture.Vec64(f["kernel_test"]), RegressionFamily.KernelPredict(x, dual, mu, gamma, test), 1e-8)
    }

    @Fact
    public func FeaturesDesignIntervalAndChecksumMatchPython() {
        let f = Fixture.Load("regression_family.json")
        let names = Strings(f["input_names"])
        let features = RegressionFamily.InputFeatures(Strings(f["texts"]), names)
        let expected = Fixture.Mat64(f["features"])
        for i in 0 ... expected.Length {
            Fixture.Close(expected[i], features[i], 1e-12)
        }
        let extra = Fixture.Mat64(f["extra"])
        let (mean, sd) = RegressionFamily.ExtraStats(extra)
        Fixture.Close(Fixture.Vec64(f["extra_mean"]), mean, 1e-12)
        Fixture.Close(Fixture.Vec64(f["extra_sd"]), sd, 1e-12)
        let x = Fixture.Mat64(f["X"])
        let designed = RegressionFamily.Design(x, extra, mean, sd, Js.Num(f["design_scale"])!!)
        Fixture.Close(Fixture.Vec64(f["design_row0"]), designed[0], 1e-12)
        let (coef, intercept) = RegressionFamily.FitRidge(designed, Fixture.Vec64(f["y"]), 1.0)
        Fixture.Close(Fixture.Vec64(f["extended_coef"]), coef, 1e-8)
        Assert.Equal(Js.Num(f["extended_intercept"])!!, intercept, 8)
        let (offsets, coverage, ci) = RegressionFamily.Interval(Fixture.Vec64(f["residuals"]), 0)
        Fixture.Close(Fixture.Vec64(f["offsets"]), offsets, 1e-12)
        Assert.NotNull(coverage)
        Assert.NotNull(ci)
        Fixture.Close(Fixture.Vec64(f["wilson"]), RegressionFamily.Wilson(17, 25), 1e-12)
        Assert.Equal(
            Js.Num(f["spearman"])!!,
            RegressionFamily.Spearman(Fixture.Vec64(f["ties_a"]), Fixture.Vec64(f["ties_b"]))!!,
            12
        )
        let head = RegressionHead(
            "kernel_ridge",
            true,
            nil,
            nil,
            x,
            Fixture.Vec64(f["dual"]),
            Js.Num(f["mu"]),
            1.0,
            Fixture.Vec64(f["extra_mean"]),
            Fixture.Vec64(f["extra_sd"]),
            Js.Num(f["head_scale"]),
            names,
            Fixture.Vec64(f["head_offsets"]),
            false
        )
        Assert.Equal(Js.Str(f["extended_checksum"]), head.Checksum())
    }

    @Fact
    public func ChooseAlphaMatchesDirectRidgeInBothSpectralForms() {
        for d in[]int32{4, 30} {
            let (x, y) = Synthetic(24, d, int64(d))
            let alphas = []float64{1e-16, 0.1, 1.0, 10.0}
            let (_, table, oof) = RegressionFamily.ChooseAlpha(x, y, 4, 2, alphas)
            let expected = [alphas.Length]float64
            let lastOof = [y.Length]float64
            for repeat in 0 ... 2 {
                let predictions = [alphas.Length][]float64
                for a in 0 ... alphas.Length {
                    predictions[a] = [y.Length]float64
                }
                for fold in RegressionFamily.StratifiedFolds(y, 4, int64(repeat)) {
                    let inFold = HashSet[int32](fold)
                    let train = List[int32]()
                    for i in 0 ... y.Length {
                        if !inFold.Contains(i) {
                            train.Add(i)
                        }
                    }
                    let tx = [train.Count][]float64
                    let ty = [train.Count]float64
                    for i in 0 ... train.Count {
                        tx[i] = x[train[i]]
                        ty[i] = y[train[i]]
                    }
                    for a in 0 ... alphas.Length {
                        let (coef, intercept) = RegressionFamily.FitRidge(tx, ty, alphas[a])
                        for i in fold {
                            predictions[a][i] = VectorMath.Dot64(x[i], coef) + intercept
                        }
                    }
                }
                for a in 0 ... alphas.Length {
                    expected[a] += RegressionFamily.Rmse(y, predictions[a]) / 2.0
                }
            }
            Fixture.Close(expected, table, 1e-8)
            Assert.Equal(y.Length, oof.Length)
        }
    }

    @Fact
    public func RidgeFamilyFitsAnswersAndRoundTrips() {
        let (x, y) = Synthetic(60, 6, 3)
        let family = RegressionFamily.Fit("price", Tag(6), x, y)
        let report = family.Report
        Assert.Equal("regress", Js.Str(report["objective"]))
        Assert.Equal("ridge", Js.Str(report["form"]))
        Assert.Equal(36, Js.Int(report["slices"]!!["train"])!!)
        Assert.Equal(12, Js.Int(report["slices"]!!["report"])!!)
        Assert.Equal(6, report["cv_rmse_by_alpha"]!!.AsObject().Count)
        Assert.NotNull(report["cv_rmse_by_alpha"]!!["1000.0"])
        Assert.True(Js.Num(report["report"]!!["rmse"])!!< 0.5)
        Assert.True(Js.Num(report["report"]!!["spearman"])!!> 0.9)
        Assert.Equal("report-slice residuals", Js.Str(report["interval"]!!["source"]))
        Assert.False(Js.Bool(report["calibrated"])!!)
        Assert.Equal(500, Js.Int(report["calibration_minimum_report_rows"])!!)
        Assert.Equal(0.05, Js.Num(report["calibration_error_bar"])!!)
        Assert.Equal(family.Head.Checksum(), Js.Str(report["checksum"]))
        Assert.False(family.TextOnly)
        // Answers normalise rows first: a scaled vector scores like the unit vector.
        let scaled = VectorMath.ToFloat32(x[0])
        for j in 0 ... scaled.Length {
            scaled[j] *= 3.0f
        }
        let answers = family.Answers([]([]float32){VectorMath.ToFloat32(x[0]), scaled}, nil)
        Assert.Equal(Js.Num(answers[0]["score"])!!, Js.Num(answers[1]["score"])!!, 5)
        Assert.True(Math.Abs(Js.Num(answers[0]["score"])!!- y[0]) < 0.5)
        let interval = Js.Vector64(answers[0]["interval"])!!
        Assert.True(interval[0] <= Js.Num(answers[0]["score"])!!&& Js.Num(answers[0]["score"])!!<= interval[1])
        Assert.Equal(0.8, Js.Num(answers[0]["interval_level"])!!)
        Assert.Equal("family_head", Js.Str(answers[0]["source"]))
        Assert.Equal(
            "family_state",
            Assert.Throws[ContractError](() -> family.Answers([]([]float32){[]float32{1, 0}}, nil)).Code
        )
        let dir = Fixture.TempDir()
        let basePath = Path.Combine(dir, "price")
        let manifest = family.Save(basePath)
        let loaded = RegressionFamily.Load(JsonNode.Parse(manifest.ToJsonString())!!.AsObject(), basePath)
        Assert.Equal(family.Head.Coef, loaded.Head.Coef)
        Assert.Equal(family.Head.Intercept, loaded.Head.Intercept)
        Assert.Equal(Js.Write(answers[0]), Js.Write(loaded.Answers([]([]float32){VectorMath.ToFloat32(x[0])}, nil)[0]))
        let changed = JsonNode.Parse(manifest.ToJsonString())!!.AsObject()
        changed["head_scalars"]!!["offsets"] = Js.FromVector64([]float64{-9.0, 9.0})
        Assert.Throws[InvalidDataException](() -> RegressionFamily.Load(changed, basePath))
        let bytes = File.ReadAllBytes(basePath + RegressionFamily.WeightsSuffix)
        bytes[0] ^= 1
        File.WriteAllBytes(basePath + RegressionFamily.WeightsSuffix, bytes)
        Assert.Throws[InvalidDataException](() -> RegressionFamily.Load(manifest, basePath))
        Directory.Delete(dir, true)
    }

    @Fact
    public func KernelFamilyWithTextInputsAnswersFromText() {
        let (x, y) = Synthetic(40, 4, 8)
        let texts = [x.Length]string
        for i in 0 ... texts.Length {
            texts[i] = String('w', 1 + i % 7) + " word" + String(' ', i % 3) + " tail"
        }
        let names = []string{"log_words", "log_chars"}
        let extra = RegressionFamily.InputFeatures(texts, names)
        let family = RegressionFamily.Fit(
            "kernel",
            Tag(4),
            x,
            y,
            "kernel_ridge",
            1,
            nil,
            3,
            1,
            []float64{0.1, 1.0},
            extra,
            names,
            []float64{1.0, 2.0},
            []float64{0.1}
        )
        let report = family.Report
        Assert.Equal("kernel_ridge", family.Form)
        Assert.True(family.TextOnly)
        Assert.Equal(0.1, Js.Num(report["input_scale"])!!)
        Assert.Equal(4, report["cv_rmse_by_setting"]!!.AsObject().Count)
        Assert.NotNull(report["cv_rmse_by_setting"]!!["[0.1, 0.1, 1.0]"])
        Assert.Equal(family.Head.Checksum(), Js.Str(report["checksum"]))
        let rows = ToFloat32(x[.. 3])
        Assert.Equal("family_state", Assert.Throws[ContractError](() -> family.Answers(rows, nil)).Code)
        let answers = family.Answers(rows, texts[.. 3])
        Assert.Equal(3, answers.Length)
        let dir = Fixture.TempDir()
        let basePath = Path.Combine(dir, "kernel")
        let manifest = family.Save(basePath)
        let loaded = RegressionFamily.Load(JsonNode.Parse(manifest.ToJsonString())!!.AsObject(), basePath)
        Assert.True(loaded.TextOnly)
        let again = loaded.Answers(rows, texts[.. 3])
        for i in 0 ... 3 {
            Assert.Equal(Js.Write(answers[i]), Js.Write(again[i]))
        }
        Directory.Delete(dir, true)
    }

    @Fact
    public func KernelFamilyWithoutInputsUsesTrainResidualsWithoutReportSlice() {
        let (x, y) = Synthetic(30, 3, 5)
        let split = FamilySplit(RegressionFamily.DefaultSplit(y, 0).Train, []int32{}, []int32{})
        let family = RegressionFamily.Fit(
            "k",
            Tag(3),
            x,
            y,
            "kernel_ridge",
            0,
            split,
            3,
            1,
            nil,
            nil,
            nil,
            []float64{1.0}
        )
        Assert.True(Js.IsNull(family.Report["report"]))
        Assert.True(Js.IsNull(family.Report["input_scale"]))
        Assert.Equal(
            "cross-validated train residuals (no report slice was given)",
            Js.Str(family.Report["interval"]!!["source"])
        )
        Assert.False(family.TextOnly)
        Assert.Equal(1, family.Answers([]([]float32){VectorMath.ToFloat32(x[0])}, nil).Length)
    }

    @Fact
    public func FitRejectsInvalidRegistrations() {
        let (x, y) = Synthetic(20, 3, 2)
        let tag = Tag(3)
        Assert.Equal(
            "family_form",
            Assert.Throws[ContractError](() -> RegressionFamily.Fit("r", tag, x, y, "linear")).Code
        )
        Assert.Equal(
            "family_inputs",
            Assert.Throws[ContractError](
                () -> RegressionFamily.Fit("r", tag, x, y, "ridge", 0, nil, 5, 3, nil, nil, []string{"log_bytes"})
            )
                .Code
        )
        Assert.Equal(
            "family_examples",
            Assert.Throws[ContractError](() -> RegressionFamily.Fit("r", tag, x[.. 9], y[.. 9])).Code
        )
        Assert.Equal(
            "family_examples",
            Assert.Throws[ContractError](() -> RegressionFamily.Fit("r", Tag(4), x, y)).Code
        )
        let bad = [y.Length]float64
        Array.Copy(y, bad, y.Length)
        bad[2] = Double.NaN
        Assert.Equal("family_examples", Assert.Throws[ContractError](() -> RegressionFamily.Fit("r", tag, x, bad)).Code)
        let outOfRange = FamilySplit([]int32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 20}, []int32{}, []int32{})
        Assert.Equal(
            "family_split",
            Assert.Throws[ContractError](() -> RegressionFamily.Fit("r", tag, x, y, "ridge", 0, outOfRange)).Code
        )
        let overlap = FamilySplit([]int32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, []int32{9}, []int32{})
        Assert.Equal(
            "family_examples",
            Assert.Throws[ContractError](() -> RegressionFamily.Fit("r", tag, x, y, "ridge", 0, overlap)).Code
        )
        let small = FamilySplit([]int32{0, 1, 2, 3, 4, 5, 6, 7, 8}, []int32{}, []int32{})
        Assert.Equal(
            "family_examples",
            Assert.Throws[ContractError](() -> RegressionFamily.Fit("r", tag, x, y, "ridge", 0, small)).Code
        )
    }
}
