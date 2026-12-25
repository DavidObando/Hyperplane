package Hyperplane.Tests

import Hyperplane
import System
import System.Threading
import Xunit

public class NumericsTests {
    @Fact
    public func PlattFitsBinaryProbabilitiesAndRejectsDegenerateData() {
        let scores = []float64{-2, -2, -2, -2, 2, 2, 2, 2}
        let targets = []int32{0, 0, 0, 1, 0, 1, 1, 1}
        let model = PlattCalibration.Fit(scores, targets)
        Assert.Equal(0.25, model.Probability(-2), 5)
        Assert.Equal(0.75, model.Probability(2), 5)
        // Shifted scores must be centered through optimization and prediction without cancellation even at 1e16.
        let shifted = []float64{999998.0, 999998.0, 999998.0, 999998.0, 1000002.0, 1000002.0, 1000002.0, 1000002.0}
        let shiftedModel = PlattCalibration.Fit(shifted, targets)
        Assert.Equal(0.25, shiftedModel.Probability(999998.0), 5)
        Assert.Equal(0.75, shiftedModel.Probability(1000002.0), 5)
        let hugeOffset = 1e16
        let hugeShifted = []float64{
            hugeOffset - 2.0,
            hugeOffset - 2.0,
            hugeOffset - 2.0,
            hugeOffset - 2.0,
            hugeOffset + 2.0,
            hugeOffset + 2.0,
            hugeOffset + 2.0,
            hugeOffset + 2.0
        }
        let hugeModel = PlattCalibration.Fit(hugeShifted, targets)
        Assert.Equal(0.25, hugeModel.Probability(hugeOffset - 2.0), 5)
        Assert.Equal(0.75, hugeModel.Probability(hugeOffset + 2.0), 5)
        // Unevenly populated shifted scores near 1e16 must preserve the centering offset accurately.
        let unevenScores = []float64{
            hugeOffset - 2.0,
            hugeOffset - 2.0,
            hugeOffset - 2.0,
            hugeOffset - 2.0,
            hugeOffset + 2.0,
            hugeOffset + 2.0,
            hugeOffset + 2.0,
            hugeOffset + 2.0,
            hugeOffset + 2.0,
            hugeOffset + 2.0,
            hugeOffset + 2.0,
            hugeOffset + 2.0
        }
        let unevenTargets = []int32{0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1}
        let unevenModel = PlattCalibration.Fit(unevenScores, unevenTargets)
        Assert.Equal(0.25, unevenModel.Probability(hugeOffset - 2.0), 5)
        Assert.Equal(0.75, unevenModel.Probability(hugeOffset + 2.0), 5)
        // Extreme finite scores with zero slope must not overflow (score - center) into 0 * -Infinity = NaN.
        let extremeModel = PlattCalibration.Fit([]float64{1e308, 1e308, 1.1e308, 1.1e308}, []int32{0, 1, 0, 1})
        Assert.Equal(0.0, extremeModel.Slope, 12)
        Assert.Equal(0.5, extremeModel.Probability(-1e308), 12)
        // Balanced subnormal scores must not underflow span or std into NaN when the optimal slope is zero.
        let subnormal = []float64{0.0, 0.0, Double.Epsilon, Double.Epsilon}
        let subnormalModel = PlattCalibration.Fit(subnormal, []int32{0, 1, 0, 1})
        Assert.Equal(0.0, subnormalModel.Slope, 12)
        Assert.Equal(0.5, subnormalModel.Probability(0.0), 12)
        Assert.Equal(0.5, subnormalModel.Probability(Double.Epsilon), 12)
        Assert.Throws[ArgumentException](() -> PlattCalibration.Fit([]float64{1, 1}, []int32{0, 1}))
        Assert.Throws[ArgumentException](() -> PlattCalibration.Fit([]float64{1, 2}, []int32{1, 1}))
        Assert.Throws[ArgumentException](() -> PlattCalibration.Fit([]float64{1, 2}, []int32{0, 1}))
        Assert.Throws[ArgumentException](() -> PlattCalibration.Fit([]float64{1, Double.NaN}, []int32{0, 1}))
        let cancelled = CancellationToken(true)
        Assert.ThrowsAny[OperationCanceledException](() -> PlattCalibration.Fit(scores, targets, cancelled))
    }

    @Fact
    public func SelectiveThresholdIncludesTiesAndExcludesNone() {
        let p = [][]float64{
            []float64{0.8, 0.1, 0.1},
            []float64{0.8, 0.1, 0.1},
            []float64{0.1, 0.7, 0.2},
            []float64{0.1, 0.1, 0.8}
        }
        let y = []int32{0, 1, 1, 2}
        let result = ThresholdCalibration.Search(p, y, 0.6)
        Assert.Equal(0.7, result.Threshold!!)
        Assert.Equal(0.75, result.Coverage, 12)
        Assert.Equal(2.0 / 3.0, result.Accuracy!!, 12)
        let unattainable = ThresholdCalibration.Search(p, y, 0.9)
        Assert.Null(unattainable.Threshold)
        Assert.Equal(0.0, unattainable.Coverage)
        Assert.Throws[ArgumentException](() -> ThresholdCalibration.Search(p, y, Double.NaN))
        Assert.Throws[ArgumentException](
            () -> ThresholdCalibration.Search([][]float64{[]float64{0.4, 0.4}}, []int32{0}, 0.5)
        )
        Assert.ThrowsAny[OperationCanceledException](
            () -> ThresholdCalibration.Search(p, y, 0.5, CancellationToken(true))
        )
        let tie = ThresholdCalibration.Search(
            [][]float64{[]float64{0.5, 0, 0.5}, []float64{0, 0, 1}},
            []int32{0, 2},
            1.0
        )
        Assert.Equal(0.5, tie.Threshold!!)
        Assert.Equal(0.5, tie.Coverage, 12)
        let cannotRejectCertain = ThresholdCalibration.Search([][]float64{[]float64{1, 0, 0}}, []int32{1}, 1.0)
        Assert.Null(cannotRejectCertain.Threshold)
    }

    @Fact
    public func LbfgsRejectsNonfiniteInitialValuesAndBacktracksInvalidTrials() {
        for bad in[]float64{Double.NaN, Double.PositiveInfinity} {
            Assert.Equal(
                "optimizer_nonfinite",
                Assert.Throws[ContractError](() -> Lbfgs().Minimize([]float64{0}, (x, g) -> bad)).Code
            )
            Assert.Equal(
                "optimizer_nonfinite",
                Assert.Throws[ContractError](
                    () -> Lbfgs().Minimize(
                        []float64{0},
                        (x, g) -> {
                            g[0] = bad
                            return 0.0
                        }
                    )
                )
                    .Code
            )
        }
        for gradientBad in[]bool{false, true} {
            let x = []float64{0}
            let result = Lbfgs().Minimize(
                x,
                (p, g) -> {
                    if p[0] > 5 {
                        g[0] = if gradientBad {
                            Double.NaN
                        } else {
                            1.0
                        }
                        return if gradientBad {
                            1.0
                        } else {
                            Double.NaN
                        }
                    }
                    g[0] = 2.0 * (p[0] - 10.0)
                    return (p[0] - 10.0) * (p[0] - 10.0)
                }
            )
            Assert.True(Double.IsFinite(x[0]) && x[0] > 0 && x[0] <= 5)
            Assert.True(Double.IsFinite(result.Value))
        }
        // Exhausting all 25 StrongWolfe expansion iterations must fall back to the last valid trial
        // when the 25th trial is non-finite, fails Armijo, or fails monotonic decrease relative to fPrev.
        for mode in[]string{"nonfinite", "armijo", "monotonic"} {
            var calls = 0
            var lastValidX = 0.0
            let expanded = []float64{0}
            let expandedResult = Lbfgs(){MaxIterations = 1}.Minimize(
                expanded,
                (p, g) -> {
                    calls += 1
                    if calls == 26 {
                        lastValidX = p[0]
                    }
                    if calls == 27 {
                        if mode == "nonfinite" {
                            g[0] = Double.NaN
                            return Double.PositiveInfinity
                        }
                        if mode == "armijo" {
                            g[0] = -1.0
                            return 100.0
                        }
                        // Satisfies Armijo (-lastValidX + 1.0 < -1e-4 * p[0] for p[0] <= 10 * lastValidX)
                        // while failing monotonicity (fNew >= fPrev = -lastValidX).
                        g[0] = -1.0
                        return -lastValidX + 1.0
                    }
                    g[0] = -1.0
                    return -p[0]
                }
            )
            Assert.Equal(27, calls)
            Assert.Equal(lastValidX, expanded[0], 12)
            Assert.Equal(-lastValidX, expandedResult.Value, 12)
        }

        // History == 0 works (steepest descent with strong Wolfe) and negative History is rejected.
        let x0 = []float64{5.0}
        let zeroHist = Lbfgs(){History = 0}.Minimize(
            x0,
            (p, g) -> {
                g[0] = 2.0 * (p[0] - 1.0)
                return (p[0] - 1.0) * (p[0] - 1.0)
            }
        )
        Assert.Equal(1.0, x0[0], 6)
        Assert.True(zeroHist.Value < 1e-10)
        Assert.Throws[ArgumentOutOfRangeException](() -> Lbfgs(){History = -1}.Minimize([]float64{0}, (p, g) -> 0.0))

        // A single Lbfgs instance can be reused safely across concurrent Minimize calls.
        let reused = Lbfgs()
        let single = reused.Minimize(
            []float64{5.0, -3.0},
            (p, g) -> {
                g[0] = 2.0 * (p[0] - 1.0)
                g[1] = 20.0 * (p[1] + 2.0)
                return (p[0] - 1.0) * (p[0] - 1.0) + 10.0 * (p[1] + 2.0) * (p[1] + 2.0)
            }
        )
        let counts = [16]int32
        System
            .Threading
            .Tasks
            .Parallel
            .For(
            0,
            counts.Length,
            idx -> {
                let v = []float64{5.0, -3.0}
                let r = reused.Minimize(
                    v,
                    (p, g) -> {
                        g[0] = 2.0 * (p[0] - 1.0)
                        g[1] = 20.0 * (p[1] + 2.0)
                        return (p[0] - 1.0) * (p[0] - 1.0) + 10.0 * (p[1] + 2.0) * (p[1] + 2.0)
                    }
                )
                counts[idx] = r.Evaluations
            }
        )
        for c in counts {
            Assert.Equal(single.Evaluations, c)
        }
    }

    @Fact
    public func LogProbabilitiesAndTemperatureAreInvariantToLargeCommonOffsets() {
        let tied = []float64{1e16, 1e16, Double.NegativeInfinity}
        Assert.Equal(Math.Log(2.0), Prob.CrossEntropy(tied, 0), 14)
        Assert.Equal(-Math.Log(2.0), Prob.LogSoftmax(tied)[1], 14)
        Assert.Equal(Double.NegativeInfinity, Prob.LogSoftmax(tied)[2])
        let targets = []int32{0, 0, 0, 1}
        let plain = []float64{2, 0}
        let row = []float64{1e16 + 2, 1e16, Double.NegativeInfinity}
        let shifted = TemperatureCalibration.Fit([][]float64{row, row, row, row}, targets)
        Assert.Equal(TemperatureCalibration.Fit([][]float64{plain, plain, plain, plain}, targets), shifted, 12)
        Assert.True(Math.Abs(shifted - 2.0 / Math.Log(3.0)) < 1e-5)
    }

    @Fact
    public func SoftmaxScalesFiniteGapsWithoutOverflow() {
        Assert.Equal([]float64{0.5, 0.5}, Prob.Softmax([]float64{1e308, 1e308}, 0.25))
        let p = Prob.Softmax([]float64{1e308, -1e308}, 1e308)
        Assert.Equal(Prob.Sigmoid(-2.0), p[1], 14)
    }

    @Fact
    public func CalibrationRejectsEmptyOrMisalignedEvidence() {
        let p = [][]float64{[]float64{0.9, 0.1}, []float64{0.1, 0.9}}
        let labels = []int32{0, 1}
        Assert.Throws[ArgumentException](() -> FamilyMath.DebiasedEce([][]float64{}, []int32{}))
        Assert.Throws[ArgumentException](() -> FamilyMath.DebiasedEce(p, labels, 0))
        Assert.Throws[ArgumentException](() -> FamilyMath.DebiasedEce(p, []int32{0, 2}))
        Assert.Throws[ArgumentException](() -> FamilyMath.EceInterval(p, labels, groups: []string{"a"}))
        Assert.Throws[ArgumentException](() -> FamilyMath.EceInterval(p, labels, repeats: 0))
        Assert.Throws[ArgumentException](() -> FamilyMath.EceInterval(p, []int32{0}))
        p[1][0] = Double.NaN
        Assert.Throws[ArgumentException](() -> FamilyMath.DebiasedEce(p, labels))
    }

    @Fact
    public func TemperatureMasksRemainFiniteAndMatchEquivalentTwoClassRows() {
        let masked = [][]float64{
            []float64{2, -1, Double.NegativeInfinity},
            []float64{-1, 2, Double.NegativeInfinity},
            []float64{1, 0, Double.NegativeInfinity},
            []float64{0, 1, Double.NegativeInfinity}
        }
        let plain = [][]float64{[]float64{2, -1}, []float64{-1, 2}, []float64{1, 0}, []float64{0, 1}}
        let targets = []int32{0, 1, 1, 0}
        let actual = TemperatureCalibration.Fit(masked, targets)
        Assert.True(Double.IsFinite(actual) && actual > 0)
        Assert.Equal(TemperatureCalibration.Fit(plain, targets), actual, 10)
        Assert.Throws[ArgumentException](() -> TemperatureCalibration.Fit(masked, []int32{2, 1, 1, 0}))
    }

    @Fact
    public func GeluSoftmaxAndQuantilesMatchTorch() {
        let f = Fixture.Load("numerics.json")
        let x = Fixture.Vec64(f["x"])
        let gelu = Fixture.Vec64(f["gelu"])
        for i in 0 ... x.Length {
            Assert.Equal(gelu[i], Prob.Gelu(x[i]), 12)
            let (gVal, cdf) = Prob.GeluWithCdf(x[i])
            Assert.Equal(gelu[i], gVal, 12)
            Assert.Equal(Prob.GeluGrad(x[i]), Prob.GeluGradFromCdf(x[i], cdf), 14)
        }
        // Verify Cody rational Erf accuracy across all four piecewise regions, boundaries, and special values.
        Assert.True(Double.IsNaN(Prob.Erf(Double.NaN)))
        Assert.Equal(0L, BitConverter.DoubleToInt64Bits(Prob.Erf(0.0)))
        Assert.Equal(BitConverter.DoubleToInt64Bits(-0.0), BitConverter.DoubleToInt64Bits(Prob.Erf(-0.0)))
        Assert.Equal(1.0, Prob.Erf(Double.PositiveInfinity))
        Assert.Equal(-1.0, Prob.Erf(Double.NegativeInfinity))
        let testPoints = []float64{
            -28.0,
            -27.0,
            -10.0,
            -4.5,
            -4.0,
            -3.0,
            -1.0,
            -0.46875,
            -0.1,
            -1e-8,
            1e-8,
            0.1,
            0.46875,
            0.5,
            1.0,
            2.0,
            3.0,
            4.0,
            4.5,
            10.0,
            27.0,
            28.0
        }
        for v in testPoints {
            let actual = Prob.Erf(v)
            let ax = Math.Abs(v)
            var expected = 1.0
            if ax < 3.0 {
                var term = ax
                var sum = ax
                let x2 = ax * ax
                var n = 0
                while Math.Abs(term) > 1e-17 * Math.Abs(sum) && n < 200 {
                    n += 1
                    term *= -x2 / float64(n)
                    sum += term / float64(2 * n + 1)
                }
                expected = 2.0 / Math.Sqrt(Math.PI) * sum
            } else if ax <= 27.0 {
                var cf = ax
                var k = 60
                while k >= 1 {
                    cf = ax + float64(k) * 0.5 / cf
                    k -= 1
                }
                expected = 1.0 - Math.Exp(-ax * ax) / Math.Sqrt(Math.PI) / cf
            }
            if v < 0.0 {
                expected = -expected
            }
            Assert.True(Math.Abs(actual - expected) < 1e-14, "Erf($v): actual=$actual expected=$expected")
        }
        Fixture.Close(Fixture.Vec64(f["softmax"]), Prob.Softmax(x, 0.7), 1e-12)
        Assert.Equal(Js.Num(f["logsumexp"])!!, Prob.LogSumExp(x), 12)
        let q = f["quantiles"]!!.AsObject()
        for kv in q {
            Assert.Equal(
                Js.Num(kv.Value)!!,
                Prob.Quantile(x, Double.Parse(kv.Key, System.Globalization.CultureInfo.InvariantCulture)),
                12
            )
        }
    }

    @Fact
    public func SoftmaxIsStableForLargeLogits() {
        let p = Prob.Softmax([]float64{1000.0, 1000.0, -1000.0})
        Assert.Equal(0.5, p[0], 12)
        // Dot64 SIMD lane overflow on cancelling extremes must fall back to sequential order instead of NaN.
        let extremeA = []float64{1e308, 1e308, 1e308, 1e308, 1e308, 1e308}
        let extremeB = []float64{1.0, -1.0, 1.0, -1.0, 1.0, -1.0}
        Assert.Equal(0.0, VectorMath.Dot64(extremeA, extremeB))
        Assert.Equal(0.0, p[2], 12)
        for badTemp in[]float64{0.0, -1.0, Double.NaN, Double.PositiveInfinity} {
            Assert.Throws[ArgumentOutOfRangeException](() -> Prob.Softmax([]float64{1.0, 2.0}, badTemp))
        }
        Assert.True(Double.IsNaN(Prob.LogSumExp([]float64{Double.NaN})))
        Assert.True(Double.IsNaN(Prob.LogSumExp([]float64{Double.NaN, Double.NegativeInfinity})))
        Assert.True(Double.IsNaN(Prob.LogSumExp([]float64{Double.PositiveInfinity, Double.NaN})))
        Assert.Equal(Double.PositiveInfinity, Prob.LogSumExp([]float64{Double.PositiveInfinity, 1.0}))
        Assert.Throws[ArgumentException](() -> Prob.ArgMax([0]float64))
        Assert.Equal(1, Prob.ArgMax([]float64{Double.NaN, -5.0, -10.0}))
        Assert.Equal(0, Prob.ArgMax([]float64{Double.NaN, Double.NaN}))
    }

    @Fact
    public func LbfgsSolvesQuadratic() {
        let x = []float64{5.0, -3.0}
        let result = Lbfgs().Minimize(
            x,
            (p, g) -> {
                g[0] = 2.0 * (p[0] - 1.0)
                g[1] = 20.0 * (p[1] + 2.0)
                return (p[0] - 1.0) * (p[0] - 1.0) + 10.0 * (p[1] + 2.0) * (p[1] + 2.0)
            }
        )
        Assert.Equal(1.0, x[0], 6)
        Assert.Equal(-2.0, x[1], 6)
        Assert.True(result.Value < 1e-10)
    }

    @Fact
    public func CholeskyAndEigenSolveSymmetricSystems() {
        let a = []float64{4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0}
        let b = []float64{1.0, 2.0, 3.0}
        let x = Linalg.CholeskySolve(a, b, 3)
        for i in 0 ... 3 {
            var acc = 0.0
            for j in 0 ... 3 {
                acc += a[i * 3 + j] * x[j]
            }
            Assert.Equal(b[i], acc, 10)
        }
        let (values, vectors) = Linalg.SymmetricEigen(a, 3)
        for k in 0 ... 3 {
            for i in 0 ... 3 {
                var acc = 0.0
                for j in 0 ... 3 {
                    acc += a[i * 3 + j] * vectors[j * 3 + k]
                }
                Assert.Equal(values[k] * vectors[i * 3 + k], acc, 9)
            }
        }
        // NaN and Inf pivots must fail Cholesky; n == 0 returns empty outputs; n < 0 throws ArgumentOutOfRangeException.
        Assert.Throws[InvalidOperationException](
            () -> Linalg.CholeskySolve([]float64{Double.NaN, 0.0, 0.0, 1.0}, []float64{1.0, 1.0}, 2)
        )
        Assert.Throws[InvalidOperationException](
            () -> Linalg.CholeskySolve([]float64{Double.PositiveInfinity}, []float64{1.0}, 1)
        )
        Assert.Empty(Linalg.CholeskySolve([0]float64, [0]float64, 0))
        Assert.Throws[ArgumentOutOfRangeException](() -> Linalg.CholeskySolve([0]float64, [0]float64, -1))
        let (emptyValues, emptyVectors) = Linalg.SymmetricEigen([0]float64, 0)
        Assert.Empty(emptyValues)
        Assert.Empty(emptyVectors)
        Assert.Throws[ArgumentOutOfRangeException](() -> Linalg.SymmetricEigen([0]float64, -1))
    }

    @Fact
    public func RngIsDeterministic() {
        let a = Rng(42)
        let b = Rng(42)
        for _ in 0 ... 10 {
            Assert.Equal(a.NextUInt64(), b.NextUInt64())
        }
        let p = Rng(1).Permutation(50)
        Array.Sort(p)
        for i in 0 ... 50 {
            Assert.Equal(i, p[i])
        }
    }
}
