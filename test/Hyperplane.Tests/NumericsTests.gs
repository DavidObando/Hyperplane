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
        Assert.Throws[ArgumentException](() -> ThresholdCalibration.Search([][]float64{[]float64{0.4, 0.4}}, []int32{0}, 0.5))
        Assert.ThrowsAny[OperationCanceledException](() -> ThresholdCalibration.Search(p, y, 0.5, CancellationToken(true)))
        let tie = ThresholdCalibration.Search(
            [][]float64{[]float64{0.5, 0, 0.5}, []float64{0, 0, 1}},
            []int32{0, 2}, 1.0
        )
        Assert.Equal(0.5, tie.Threshold!!)
        Assert.Equal(0.5, tie.Coverage, 12)
        let cannotRejectCertain = ThresholdCalibration.Search(
            [][]float64{[]float64{1, 0, 0}}, []int32{1}, 1.0
        )
        Assert.Null(cannotRejectCertain.Threshold)
    }

    @Fact
    public func LbfgsRejectsNonfiniteInitialValuesAndBacktracksInvalidTrials() {
        for bad in []float64{Double.NaN, Double.PositiveInfinity} {
            Assert.Equal("optimizer_nonfinite", Assert.Throws[ContractError](
                () -> Lbfgs().Minimize([]float64{0}, (x, g) -> bad)).Code)
            Assert.Equal("optimizer_nonfinite", Assert.Throws[ContractError](
                () -> Lbfgs().Minimize([]float64{0}, (x, g) -> {
                    g[0] = bad
                    return 0.0
                })).Code)
        }
        for gradientBad in []bool{false, true} {
            let x = []float64{0}
            let result = Lbfgs().Minimize(x, (p, g) -> {
                if p[0] > 5 {
                    g[0] = if gradientBad { Double.NaN } else { 1.0 }
                    return if gradientBad { 1.0 } else { Double.NaN }
                }
                g[0] = 2.0 * (p[0] - 10.0)
                return (p[0] - 10.0) * (p[0] - 10.0)
            })
            Assert.True(Double.IsFinite(x[0]) && x[0] > 0 && x[0] <= 5)
            Assert.True(Double.IsFinite(result.Value))
        }
    }

    @Fact
    public func TemperatureMasksRemainFiniteAndMatchEquivalentTwoClassRows() {
        let masked = [][]float64{[]float64{2, -1, Double.NegativeInfinity}, []float64{-1, 2, Double.NegativeInfinity},
            []float64{1, 0, Double.NegativeInfinity}, []float64{0, 1, Double.NegativeInfinity}}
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
        }
        Fixture.Close(Fixture.Vec64(f["softmax"]), Prob.Softmax(x, 0.7), 1e-12)
        Assert.Equal(Js.Num(f["logsumexp"])!!, Prob.LogSumExp(x), 12)
        let q = f["quantiles"]!!.AsObject()
        for kv in q {
            Assert.Equal(Js.Num(kv.Value)!!, Prob.Quantile(x, Double.Parse(kv.Key, System.Globalization.CultureInfo.InvariantCulture)), 12)
        }
    }

    @Fact
    public func SoftmaxIsStableForLargeLogits() {
        let p = Prob.Softmax([]float64{1000.0, 1000.0, -1000.0})
        Assert.Equal(0.5, p[0], 12)
        Assert.Equal(0.0, p[2], 12)
    }

    @Fact
    public func LbfgsSolvesQuadratic() {
        let x = []float64{5.0, -3.0}
        let result = Lbfgs().Minimize(x, (p, g) -> {
            g[0] = 2.0 * (p[0] - 1.0)
            g[1] = 20.0 * (p[1] + 2.0)
            return (p[0] - 1.0) * (p[0] - 1.0) + 10.0 * (p[1] + 2.0) * (p[1] + 2.0)
        })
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
