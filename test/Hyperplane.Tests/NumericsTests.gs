package Hyperplane.Tests

import Hyperplane
import System
import Xunit

public class NumericsTests {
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
