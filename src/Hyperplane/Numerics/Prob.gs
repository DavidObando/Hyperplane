package Hyperplane

import System
import System.Collections.Generic

// Keep non-overlapping roundoff terms: a single compensation can itself lose a smaller residual.
internal class PartialSum {
    private let parts List[float64] = List[float64]()

    internal func Add(value float64) {
        var x = value
        var kept = 0
        for i in 0 ... parts.Count {
            var y = parts[i]
            if Math.Abs(x) < Math.Abs(y) {
                x, y = y, x
            }
            // FastTwoSum: high + low equals the exact sum when |x| >= |y|.
            let high = x + y
            let low = y - (high - x)
            if low != 0.0 {
                parts[kept] = low
                kept += 1
            }
            x = high
        }
        if kept < parts.Count {
            parts.RemoveRange(kept, parts.Count - kept)
        }
        parts.Add(x)
    }

    internal func Total() float64 {
        var sum = 0.0
        for part in parts {
            sum += part
        }
        return sum
    }
}

// Numerically stable probability primitives.
public shared class Prob {
    public func LogSumExp(x[]float64) float64 {
        let (m, logSum) = LogNormalizer(x, x.Length)
        return m + logSum
    }

    // Keep the offset separate whenever the caller will subtract it again.
    internal func LogNormalizer(x[]float64, count int32)(float64, float64) {
        var m = Double.NegativeInfinity
        for i in 0 ... count {
            let v = x[i]
            if Double.IsNaN(v) {
                return Double.NaN, Double.NaN
            }
            if v > m {
                m = v
            }
        }
        if Double.IsNegativeInfinity(m) || Double.IsPositiveInfinity(m) {
            return m, 0.0
        }
        var s = 0.0
        for i in 0 ... count {
            s += Math.Exp(x[i] - m)
        }
        return m, Math.Log(s)
    }

    internal func ScaledGap(value float64, maximum float64, temperature float64) float64 {
        let gap = value - maximum
        if Double.IsInfinity(gap) && temperature > 1.0 {
            return value / temperature - maximum / temperature
        }
        return gap / temperature
    }

    // softmax(x / temperature).
    public func Softmax(x[]float64, temperature float64 = 1.0)[]float64 {
        let r = [x.Length]float64
        SoftmaxInto(x, temperature, r)
        return r
    }

    internal func SoftmaxInto(x[]float64, temperature float64, dest[]float64) {
        if !Double.IsFinite(temperature) || temperature <= 0.0 {
            throw ArgumentOutOfRangeException("temperature", "Temperature must be positive and finite")
        }
        let n = x.Length
        if n == 0 {
            return
        }
        var m = Double.NegativeInfinity
        for i in 0 ... n {
            m = Math.Max(m, x[i])
        }
        if !Double.IsFinite(m) {
            for i in 0 ... n {
                dest[i] = Math.Exp(x[i] - m)
            }
            return
        }
        var sum = 0.0
        for i in 0 ... n {
            let e = Math.Exp(ScaledGap(x[i], m, temperature))
            dest[i] = e
            sum += e
        }
        for i in 0 ... n {
            dest[i] /= sum
        }
    }

    public func LogSoftmax(x[]float64)[]float64 {
        let (m, logSum) = LogNormalizer(x, x.Length)
        let r = [x.Length]float64
        for i in 0 ... x.Length {
            r[i] = (x[i] - m) - logSum
        }
        return r
    }

    public func Sigmoid(x float64) float64 {
        return if x >= 0.0 {
            1.0 / (1.0 + Math.Exp(-x))
        } else {
            let e = Math.Exp(x)
            e / (1.0 + e)
        }
    }

    private const InvSqrt2 float64 = 0.70710678118654752440
    private const InvSqrt2Pi float64 = 0.39894228040143267794
    private const InvSqrtPi float64 = 0.56418958354775628695

    // Exact GELU, x * Phi(x), matching torch.nn.GELU() with approximate='none'.
    public func Gelu(x float64) float64 {
        return 0.5 * x * (1.0 + Erf(x * InvSqrt2))
    }

    internal func GeluWithCdf(x float64)(float64, float64) {
        let cdf = 0.5 * (1.0 + Erf(x * InvSqrt2))
        return (x * cdf, cdf)
    }

    // d/dx GELU(x) = Phi(x) + x * phi(x).
    public func GeluGrad(x float64) float64 {
        let cdf = 0.5 * (1.0 + Erf(x * InvSqrt2))
        return GeluGradFromCdf(x, cdf)
    }

    internal func GeluGradFromCdf(x float64, cdf float64) float64 {
        let pdf = Math.Exp(-0.5 * x * x) * InvSqrt2Pi
        return cdf + x * pdf
    }

    // Error function to ~1e-15 using Cody's piecewise rational Chebyshev approximation (Algorithm 715).
    public func Erf(x float64) float64 {
        if Double.IsNaN(x) || x == 0.0 {
            return x
        }
        let ax = Math.Abs(x)
        var result = 1.0
        if ax <= 0.46875 {
            let y = ax * ax
            var xnum = 1.85777706184603153e-1 * y
            var xden = y
            xnum = (xnum + 3.16112374387056560e00) * y
            xden = (xden + 2.36012909523441209e01) * y
            xnum = (xnum + 1.13864154151050156e02) * y
            xden = (xden + 2.44024637934444173e02) * y
            xnum = (xnum + 3.77485237685302021e02) * y
            xden = (xden + 1.28261652607737228e03) * y
            result = ax * (xnum + 3.20937758913846947e03) / (xden + 2.84423683343917062e03)
        } else if ax <= 4.0 {
            var xnum = 2.15311535474403846e-8 * ax
            var xden = ax
            xnum = (xnum + 5.64188496988670089e-1) * ax
            xden = (xden + 1.57449261107098347e01) * ax
            xnum = (xnum + 8.88314979438837594e00) * ax
            xden = (xden + 1.17693950891312499e02) * ax
            xnum = (xnum + 6.61191906371416295e01) * ax
            xden = (xden + 5.37181101862009858e02) * ax
            xnum = (xnum + 2.98635138197400131e02) * ax
            xden = (xden + 1.62138957456669019e03) * ax
            xnum = (xnum + 8.81952221241769090e02) * ax
            xden = (xden + 3.29079923573345963e03) * ax
            xnum = (xnum + 1.71204761263407058e03) * ax
            xden = (xden + 4.36261909014324716e03) * ax
            xnum = (xnum + 2.05107837782607147e03) * ax
            xden = (xden + 3.43936767414372164e03) * ax
            let erfc = (xnum + 1.23033935479799725e03) / (xden + 1.23033935480374942e03)
            let ysq = Math.Truncate(ax * 16.0) / 16.0
            let del = (ax - ysq) * (ax + ysq)
            result = 1.0 - Math.Exp(-ysq * ysq) * Math.Exp(-del) * erfc
        } else if ax < 27.0 {
            let y = 1.0 / (ax * ax)
            var xnum = 1.63153871373020978e-2 * y
            var xden = y
            xnum = (xnum + 3.05326634961232344e-1) * y
            xden = (xden + 2.56852019228982242e00) * y
            xnum = (xnum + 3.60344899949804439e-1) * y
            xden = (xden + 1.87295284992346047e00) * y
            xnum = (xnum + 1.25781726111229246e-1) * y
            xden = (xden + 5.27905102951428412e-1) * y
            xnum = (xnum + 1.60837851487422766e-2) * y
            xden = (xden + 6.05183413124413191e-2) * y
            let frac = y * (xnum + 6.58749161529837803e-4) / (xden + 2.33520497626869185e-3)
            let ysq = Math.Truncate(ax * 16.0) / 16.0
            let del = (ax - ysq) * (ax + ysq)
            let erfc = Math.Exp(-ysq * ysq) * Math.Exp(-del) * (InvSqrtPi - frac) / ax
            result = 1.0 - erfc
        }
        return if x < 0.0 {
            -result
        } else {
            result
        }
    }

    // Cross-entropy of softmax(logits) against an integer target.
    public func CrossEntropy(logits[]float64, target int32) float64 {
        let (m, logSum) = LogNormalizer(logits, logits.Length)
        return (m - logits[target]) + logSum
    }

    public func ArgMax(x[]float64) int32 {
        if x.Length == 0 {
            throw ArgumentException("Cannot compute ArgMax of an empty array")
        }
        var best = 0
        for i in 1 ... x.Length {
            if !Double.IsNaN(x[i]) && (Double.IsNaN(x[best]) || x[i] > x[best]) {
                best = i
            }
        }
        return best
    }

    public func Mean(x[]float64) float64 {
        var s = 0.0
        var positive = false
        var negative = false
        for v in x {
            s += v
            positive = positive || v > 0.0
            negative = negative || v < 0.0
        }
        if positive && negative {
            let scale = MaxMagnitude(x)
            if Double.IsFinite(scale) {
                // Reserve enough headroom for a same-sign prefix without shrinking ordinary data.
                let shift = if scale > Double.MaxValue / float64(x.Length) {
                    Math.ILogB(float64(x.Length - 1)) + 1
                } else {
                    0
                }
                let sum = PartialSum()
                for v in x {
                    sum.Add(
                        if shift == 0 {
                            v
                        } else {
                            Math.ScaleB(v, -shift)
                        }
                    )
                }
                return sum.Total() / Math.ScaleB(float64(x.Length), -shift)
            }
        }
        if !Double.IsFinite(s) {
            let scale = MaxMagnitude(x)
            if Double.IsFinite(scale) && scale > 0 {
                var scaled = 0.0
                for v in x {
                    scaled += v / scale
                }
                return (scaled / float64(x.Length)) * scale
            }
        }
        return s / float64(x.Length)
    }

    private func MaxMagnitude(x[]float64) float64 {
        var scale = 0.0
        for v in x {
            scale = Math.Max(scale, Math.Abs(v))
        }
        return scale
    }

    // Population standard deviation (numpy default ddof=0).
    public func Std(x[]float64) float64 {
        if x.Length == 0 {
            return Double.NaN
        }

        var origin = x[0]
        for v in x {
            origin = Math.Min(origin, v)
        }
        var scale = 0.0
        var finite = true
        for v in x {
            let delta = v - origin
            finite = finite && Double.IsFinite(delta)
            scale = Math.Max(scale, delta)
        }
        if finite {
            if scale == 0.0 {
                return 0.0
            }
            let total = PartialSum()
            for v in x {
                total.Add((v - origin) / scale)
            }
            let center = total.Total() / float64(x.Length)
            var squares = 0.0
            for v in x {
                let delta = (v - origin) / scale - center
                squares += delta * delta
            }
            return scale * Math.Sqrt(squares / float64(x.Length))
        }

        // Opposite-sign extremes can overflow subtraction from an observed minimum.
        let magnitude = MaxMagnitude(x)
        if Double.IsFinite(magnitude) && magnitude > 0.0 {
            let m = Mean(x)
            var squares = 0.0
            for v in x {
                let delta = v / magnitude - m / magnitude
                squares += delta * delta
            }
            return magnitude * Math.Min(1.0, Math.Sqrt(squares / float64(x.Length)))
        }
        return Double.NaN
    }

    // Quantile with linear interpolation (numpy default method).
    public func Quantile(values[]float64, q float64) float64 {
        let sorted = [values.Length]float64
        Array.Copy(values, sorted, values.Length)
        Array.Sort(sorted)
        let pos = q * float64(sorted.Length - 1)
        let lo = int32(Math.Floor(pos))
        let hi = Math.Min(lo + 1, sorted.Length - 1)
        let frac = pos - float64(lo)
        return sorted[lo] + (sorted[hi] - sorted[lo]) * frac
    }
}
