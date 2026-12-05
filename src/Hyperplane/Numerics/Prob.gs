package Hyperplane

import System

// Numerically stable probability primitives.
public shared class Prob {
    public func LogSumExp(x[]float64) float64 {
        var m = Double.NegativeInfinity
        for v in x {
            if Double.IsNaN(v) {
                return Double.NaN
            }
            if v > m {
                m = v
            }
        }
        if Double.IsNegativeInfinity(m) || Double.IsPositiveInfinity(m) {
            return m
        }
        var s = 0.0
        for v in x {
            s += Math.Exp(v - m)
        }
        return m + Math.Log(s)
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
        var hasNaN = false
        for i in 0 ... n {
            let scaled = x[i] / temperature
            dest[i] = scaled
            if Double.IsNaN(scaled) {
                hasNaN = true
            } else if scaled > m {
                m = scaled
            }
        }
        if hasNaN {
            for i in 0 ... n {
                dest[i] = Double.NaN
            }
            return
        }
        if Double.IsNegativeInfinity(m) || Double.IsPositiveInfinity(m) {
            for i in 0 ... n {
                dest[i] = Math.Exp(dest[i] - m)
            }
            return
        }
        var sum = 0.0
        for i in 0 ... n {
            let e = Math.Exp(dest[i] - m)
            dest[i] = e
            sum += e
        }
        for i in 0 ... n {
            dest[i] /= sum
        }
    }

    public func LogSoftmax(x[]float64)[]float64 {
        let lse = LogSumExp(x)
        let r = [x.Length]float64
        for i in 0 ... x.Length {
            r[i] = x[i] - lse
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

    // Exact GELU, x * Phi(x), matching torch.nn.GELU() with approximate='none'.
    public func Gelu(x float64) float64 {
        return 0.5 * x * (1.0 + Erf(x / Math.Sqrt(2.0)))
    }

    // d/dx GELU(x) = Phi(x) + x * phi(x).
    public func GeluGrad(x float64) float64 {
        let cdf = 0.5 * (1.0 + Erf(x / Math.Sqrt(2.0)))
        let pdf = Math.Exp(-0.5 * x * x) / Math.Sqrt(2.0 * Math.PI)
        return cdf + x * pdf
    }

    // Error function to ~1e-15: Taylor series for |x| < 3, continued fraction for erfc beyond.
    public func Erf(x float64) float64 {
        if Double.IsNaN(x) {
            return x
        }
        let ax = Math.Abs(x)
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
            let r = 2.0 / Math.Sqrt(Math.PI) * sum
            return if x < 0.0 {
                -r
            } else {
                r
            }
        }
        if ax > 27.0 {
            return if x < 0.0 {
                -1.0
            } else {
                1.0
            }
        }
        // erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + 1/2/(x + 1/(x + 3/2/(x + ...)))) evaluated bottom-up.
        var f = ax
        var k = 60
        while k >= 1 {
            f = ax + float64(k) * 0.5 / f
            k -= 1
        }
        let erfc = Math.Exp(-ax * ax) / Math.Sqrt(Math.PI) / f
        let r = 1.0 - erfc
        return if x < 0.0 {
            -r
        } else {
            r
        }
    }

    // Cross-entropy of softmax(logits) against an integer target.
    public func CrossEntropy(logits[]float64, target int32) float64 {
        return LogSumExp(logits) - logits[target]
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
        for v in x {
            s += v
        }
        return s / float64(x.Length)
    }

    // Population standard deviation (numpy default ddof=0).
    public func Std(x[]float64) float64 {
        let m = Mean(x)
        var s = 0.0
        for v in x {
            s += (v - m) * (v - m)
        }
        return Math.Sqrt(s / float64(x.Length))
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
