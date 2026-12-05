package Hyperplane

import System
import System.Numerics
import System.Runtime.InteropServices

// Dense vector helpers. Vectors are float32 at the API boundary; reductions accumulate in float64.
public shared class VectorMath {
    public func Dot(a[]float32, b[]float32) float64 {
        return DotSpan(a.AsSpan(), b.AsSpan())
    }

    internal func DotSpan(a ReadOnlySpan[float32], b ReadOnlySpan[float32]) float64 {
        let n = a.Length
        if n == 0 {
            return 0.0
        }
        let sb = b.Slice(0, n)
        var i = 0
        var s = 0.0
        if Vector.IsHardwareAccelerated && n >= Vector[float32].Count {
            let va = MemoryMarshal.Cast[float32, Vector[float32]](a)
            let vb = MemoryMarshal.Cast[float32, Vector[float32]](sb)
            let vecCount = va.Length
            var accLo0 = Vector[float64].Zero
            var accHi0 = Vector[float64].Zero
            var accLo1 = Vector[float64].Zero
            var accHi1 = Vector[float64].Zero
            var v = 0
            let limit2 = vecCount - 2
            while v <= limit2 {
                Vector.Widen(va[v], out let aLo0, out let aHi0)
                Vector.Widen(vb[v], out let bLo0, out let bHi0)
                accLo0 += aLo0 * bLo0
                accHi0 += aHi0 * bHi0
                Vector.Widen(va[v + 1], out let aLo1, out let aHi1)
                Vector.Widen(vb[v + 1], out let bLo1, out let bHi1)
                accLo1 += aLo1 * bLo1
                accHi1 += aHi1 * bHi1
                v += 2
            }
            while v < vecCount {
                Vector.Widen(va[v], out let aLo, out let aHi)
                Vector.Widen(vb[v], out let bLo, out let bHi)
                accLo0 += aLo * bLo
                accHi0 += aHi * bHi
                v += 1
            }
            s = Vector.Sum((accLo0 + accHi0) + (accLo1 + accHi1))
            i = vecCount * Vector[float32].Count
        }
        while i < n {
            s += float64(a[i]) * float64(sb[i])
            i += 1
        }
        return s
    }

    public func Dot64(a[]float64, b[]float64) float64 {
        var s = 0.0
        for i in 0 ... a.Length {
            s += a[i] * b[i]
        }
        return s
    }

    public func Norm(a[]float32) float64 {
        return Math.Sqrt(Dot(a, a))
    }

    // Returns a unit-norm copy; vectors with norm below 1e-12 are divided by 1e-12 (torch F.normalize semantics).
    public func Normalize(a[]float32)[]float32 {
        let n = Math.Max(Norm(a), 1e-12)
        let r = [a.Length]float32
        for i in 0 ... a.Length {
            r[i] = float32(float64(a[i]) / n)
        }
        return r
    }

    public func Normalize64(a[]float64)[]float64 {
        let n = Math.Max(Math.Sqrt(Dot64(a, a)), 1e-12)
        let r = [a.Length]float64
        for i in 0 ... a.Length {
            r[i] = a[i] / n
        }
        return r
    }

    public func NormalizeRows(rows[][]float32)[][]float32 {
        let r = [rows.Length][]float32
        for i in 0 ... rows.Length {
            r[i] = Normalize(rows[i])
        }
        return r
    }

    public func Cosine(a[]float32, b[]float32) float64 {
        let d = Norm(a) * Norm(b)
        return if d <= 1e-24 {
            0.0
        } else {
            Dot(a, b) / d
        }
    }

    public func SquaredDistance(a[]float32, b[]float32) float64 {
        var s = 0.0
        for i in 0 ... a.Length {
            let d = float64(a[i]) - float64(b[i])
            s += d * d
        }
        return s
    }

    public func Centroid(rows[][]float32)[]float64 {
        let dim = rows[0].Length
        let c = [dim]float64
        for row in rows {
            for j in 0 ... dim {
                c[j] += float64(row[j])
            }
        }
        for j in 0 ... dim {
            c[j] /= float64(rows.Length)
        }
        return c
    }

    public func ToFloat64(a[]float32)[]float64 {
        let r = [a.Length]float64
        for i in 0 ... a.Length {
            r[i] = float64(a[i])
        }
        return r
    }

    public func ToFloat32(a[]float64)[]float32 {
        let r = [a.Length]float32
        for i in 0 ... a.Length {
            r[i] = float32(a[i])
        }
        return r
    }

    public func IsFinite(a[]float32) bool {
        for v in a {
            if !Single.IsFinite(v) {
                return false
            }
        }
        return true
    }

    public func IsFinite64(a[]float64) bool {
        for v in a {
            if !Double.IsFinite(v) {
                return false
            }
        }
        return true
    }

    // Validates a rectangular, finite, nonzero set of vectors with the given width (width <= 0 accepts any).
    public func CheckRows(rows[][]float32, width int32) bool {
        if rows.Length == 0 {
            return false
        }
        let w = if width > 0 {
            width
        } else {
            rows[0].Length
        }
        for row in rows {
            if row.Length != w || !IsFinite(row) || Norm(row) <= 1e-12 {
                return false
            }
        }
        return true
    }

    internal func CheckFeatureRows(rows[][]float32, width int32) bool {
        if rows.Length == 0 {
            return false
        }
        for row in rows {
            OperationScope.Check()
            if row.Length != width || !IsFinite(row) {
                return false
            }
        }
        return true
    }
}
