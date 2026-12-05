package Hyperplane

import System
import System.Runtime.InteropServices
import System.Runtime.Intrinsics

// Dense vector helpers. Vectors are float32 at the API boundary; reductions accumulate in float64.
public shared class VectorMath {
    public func Dot(a[]float32, b[]float32) float64 {
        return DotSpan(a.AsSpan(), b.AsSpan(), 0.0)
    }

    internal func DotSpan(a ReadOnlySpan[float32], b ReadOnlySpan[float32], initial float64 = 0.0) float64 {
        let n = a.Length
        if n == 0 {
            return initial
        }
        let sb = b.Slice(0, n)
        var i = 0
        var s = initial
        // Use fixed-width Vector128 so JIT and NativeAOT share identical reduction order and bit-exact results.
        if Vector128.IsHardwareAccelerated && n >= Vector128[float32].Count {
            let va = MemoryMarshal.Cast[float32, Vector128[float32]](a)
            let vb = MemoryMarshal.Cast[float32, Vector128[float32]](sb)
            let vecCount = va.Length
            var accLo0 = Vector128.Create(initial, 0.0)
            var accHi0 = Vector128[float64].Zero
            var accLo1 = Vector128[float64].Zero
            var accHi1 = Vector128[float64].Zero
            var v = 0
            let limit2 = vecCount - 2
            while v <= limit2 {
                let (aLo0, aHi0) = Vector128.Widen(va[v])
                let (bLo0, bHi0) = Vector128.Widen(vb[v])
                accLo0 += aLo0 * bLo0
                accHi0 += aHi0 * bHi0
                let (aLo1, aHi1) = Vector128.Widen(va[v + 1])
                let (bLo1, bHi1) = Vector128.Widen(vb[v + 1])
                accLo1 += aLo1 * bLo1
                accHi1 += aHi1 * bHi1
                v += 2
            }
            while v < vecCount {
                let (aLo, aHi) = Vector128.Widen(va[v])
                let (bLo, bHi) = Vector128.Widen(vb[v])
                accLo0 += aLo * bLo
                accHi0 += aHi * bHi
                v += 1
            }
            let sum = (accLo0 + accHi0) + (accLo1 + accHi1)
            s = sum.GetElement(0) + sum.GetElement(1)
            i = vecCount * Vector128[float32].Count
        }
        while i < n {
            s += float64(a[i]) * float64(sb[i])
            i += 1
        }
        return s
    }

    public func Dot64(a[]float64, b[]float64) float64 {
        let n = a.Length
        if n == 0 {
            return 0.0
        }
        let sa = a.AsSpan()
        let sb = b.AsSpan(0, n)
        var i = 0
        var s = 0.0
        // Fixed-width Vector128 preserves identical reduction order across JIT and NativeAOT.
        if Vector128.IsHardwareAccelerated && n >= Vector128[float64].Count {
            let va = MemoryMarshal.Cast[float64, Vector128[float64]](sa)
            let vb = MemoryMarshal.Cast[float64, Vector128[float64]](sb)
            let vecCount = va.Length
            var acc0 = Vector128[float64].Zero
            var acc1 = Vector128[float64].Zero
            var v = 0
            let limit2 = vecCount - 2
            while v <= limit2 {
                acc0 += va[v] * vb[v]
                acc1 += va[v + 1] * vb[v + 1]
                v += 2
            }
            while v < vecCount {
                acc0 += va[v] * vb[v]
                v += 1
            }
            let sum = acc0 + acc1
            s = sum.GetElement(0) + sum.GetElement(1)
            i = vecCount * Vector128[float64].Count
        }
        while i < n {
            s += sa[i] * sb[i]
            i += 1
        }
        if !Double.IsFinite(s) {
            // Fall back to sequential order if parallel lane sums overflowed on cancelling extremes.
            var exact = 0.0
            for j in 0 ... n {
                exact += sa[j] * sb[j]
            }
            return exact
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
