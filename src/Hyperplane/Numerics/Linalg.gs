package Hyperplane

import System
import System.Threading

// Dense linear algebra on row-major float64 arrays.
public shared class Linalg {
    // Solves A x = b for symmetric positive-definite A (n x n, row-major) by Cholesky factorization.
    public func CholeskySolve(
        a[]float64,
        b[]float64,
        n int32,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]float64 {
        using let operation = OperationScope.Enter(cancellationToken)
        if n < 0 {
            throw ArgumentOutOfRangeException("n", "Matrix dimension must be non-negative")
        }
        if n == 0 {
            return [0]float64
        }
        let l = [n * n]float64
        for i in 0 ... n {
            OperationScope.Check()
            for j in 0 ... i + 1 {
                var s = a[i * n + j]
                for k in 0 ... j {
                    s -= l[i * n + k] * l[j * n + k]
                }
                if i == j {
                    if !(s > 0.0) || !Double.IsFinite(s) {
                        throw InvalidOperationException("Matrix is not positive definite")
                    }
                    l[i * n + i] = Math.Sqrt(s)
                } else {
                    l[i * n + j] = s / l[j * n + j]
                }
            }
        }
        let y = [n]float64
        for i in 0 ... n {
            var s = b[i]
            for k in 0 ... i {
                s -= l[i * n + k] * y[k]
            }
            y[i] = s / l[i * n + i]
        }
        let x = [n]float64
        var i = n - 1
        while i >= 0 {
            OperationScope.Check()
            var s = y[i]
            for k in i + 1 ... n {
                s -= l[k * n + i] * x[k]
            }
            x[i] = s / l[i * n + i]
            i -= 1
        }
        return x
    }

    // Eigen-decomposition of a symmetric matrix: A = V diag(values) V^T, with eigenvectors in the columns of V
    // (row-major n x n). Householder tridiagonalization followed by the implicit QL algorithm (JAMA tred2/tql2).
    public func SymmetricEigen(a[]float64, n int32, cancellationToken CancellationToken = default(CancellationToken))(
        []float64,
        []float64
    ) {
        using let operation = OperationScope.Enter(cancellationToken)
        if n < 0 {
            throw ArgumentOutOfRangeException("n", "Matrix dimension must be non-negative")
        }
        if n == 0 {
            return ([0]float64, [0]float64)
        }
        let v = [n * n]float64
        Array.Copy(a, v, n * n)
        let d = [n]float64
        let e = [n]float64
        Tred2(v, d, e, n)
        // Run Tql2 row-major on V^T so O(n^3) Givens rotations touch contiguous rows, then transpose once.
        let vt = [n * n]float64
        for row in 0 ... n {
            let rowBase = row * n
            for col in 0 ... n {
                vt[col * n + row] = v[rowBase + col]
            }
        }
        Tql2(vt, d, e, n)
        for row in 0 ... n {
            let rowBase = row * n
            for col in 0 ... n {
                v[rowBase + col] = vt[col * n + row]
            }
        }
        return (d, v)
    }

    private func Tred2(v[]float64, d[]float64, e[]float64, n int32) {
        for j in 0 ... n {
            OperationScope.Check()
            d[j] = v[(n - 1) * n + j]
        }
        var i = n - 1
        while i > 0 {
            OperationScope.Check()
            var scale = 0.0
            var h = 0.0
            for k in 0 ... i {
                scale += Math.Abs(d[k])
            }
            if scale == 0.0 {
                e[i] = d[i - 1]
                for j in 0 ... i {
                    d[j] = v[(i - 1) * n + j]
                    v[i * n + j] = 0.0
                    v[j * n + i] = 0.0
                }
            } else {
                for k in 0 ... i {
                    d[k] /= scale
                    h += d[k] * d[k]
                }
                var f = d[i - 1]
                var g = Math.Sqrt(h)
                if f > 0.0 {
                    g = -g
                }
                e[i] = scale * g
                h = h - f * g
                d[i - 1] = f - g
                for j in 0 ... i {
                    e[j] = 0.0
                }
                for j in 0 ... i {
                    f = d[j]
                    v[j * n + i] = f
                    g = e[j] + v[j * n + j] * f
                    for k in j + 1 ... i {
                        g += v[k * n + j] * d[k]
                        e[k] += v[k * n + j] * f
                    }
                    e[j] = g
                }
                f = 0.0
                for j in 0 ... i {
                    e[j] /= h
                    f += e[j] * d[j]
                }
                let hh = f / (h + h)
                for j in 0 ... i {
                    e[j] -= hh * d[j]
                }
                for j in 0 ... i {
                    f = d[j]
                    g = e[j]
                    for k in j ... i {
                        v[k * n + j] -= f * e[k] + g * d[k]
                    }
                    d[j] = v[(i - 1) * n + j]
                    v[i * n + j] = 0.0
                }
            }
            d[i] = h
            i -= 1
        }
        for i2 in 0 ... n - 1 {
            OperationScope.Check()
            v[(n - 1) * n + i2] = v[i2 * n + i2]
            v[i2 * n + i2] = 1.0
            let h = d[i2 + 1]
            if h != 0.0 {
                for k in 0 ... i2 + 1 {
                    d[k] = v[k * n + i2 + 1] / h
                }
                for j in 0 ... i2 + 1 {
                    var g = 0.0
                    for k in 0 ... i2 + 1 {
                        g += v[k * n + i2 + 1] * v[k * n + j]
                    }
                    for k in 0 ... i2 + 1 {
                        v[k * n + j] -= g * d[k]
                    }
                }
            }
            for k in 0 ... i2 + 1 {
                v[k * n + i2 + 1] = 0.0
            }
        }
        for j in 0 ... n {
            d[j] = v[(n - 1) * n + j]
            v[(n - 1) * n + j] = 0.0
        }
        v[(n - 1) * n + n - 1] = 1.0
        e[0] = 0.0
    }

    private func Tql2(v[]float64, d[]float64, e[]float64, n int32) {
        for i in 1 ... n {
            e[i - 1] = e[i]
        }
        e[n - 1] = 0.0
        var f = 0.0
        var tst1 = 0.0
        let eps = Math.Pow(2.0, -52.0)
        for l in 0 ... n {
            OperationScope.Check()
            tst1 = Math.Max(tst1, Math.Abs(d[l]) + Math.Abs(e[l]))
            var m = l
            while m < n {
                if Math.Abs(e[m]) <= eps * tst1 {
                    break
                }
                m += 1
            }
            if m == n {
                m = n - 1
            }
            if m > l {
                var iter = 0
                while true {
                    OperationScope.Check()
                    iter += 1
                    var g = d[l]
                    var p = (d[l + 1] - g) / (2.0 * e[l])
                    var r = Hypot(p, 1.0)
                    if p < 0.0 {
                        r = -r
                    }
                    d[l] = e[l] / (p + r)
                    d[l + 1] = e[l] * (p + r)
                    let dl1 = d[l + 1]
                    var h = g - d[l]
                    for i in l + 2 ... n {
                        d[i] -= h
                    }
                    f += h
                    p = d[m]
                    var c = 1.0
                    var c2 = c
                    var c3 = c
                    let el1 = e[l + 1]
                    var s = 0.0
                    var s2 = 0.0
                    var i = m - 1
                    while i >= l {
                        c3 = c2
                        c2 = c
                        s2 = s
                        g = c * e[i]
                        h = c * p
                        r = Hypot(p, e[i])
                        e[i + 1] = s * r
                        s = e[i] / r
                        c = p / r
                        p = c * d[i] - s * g
                        d[i + 1] = h + s * (c * g + s * d[i])
                        let rowI = i * n
                        let rowNext = (i + 1) * n
                        for k in 0 ... n {
                            h = v[rowNext + k]
                            let vi = v[rowI + k]
                            v[rowNext + k] = s * vi + c * h
                            v[rowI + k] = c * vi - s * h
                        }
                        i -= 1
                    }
                    p = -s * s2 * c3 * el1 * e[l] / dl1
                    e[l] = s * p
                    d[l] = c * p
                    if !(Math.Abs(e[l]) > eps * tst1) || iter > 100 {
                        break
                    }
                }
            }
            d[l] = d[l] + f
            e[l] = 0.0
        }
    }

    private func Hypot(a float64, b float64) float64 {
        let aa = Math.Abs(a)
        let bb = Math.Abs(b)
        if aa > bb {
            let r = bb / aa
            return aa * Math.Sqrt(1.0 + r * r)
        }
        if bb == 0.0 {
            return 0.0
        }
        let r = aa / bb
        return bb * Math.Sqrt(1.0 + r * r)
    }

    // C = A (m x k) * B^T where B is (n x k); result is m x n row-major.
    public func MulTransposed(a[]float64, m int32, k int32, b[]float64, n int32)[]float64 {
        let c = [m * n]float64
        for i in 0 ... m {
            OperationScope.Check()
            for j in 0 ... n {
                var s = 0.0
                let ai = i * k
                let bj = j * k
                for t in 0 ... k {
                    s += a[ai + t] * b[bj + t]
                }
                c[i * n + j] = s
            }
        }
        return c
    }
}
