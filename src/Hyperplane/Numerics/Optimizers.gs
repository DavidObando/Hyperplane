package Hyperplane

import System
import System.Collections.Generic
import System.Threading

// Result of an L-BFGS minimization.
public data class LbfgsResult(Value float64, Iterations int32, Evaluations int32)

// Limited-memory BFGS with a strong-Wolfe line search (Nocedal & Wright, Alg. 3.5/3.6, cubic interpolation).
// Mirrors torch.optim.LBFGS(line_search_fn="strong_wolfe") stopping rules closely enough for convex problems.
public class Lbfgs {
    public var MaxIterations int32 = 500
    public var History int32 = 20
    public var ToleranceGrad float64 = 1e-9
    public var ToleranceChange float64 = 1e-12
    public var MaxEvaluations int32 = 0

    // Minimizes `objective(x, gradOut)` in place starting from `x`. The objective writes the gradient into gradOut.
    public func Minimize(
        x[]float64,
        objective Func[[]float64, []float64, float64],
        cancellationToken CancellationToken = default(CancellationToken)
    ) LbfgsResult {
        using let operation = OperationScope.Enter(cancellationToken)
        if History < 0 {
            throw ArgumentOutOfRangeException("History", "History must be non-negative")
        }
        let n = x.Length
        let history = History
        let maxEval = if MaxEvaluations > 0 {
            MaxEvaluations
        } else {
            MaxIterations * 5 / 4
        }
        var evaluations = 0
        var g = [n]float64
        var fx = objective(x, g)
        OperationScope.Check()
        if !Double.IsFinite(fx) || !VectorMath.IsFinite64(g) {
            throw ContractError("optimizer_nonfinite", "The initial objective and gradient must be finite", 422)
        }
        evaluations += 1
        if MaxAbs(g) <= ToleranceGrad {
            return LbfgsResult(fx, 0, evaluations)
        }
        let sList = List[[]float64]()
        let yList = List[[]float64]()
        let rhoList = List[float64]()
        var iter = 0
        let d = [n]float64
        let alpha = [history]float64
        while iter < MaxIterations {
            OperationScope.Check()
            iter += 1
            // Two-loop recursion: d = -H g.
            for i in 0 ... n {
                d[i] = -g[i]
            }
            let m = sList.Count
            var k = m - 1
            while k >= 0 {
                alpha[k] = rhoList[k] * VectorMath.Dot64(sList[k], d)
                let yk = yList[k]
                for i in 0 ... n {
                    d[i] -= alpha[k] * yk[i]
                }
                k -= 1
            }
            if m > 0 {
                let ys = 1.0 / rhoList[m - 1]
                let yy = VectorMath.Dot64(yList[m - 1], yList[m - 1])
                let gamma = ys / yy
                for i in 0 ... n {
                    d[i] *= gamma
                }
            }
            for j in 0 ... m {
                let beta = rhoList[j] * VectorMath.Dot64(yList[j], d)
                let sj = sList[j]
                for i in 0 ... n {
                    d[i] += (alpha[j] - beta) * sj[i]
                }
            }
            let gtd = VectorMath.Dot64(g, d)
            if !Double.IsFinite(gtd) {
                throw ContractError("optimizer_nonfinite", "The optimizer direction overflowed", 422)
            }
            if gtd > -ToleranceChange {
                break
            }
            var t = 1.0
            if iter == 1 {
                var l1 = 0.0
                for v in g {
                    l1 += Math.Abs(v)
                }
                t = Math.Min(1.0, 1.0 / l1)
            }
            let (step, fNew, gNew) = StrongWolfe(objective, x, t, d, fx, g, gtd, ref evaluations)
            if !Double.IsFinite(step) || !Double.IsFinite(fNew) || !VectorMath.IsFinite64(gNew) {
                break
            }
            let s = [n]float64
            let y = [n]float64
            for i in 0 ... n {
                s[i] = step * d[i]
                y[i] = gNew[i] - g[i]
                x[i] += s[i]
            }
            let ys = VectorMath.Dot64(y, s)
            let yy = VectorMath.Dot64(y, y)
            if history > 0 && ys > 1e-10 && Double.IsFinite(ys) && yy > 1e-30 && Double.IsFinite(yy) {
                if sList.Count == history {
                    sList.RemoveAt(0)
                    yList.RemoveAt(0)
                    rhoList.RemoveAt(0)
                }
                sList.Add(s)
                yList.Add(y)
                rhoList.Add(1.0 / ys)
            }
            let fOld = fx
            fx = fNew
            g = gNew
            if evaluations >= maxEval {
                break
            }
            if MaxAbs(g) <= ToleranceGrad {
                break
            }
            if MaxAbs(s) <= ToleranceChange {
                break
            }
            if Math.Abs(fx - fOld) < ToleranceChange {
                break
            }
        }
        OperationScope.Check()
        return LbfgsResult(fx, iter, evaluations)
    }

    shared {
        public func MaxAbs(v[]float64) float64 {
            var m = 0.0
            for x in v {
                let a = Math.Abs(x)
                if a > m || Double.IsNaN(a) {
                    m = a
                }
            }
            return m
        }

        private func Cubic(
            x1 float64,
            f1 float64,
            g1 float64,
            x2 float64,
            f2 float64,
            g2 float64,
            lo float64,
            hi float64
        ) float64 {
            if !Double.IsFinite(f1) || !Double.IsFinite(f2) || !Double.IsFinite(g1) || !Double.IsFinite(g2) {
                return (lo + hi) / 2.0
            }
            let d1 = g1 + g2 - 3.0 * (f1 - f2) / (x1 - x2)
            let d2sq = d1 * d1 - g1 * g2
            if d2sq >= 0.0 {
                let d2 = Math.Sqrt(d2sq)
                let pos = if x1 <= x2 {
                    x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2.0 * d2))
                } else {
                    x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2.0 * d2))
                }
                if Double.IsNaN(pos) {
                    return (lo + hi) / 2.0
                }
                if Double.IsFinite(pos) {
                    return Math.Min(Math.Max(pos, lo), hi)
                }
            }
            return (lo + hi) / 2.0
        }
    }

    private func Eval(
        objective Func[[]float64, []float64, float64],
        x[]float64,
        t float64,
        d[]float64,
        ref evaluations int32
    )(float64, []float64) {
        let n = x.Length
        let xt = [n]float64
        for i in 0 ... n {
            xt[i] = x[i] + t * d[i]
            if !Double.IsFinite(xt[i]) {
                return (Double.PositiveInfinity, [n]float64)
            }
        }
        let gt = [n]float64
        let f = objective(xt, gt)
        OperationScope.Check()
        evaluations += 1
        if !Double.IsFinite(f) || !VectorMath.IsFinite64(gt) {
            return (Double.PositiveInfinity, [n]float64)
        }
        return (f, gt)
    }

    private func StrongWolfe(
        objective Func[[]float64, []float64, float64],
        x[]float64,
        t0 float64,
        d[]float64,
        f0 float64,
        g0[]float64,
        gtd0 float64,
        ref evaluations int32
    )(float64, float64, []float64) {
        let c1 = 1e-4
        let c2 = 0.9
        let dNorm = MaxAbsOf(d)
        var t = t0
        var (fNew, gNew) = Eval(objective, x, t, d, ref evaluations)
        var gtdNew = VectorMath.Dot64(gNew, d)
        var tPrev = 0.0
        var fPrev = f0
        var gPrev = g0
        var gtdPrev = gtd0
        var lsIter = 0
        var done = false
        // Bracket: (lo, hi) with values; resolved below by zoom.
        var bLo = 0.0
        var fLo = 0.0
        var gLo = g0
        var gtdLo = 0.0
        var bHi = 0.0
        var fHi = 0.0
        var gHi = g0
        var gtdHi = 0.0
        var bracketed = false
        while lsIter < 25 {
            OperationScope.Check()
            if fNew > f0 + c1 * t * gtd0 || (lsIter > 0 && fNew >= fPrev) {
                bLo = tPrev
                fLo = fPrev
                gLo = gPrev
                gtdLo = gtdPrev
                bHi = t
                fHi = fNew
                gHi = gNew
                gtdHi = gtdNew
                bracketed = true
                break
            }
            if Math.Abs(gtdNew) <= -c2 * gtd0 {
                done = true
                break
            }
            if gtdNew >= 0.0 {
                bLo = t
                fLo = fNew
                gLo = gNew
                gtdLo = gtdNew
                bHi = tPrev
                fHi = fPrev
                gHi = gPrev
                gtdHi = gtdPrev
                bracketed = true
                break
            }
            let minStep = t + 0.01 * (t - tPrev)
            let maxStep = t * 10.0
            let next = Lbfgs.Cubic(tPrev, fPrev, gtdPrev, t, fNew, gtdNew, minStep, maxStep)
            tPrev = t
            fPrev = fNew
            gPrev = gNew
            gtdPrev = gtdNew
            t = next
            let (f2, g2) = Eval(objective, x, t, d, ref evaluations)
            fNew = f2
            gNew = g2
            gtdNew = VectorMath.Dot64(gNew, d)
            lsIter += 1
        }
        if done {
            return (t, fNew, gNew)
        }
        if !bracketed {
            if !Double.IsFinite(fNew) || fNew > f0 + c1 * t * gtd0 || fNew >= fPrev {
                return (tPrev, fPrev, gPrev)
            }
            return (t, fNew, gNew)
        }
        // Zoom phase.
        var zoomIter = 0
        while zoomIter < 25 {
            OperationScope.Check()
            zoomIter += 1
            if Math.Abs(bHi - bLo) * dNorm < ToleranceChange {
                break
            }
            let lo = Math.Min(bLo, bHi)
            let hi = Math.Max(bLo, bHi)
            var tz = Lbfgs.Cubic(bLo, fLo, gtdLo, bHi, fHi, gtdHi, lo, hi)
            let width = hi - lo
            if Math.Min(hi - tz, tz - lo) < 0.1 * width {
                tz = (lo + hi) / 2.0
            }
            let (fz, gz) = Eval(objective, x, tz, d, ref evaluations)
            let gtdz = VectorMath.Dot64(gz, d)
            if fz > f0 + c1 * tz * gtd0 || fz >= fLo {
                bHi = tz
                fHi = fz
                gHi = gz
                gtdHi = gtdz
            } else {
                if Math.Abs(gtdz) <= -c2 * gtd0 {
                    return (tz, fz, gz)
                }
                if gtdz * (bHi - bLo) >= 0.0 {
                    bHi = bLo
                    fHi = fLo
                    gHi = gLo
                    gtdHi = gtdLo
                }
                bLo = tz
                fLo = fz
                gLo = gz
                gtdLo = gtdz
            }
        }
        if bLo == 0.0 {
            // No progress point; return the evaluated hi point if it decreased, otherwise a zero step.
            if fHi < f0 {
                return (bHi, fHi, gHi)
            }
            return (0.0, f0, g0)
        }
        return (bLo, fLo, gLo)
    }

    private func MaxAbsOf(v[]float64) float64 -> Lbfgs.MaxAbs(v)
}

// AdamW (decoupled weight decay) matching torch.optim.AdamW defaults (betas 0.9/0.999, eps 1e-8).
public class AdamW {
    public var LearningRate float64
    public var WeightDecay float64
    public var Beta1 float64 = 0.9
    public var Beta2 float64 = 0.999
    public var Epsilon float64 = 1e-8
    private let m[][]float64
    private let v[][]float64
    private var step int32 = 0

    public init(parameters[][]float64, learningRate float64 = 1e-3, weightDecay float64 = 0.01) {
        LearningRate = learningRate
        WeightDecay = weightDecay
        m = [parameters.Length][]float64
        v = [parameters.Length][]float64
        for i in 0 ... parameters.Length {
            m[i] = [parameters[i].Length]float64
            v[i] = [parameters[i].Length]float64
        }
    }

    public func Step(
        parameters[][]float64,
        gradients[][]float64,
        cancellationToken CancellationToken = default(CancellationToken)
    ) {
        using let operation = OperationScope.Enter(cancellationToken)
        step += 1
        let bc1 = 1.0 - Math.Pow(Beta1, float64(step))
        let bc2 = 1.0 - Math.Pow(Beta2, float64(step))
        let stepSize = LearningRate / bc1
        let bc2Sqrt = Math.Sqrt(bc2)
        for p in 0 ... parameters.Length {
            OperationScope.Check()
            let w = parameters[p]
            let g = gradients[p]
            let mp = m[p]
            let vp = v[p]
            for i in 0 ... w.Length {
                w[i] *= 1.0 - LearningRate * WeightDecay
                mp[i] = Beta1 * mp[i] + (1.0 - Beta1) * g[i]
                vp[i] = Beta2 * vp[i] + (1.0 - Beta2) * g[i] * g[i]
                let denom = Math.Sqrt(vp[i]) / bc2Sqrt + Epsilon
                w[i] -= stepSize * mp[i] / denom
            }
        }
    }
}
