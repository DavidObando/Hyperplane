package Hyperplane

import Num = System.Numerics
import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks

// SIMD dot/axpy over float64 array segments.
internal shared class Kernels {
    public func Dot(a[]float64, ao int32, b[]float64, bo int32, n int32) float64 {
        let w = Num.Vector[float64].Count
        var acc = Num.Vector[float64].Zero
        var i = 0
        while i <= n - w {
            acc += Num.Vector[float64](a, ao + i) * Num.Vector[float64](b, bo + i)
            i += w
        }
        var s = Num.Vector.Sum(acc)
        while i < n {
            s += a[ao + i] * b[bo + i]
            i += 1
        }
        return s
    }

    // y[yo..yo+n) += alpha · x[xo..xo+n)
    public func Axpy(alpha float64, x[]float64, xo int32, y[]float64, yo int32, n int32) {
        let w = Num.Vector[float64].Count
        let va = Num.Vector[float64](alpha)
        var i = 0
        while i <= n - w {
            let r = Num.Vector[float64](y, yo + i) + va * Num.Vector[float64](x, xo + i)
            r.CopyTo(y, yo + i)
            i += w
        }
        while i < n {
            y[yo + i] += alpha * x[xo + i]
            i += 1
        }
    }
}

// Per-thread scratch buffers for scoring episodes of up to `maxK` options.
internal class ResidualWorkspace {
    public let S[]float64
    public let Sq[]float64
    public let Base[]float64
    public let Logits[]float64
    public let Dl[]float64
    public let Cos[]float64
    public let OptRefs[][]float64
    public let TermRefs[][]float64
    public let GTermRefs[][]float64
    public let Feat[][]float64
    public let Pre[][]float64
    public let PreCdf[][]float64
    public let Act[][]float64
    public let U[]float64
    public let Du[]float64
    public let Cs[]float64
    public let Dcs[]float64
    public let G[]float64
    public let GCdf[]float64
    public let Z[]float64
    public let QTerm[]float64
    public let GQTerm[]float64
    public let UC[]float64
    public let Pm[]float64
    public let StateTerm[]float64
    public var ClassTerm[][]float64
    public var GClassTerm[][]float64
    public var C1 float64 = 0
    public var C2 float64 = 0

    public init(dimensions int32, maxK int32, scorer ResidualChoiceScorer?, universalHidden int32, classes int32) {
        let d = dimensions
        S = [d]float64
        Sq = [d]float64
        Base = [maxK + 1]float64
        Logits = [maxK + 1]float64
        Dl = [maxK + 1]float64
        Cos = [maxK]float64
        OptRefs = [maxK][]float64
        TermRefs = [maxK][]float64
        GTermRefs = [maxK][]float64
        UC = [d]float64
        Pm = [universalHidden]float64
        StateTerm = [universalHidden]float64
        var hidden = 0
        var rank = 0
        var mlp = false
        var term = 0
        if let sc = scorer {
            hidden = sc.Hidden
            rank = sc.Rank
            mlp = !sc.LowRank
            term = sc.TermWidth
        }
        Feat = [maxK][]float64
        Pre = [maxK][]float64
        PreCdf = [maxK][]float64
        Act = [maxK][]float64
        for i in 0 ... maxK {
            Feat[i] = if mlp {
                [2 * d]float64
            } else {
                [0]float64
            }
            Pre[i] = [hidden]float64
            PreCdf[i] = [hidden]float64
            Act[i] = [hidden]float64
        }
        U = [rank]float64
        Du = [rank]float64
        Cs = [hidden]float64
        Dcs = [hidden]float64
        G = [hidden]float64
        GCdf = [hidden]float64
        Z = [hidden]float64
        QTerm = [hidden]float64
        GQTerm = [hidden]float64
        ClassTerm = [classes][]float64
        GClassTerm = [classes][]float64
        for c in 0 ... classes {
            ClassTerm[c] = [term]float64
            GClassTerm[c] = [term]float64
        }
    }
}

// The frozen venn-1 universal head (Venn `CosineAbstention`) evaluated on option subsets of a fixed class option set.
// The question part of the abstention MLP is expanded through the masked centroid so each episode costs O(k·(d+h)).
internal class UniversalTerms {
    public let Head CosineAbstentionHead
    public let D int32
    public let Hu int32
    public let Mlp bool
    public let Q[]float64
    public let Options[][]float64
    // W1[:, :d] as float64, row-major [Hu, d].
    private let ws[]float64
    // W1[:, d:2d]·o_c per class and W1[:, d:2d]·q.
    private let p[][]float64
    private let wq[]float64
    private let w2[]float64

    public init(head CosineAbstentionHead, question[]float64, options[][]float64) {
        Head = head
        D = head.Dimensions
        Hu = head.Hidden
        Mlp = head.HasNoneMlp
        Q = question
        Options = options
        ws = [
            if Mlp {
                Hu * D
            } else {
                0
            }
        ]float64
        wq = [Hu]float64
        w2 = [Hu]float64
        p = [options.Length][]float64
        let wqm = [
            if Mlp {
                Hu * D
            } else {
                0
            }
        ]float64
        if Mlp {
            for h in 0 ... Hu {
                for j in 0 ... D {
                    ws[h * D + j] = float64(head.W1[h * 2 * D + j])
                    wqm[h * D + j] = float64(head.W1[h * 2 * D + D + j])
                }
                wq[h] = Kernels.Dot(wqm, h * D, question, 0, D)
                w2[h] = float64(head.W2[h])
            }
        }
        for c in 0 ... options.Length {
            p[c] = [Hu]float64
            if Mlp {
                for h in 0 ... Hu {
                    p[c][h] = Kernels.Dot(wqm, h * D, options[c], 0, D)
                }
            }
        }
    }

    // W1[:, :d]·s + b1.
    public func StateTerm(s[]float64, out[]float64) {
        if !Mlp {
            return
        }
        for h in 0 ... Hu {
            out[h] = Kernels.Dot(ws, h * D, s, 0, D) + float64(Head.B1[h])
        }
    }

    // Logits for options `idx[0..k)` then "none" into `out[0..k]`.
    public func Base(
        s[]float64,
        stateTerm[]float64,
        idx[]int32,
        k int32,
        out[]float64,
        c[]float64,
        cosOut[]?float64 = nil,
        pmBuf[]?float64 = nil
    ) {
        Array.Clear(c, 0, D)
        let inv = 1.0 / float64(k)
        for i in 0 ... k {
            Kernels.Axpy(inv, Options[idx[i]], 0, c, 0, D)
        }
        let sc = Kernels.Dot(s, 0, c, 0, D)
        let t = Head.Temperature
        for i in 0 ... k {
            let o = Options[idx[i]]
            var n2 = 0.0
            for j in 0 ... D {
                let v = o[j] - c[j]
                n2 += v * v
            }
            let so = Kernels.Dot(s, 0, o, 0, D)
            if let cos = cosOut {
                cos[i] = so
            }
            let dot = so - sc
            out[i] = dot / Math.Max(Math.Sqrt(n2), 1e-12) / t
        }
        var none = Head.NoneIntercept
        if Mlp {
            var q2 = 0.0
            for j in 0 ... D {
                let v = Q[j] - c[j]
                q2 += v * v
            }
            let nq = Math.Max(Math.Sqrt(q2), 1e-12)
            var acc = float64(Head.B2)
            if let pm = pmBuf {
                Array.Clear(pm, 0, Hu)
                for i in 0 ... k {
                    let pi = p[idx[i]]
                    for h in 0 ... Hu {
                        pm[h] += pi[h]
                    }
                }
                for h in 0 ... Hu {
                    let x = stateTerm[h] + (wq[h] - pm[h] * inv) / nq
                    acc += w2[h] * Prob.Gelu(x)
                }
            } else {
                for h in 0 ... Hu {
                    var pm = 0.0
                    for i in 0 ... k {
                        pm += p[idx[i]][h]
                    }
                    let x = stateTerm[h] + (wq[h] - pm * inv) / nq
                    acc += w2[h] * Prob.Gelu(x)
                }
            }
            none += acc
        }
        out[k] = none
    }
}

// A batch evaluation: padded logits (masked options are -1e4, "none" last), weighted mean cross-entropy and, when
// requested, gradients in `ResidualChoiceScorer.ParameterNames` order.
public data class ResidualBatch(Logits[][]float64, Loss float64, Gradients[]?[]float64)

// Venn `FamilyScorer` (single-vector states): the universal head's logits plus a learned option residual — a rank-r
// bilinear (L·s)·(R·o) below 1000 examples, otherwise MLP([s∘o, |s−o|, s∘q, o∘q]) — and a "none" correction
// MLP([s, q, max_i s·o_i, log k]). Weights use torch layouts (row-major [out, in]).
public class ResidualChoiceScorer {
    public let Dimensions int32
    public let Rank int32
    public let Hidden int32
    public let LowRank bool
    public let Left[]float64
    public let Right[]float64
    public let ScorerW1[]float64
    public let ScorerB1[]float64
    public let ScorerW2[]float64
    public let ScorerB2[]float64
    public let NoneW1[]float64
    public let NoneB1[]float64
    public let NoneW2[]float64
    public let NoneB2[]float64

    public init(lowRank bool, dimensions int32, rank int32 = 16, hidden int32 = 64) {
        let d = dimensions
        Dimensions = d
        Rank = rank
        Hidden = hidden
        LowRank = lowRank
        let r = if lowRank {
            rank
        } else {
            0
        }
        let h = if lowRank {
            0
        } else {
            hidden
        }
        Left = [r * d]float64
        Right = [r * d]float64
        ScorerW1 = [h * 4 * d]float64
        ScorerB1 = [h]float64
        ScorerW2 = [h]float64
        ScorerB2 = [
            if lowRank {
                0
            } else {
                1
            }
        ]float64
        NoneW1 = [hidden * (2 * d + 2)]float64
        NoneB1 = [hidden]float64
        NoneW2 = [hidden]float64
        NoneB2 = [1]float64
    }

    shared {
        // A freshly initialized scorer for a family of `examples` rows: torch nn.Linear default init
        // (U(±1/√fan_in) for weights and biases) seeded by `Rng`; `right` and the last layers start at zero.
        public func Create(
            examples int32,
            dimensions int32,
            seed int64 = 0,
            rank int32 = 16,
            hidden int32 = 64
        ) ResidualChoiceScorer {
            let sc = ResidualChoiceScorer(examples < 1000, dimensions, rank, hidden)
            let rng = Rng(seed)
            let d = dimensions
            if sc.LowRank {
                Uniform(rng, sc.Left, d)
            } else {
                Uniform(rng, sc.ScorerW1, 4 * d)
                Uniform(rng, sc.ScorerB1, 4 * d)
            }
            Uniform(rng, sc.NoneW1, 2 * d + 2)
            Uniform(rng, sc.NoneB1, 2 * d + 2)
            return sc
        }

        private func Uniform(rng Rng, target[]float64, fanIn int32) {
            let bound = 1.0 / Math.Sqrt(float64(fanIn))
            for i in 0 ... target.Length {
                target[i] = (2.0 * rng.NextDouble() - 1.0) * bound
            }
        }

        // Reads a scorer from torch-named tensors (optionally prefixed).
        public func FromTensors(tensors Dictionary[string, SafeTensor], prefix string = "") ResidualChoiceScorer {
            let none = Need(tensors, prefix + "none.0.weight")
            let hidden = int32(none.Shape[0])
            let d = int32((none.Shape[1] - 2) / 2)
            let lowRank = tensors.ContainsKey(prefix + "left.weight")
            let rank = if lowRank {
                int32(Need(tensors, prefix + "left.weight").Shape[0])
            } else {
                16
            }
            let sc = ResidualChoiceScorer(lowRank, d, rank, hidden)
            let names = sc.ParameterNames
            let ps = sc.Parameters
            for i in 0 ... names.Length {
                let t = Need(tensors, prefix + names[i])
                if t.Data.Length != ps[i].Length {
                    throw InvalidDataException("Residual tensor '${names[i]}' has the wrong size")
                }
                for j in 0 ... t.Data.Length {
                    ps[i][j] = float64(t.Data[j])
                }
            }
            return sc
        }

        private func Need(tensors Dictionary[string, SafeTensor], name string) SafeTensor {
            if tensors.TryGetValue(name, out let t) {
                return t
            }
            throw InvalidDataException("Missing residual tensor '$name'")
        }
    }

    // Venn's report name for the scorer.
    public prop Kind string -> if LowRank {
        "rank${Rank}_bilinear"
    } else {
        "residual_mlp_hidden$Hidden"
    }

    // Per-option precomputed term width: R·o (rank) or W1[:, 3d:4d]·(o∘q) + b1 (hidden).
    public prop TermWidth int32 -> if LowRank {
        Rank
    } else {
        Hidden
    }

    public prop ParameterNames[]string -> if LowRank {
        []string{"left.weight", "right.weight", "none.0.weight", "none.0.bias", "none.2.weight", "none.2.bias"}
    } else {
        []string{
            "scorer.0.weight",
            "scorer.0.bias",
            "scorer.2.weight",
            "scorer.2.bias",
            "none.0.weight",
            "none.0.bias",
            "none.2.weight",
            "none.2.bias"
        }
    }

    public prop Parameters[][]float64 -> if LowRank {
        [][]float64{Left, Right, NoneW1, NoneB1, NoneW2, NoneB2}
    } else {
        [][]float64{ScorerW1, ScorerB1, ScorerW2, ScorerB2, NoneW1, NoneB1, NoneW2, NoneB2}
    }

    private func Shape(name string)[]int64 {
        let d = int64(Dimensions)
        let h = int64(Hidden)
        return switch name {
            case "left.weight": []int64{int64(Rank), d}
            case "right.weight": []int64{int64(Rank), d}
            case "scorer.0.weight": []int64{h, 4 * d}
            case "scorer.0.bias": []int64{h}
            case "scorer.2.weight": []int64{1, h}
            case "none.0.weight": []int64{h, 2 * d + 2}
            case "none.0.bias": []int64{h}
            case "none.2.weight": []int64{1, h}
            default: []int64{1}
        }
    }

    public func ToTensors(prefix string = "") List[SafeTensor] {
        let list = List[SafeTensor]()
        let names = ParameterNames
        let ps = Parameters
        for i in 0 ... names.Length {
            list.Add(SafeTensor(prefix + names[i], Shape(names[i]), VectorMath.ToFloat32(ps[i])))
        }
        return list
    }

    public func Clone() ResidualChoiceScorer {
        let c = ResidualChoiceScorer(LowRank, Dimensions, Rank, Hidden)
        let src = Parameters
        let dst = c.Parameters
        for i in 0 ... src.Length {
            Array.Copy(src[i], dst[i], src[i].Length)
        }
        return c
    }

    // Rounds every weight to float32 (the persisted precision).
    public func RoundToFloat32() {
        for p in Parameters {
            for i in 0 ... p.Length {
                p[i] = float64(float32(p[i]))
            }
        }
    }

    internal func OptionTerm(o[]float64, oq[]float64, out[]float64) {
        let d = Dimensions
        if LowRank {
            for r in 0 ... Rank {
                out[r] = Kernels.Dot(Right, r * d, o, 0, d)
            }
        } else {
            for h in 0 ... Hidden {
                out[h] = Kernels.Dot(ScorerW1, h * 4 * d + 3 * d, oq, 0, d) + ScorerB1[h]
            }
        }
    }

    internal func OptionTermGrad(g[]float64, o[]float64, oq[]float64, grads[][]float64) {
        let d = Dimensions
        if LowRank {
            for r in 0 ... Rank {
                if g[r] != 0 {
                    Kernels.Axpy(g[r], o, 0, grads[1], r * d, d)
                }
            }
        } else {
            let gb = grads[1]
            for h in 0 ... Hidden {
                if g[h] != 0 {
                    Kernels.Axpy(g[h], oq, 0, grads[0], h * 4 * d + 3 * d, d)
                    gb[h] += g[h]
                }
            }
        }
    }

    internal func QuestionTerm(q[]float64, out[]float64) {
        let d = Dimensions
        let width = 2 * d + 2
        for h in 0 ... Hidden {
            out[h] = Kernels.Dot(NoneW1, h * width + d, q, 0, d) + NoneB1[h]
        }
    }

    internal func QuestionTermGrad(g[]float64, q[]float64, grads[][]float64) {
        let d = Dimensions
        let width = 2 * d + 2
        let o = NoneOffset
        let gb = grads[o + 1]
        for h in 0 ... Hidden {
            if g[h] != 0 {
                Kernels.Axpy(g[h], q, 0, grads[o], h * width + d, d)
                gb[h] += g[h]
            }
        }
    }

    private prop NoneOffset int32 -> if LowRank {
        2
    } else {
        4
    }

    // Scores `ws.S` (unit state) against `ws.OptRefs[0..k)` with precomputed `ws.TermRefs` and `ws.QTerm`, adding
    // `ws.Base`; writes `ws.Logits[0..k]`. `padded` means masked options exist (Venn's max then also sees −1).
    internal func Forward(ws ResidualWorkspace, q[]float64, k int32, padded bool, hasCos bool = false) {
        let d = Dimensions
        let s = ws.S
        var c1 = Double.NegativeInfinity
        if hasCos {
            for i in 0 ... k {
                let c = ws.Cos[i]
                if c > c1 {
                    c1 = c
                }
            }
        } else {
            for i in 0 ... k {
                let c = Kernels.Dot(s, 0, ws.OptRefs[i], 0, d)
                ws.Cos[i] = c
                if c > c1 {
                    c1 = c
                }
            }
        }
        if padded && c1 < -1.0 {
            c1 = -1.0
        }
        let c2 = Math.Log(float64(k))
        ws.C1 = c1
        ws.C2 = c2
        let width = 2 * d + 2
        var none = NoneB2[0]
        for h in 0 ... Hidden {
            let row = h * width
            let g = Kernels.Dot(NoneW1, row, s, 0, d) +
                ws.QTerm[h] +
                NoneW1[row + 2 * d] * c1 +
                NoneW1[row + 2 * d + 1] * c2
            ws.G[h] = g
            let (z, cdf) = Prob.GeluWithCdf(g)
            ws.GCdf[h] = cdf
            ws.Z[h] = z
            none += NoneW2[h] * z
        }
        ws.Logits[k] = ws.Base[k] + none
        if LowRank {
            for r in 0 ... Rank {
                ws.U[r] = Kernels.Dot(Left, r * d, s, 0, d)
            }
            for i in 0 ... k {
                let term = ws.TermRefs[i]
                var acc = 0.0
                for r in 0 ... Rank {
                    acc += ws.U[r] * term[r]
                }
                ws.Logits[i] = ws.Base[i] + acc
            }
            return
        }
        let sq = ws.Sq
        for j in 0 ... d {
            sq[j] = s[j] * q[j]
        }
        let w4 = 4 * d
        for h in 0 ... Hidden {
            ws.Cs[h] = Kernels.Dot(ScorerW1, h * w4 + 2 * d, sq, 0, d)
        }
        for i in 0 ... k {
            let o = ws.OptRefs[i]
            let feat = ws.Feat[i]
            for j in 0 ... d {
                feat[j] = s[j] * o[j]
                feat[d + j] = Math.Abs(s[j] - o[j])
            }
            let term = ws.TermRefs[i]
            let pre = ws.Pre[i]
            let preCdf = ws.PreCdf[i]
            let act = ws.Act[i]
            var r = ScorerB2[0]
            for h in 0 ... Hidden {
                let v = Kernels.Dot(ScorerW1, h * w4, feat, 0, 2 * d) + ws.Cs[h] + term[h]
                pre[h] = v
                let (a, cdf) = Prob.GeluWithCdf(v)
                preCdf[h] = cdf
                act[h] = a
                r += ScorerW2[h] * a
            }
            ws.Logits[i] = ws.Base[i] + r
        }
    }

    // Accumulates gradients of a loss with d loss/d logits = `ws.Dl[0..k]` (after `Forward` on the same workspace).
    // Option and question terms accumulate into `ws.GTermRefs` / `ws.GQTerm`.
    internal func Backward(ws ResidualWorkspace, k int32, grads[][]float64) {
        let d = Dimensions
        let s = ws.S
        let o = NoneOffset
        let width = 2 * d + 2
        let dn = ws.Dl[k]
        if dn != 0 {
            grads[o + 3][0] += dn
            let gw2 = grads[o + 2]
            let gw1 = grads[o]
            for h in 0 ... Hidden {
                gw2[h] += dn * ws.Z[h]
                let dg = dn * NoneW2[h] * Prob.GeluGradFromCdf(ws.G[h], ws.GCdf[h])
                if dg != 0 {
                    let row = h * width
                    Kernels.Axpy(dg, s, 0, gw1, row, d)
                    gw1[row + 2 * d] += dg * ws.C1
                    gw1[row + 2 * d + 1] += dg * ws.C2
                    ws.GQTerm[h] += dg
                }
            }
        }
        if LowRank {
            for r in 0 ... Rank {
                ws.Du[r] = 0
            }
            for i in 0 ... k {
                let dl = ws.Dl[i]
                if dl == 0 {
                    continue
                }
                let term = ws.TermRefs[i]
                let gterm = ws.GTermRefs[i]
                for r in 0 ... Rank {
                    ws.Du[r] += dl * term[r]
                    gterm[r] += dl * ws.U[r]
                }
            }
            for r in 0 ... Rank {
                if ws.Du[r] != 0 {
                    Kernels.Axpy(ws.Du[r], s, 0, grads[0], r * d, d)
                }
            }
            return
        }
        let w4 = 4 * d
        let gw1 = grads[0]
        let gw2 = grads[2]
        let gb2 = grads[3]
        for h in 0 ... Hidden {
            ws.Dcs[h] = 0
        }
        for i in 0 ... k {
            let dr = ws.Dl[i]
            if dr == 0 {
                continue
            }
            gb2[0] += dr
            let pre = ws.Pre[i]
            let preCdf = ws.PreCdf[i]
            let act = ws.Act[i]
            let feat = ws.Feat[i]
            let gterm = ws.GTermRefs[i]
            for h in 0 ... Hidden {
                gw2[h] += dr * act[h]
                let dh = dr * ScorerW2[h] * Prob.GeluGradFromCdf(pre[h], preCdf[h])
                if dh != 0 {
                    Kernels.Axpy(dh, feat, 0, gw1, h * w4, 2 * d)
                    ws.Dcs[h] += dh
                    gterm[h] += dh
                }
            }
        }
        for h in 0 ... Hidden {
            if ws.Dcs[h] != 0 {
                Kernels.Axpy(ws.Dcs[h], ws.Sq, 0, gw1, h * w4 + 2 * d, d)
            }
        }
    }

    // Evaluates explicit episodes over `optionVectors` classes (Venn `FamilyScorer.forward` on a padded batch) with the
    // weighted cross-entropy Σ w·CE / Σ w and, optionally, its gradients. `weights` are per episode (all 1 when nil).
    public func Evaluate(
        universal CosineAbstentionHead,
        question[]float32,
        optionVectors[][]float32,
        states[][]float32,
        episodes Episodes,
        weights[]?float64 = nil,
        gradients bool = false
    ) ResidualBatch {
        let ctx = ResidualContext(universal, question, optionVectors, states, false)
        let ws = ctx.Workspace(this, episodes.Maximum)
        let logits = [episodes.Rows.Length][]float64
        let grads = if gradients {
            ZeroGradients()
        } else {
            nil
        }
        let w = weights ?? Ones(episodes.Rows.Length)
        let loss = ctx.Run(this, episodes, 0, episodes.Rows.Length, w, ws, grads, logits)
        return ResidualBatch(logits, loss, grads)
    }

    private func Ones(n int32)[]float64 {
        let r = [n]float64
        for i in 0 ... n {
            r[i] = 1.0
        }
        return r
    }

    internal func ZeroGradients()[][]float64 {
        let ps = Parameters
        let g = [ps.Length][]float64
        for i in 0 ... ps.Length {
            g[i] = [ps[i].Length]float64
        }
        return g
    }
}

// Shared, read-only training inputs: unit states, float64 class options, o∘q, and the frozen universal head terms
// (per-row state terms are cached when they fit in 8M values).
internal class ResidualContext {
    public let D int32
    public let C int32
    public let Q[]float64
    public let Options[][]float64
    public let OptionQ[][]float64
    public let States[][]float32
    public let Universal UniversalTerms
    private let rowTerms[]?[]float64

    public init(
        head CosineAbstentionHead,
        question[]float32,
        optionVectors[][]float32,
        states[][]float32,
        cacheRows bool,
        allowZeroStates bool = false,
        fitOptions FitOptions? = nil
    ) {
        D = head.Dimensions
        let validStates = if allowZeroStates {
            VectorMath.CheckFeatureRows(states, D)
        } else {
            VectorMath.CheckRows(states, D)
        }
        if question.Length != D || !VectorMath.CheckRows(optionVectors, D) || !validStates {
            throw ContractError("family_examples", "Question, options and states must have $D dimensions")
        }
        C = optionVectors.Length
        Q = VectorMath.ToFloat64(question)
        Options = [C][]float64
        OptionQ = [C][]float64
        for c in 0 ... C {
            Options[c] = VectorMath.ToFloat64(optionVectors[c])
            OptionQ[c] = [D]float64
            for j in 0 ... D {
                OptionQ[c][j] = Options[c][j] * Q[j]
            }
        }
        let unit = [states.Length][]float32
        for i in 0 ... states.Length {
            OperationScope.Check()
            unit[i] = VectorMath.Normalize(states[i])
        }
        States = unit
        Universal = UniversalTerms(head, Q, Options)
        rowTerms = nil
        if cacheRows && Universal.Mlp && int64(states.Length) * int64(head.Hidden) <= 8000000L {
            let cache = [states.Length][]float64
            let u = Universal
            let n = states.Length
            let d = D
            let cancellationOptions = ParallelOptions()
            cancellationOptions.CancellationToken = OperationScope.Token
            cancellationOptions.MaxDegreeOfParallelism = if let options = fitOptions {
                options.MaxDegreeOfParallelism
            } else {
                -1
            }
            Parallel.For(
                0,
                n,
                cancellationOptions,
                (i int32) -> {
                    OperationScope.Check()
                    let s = VectorMath.ToFloat64(unit[i])
                    let t = [u.Hu]float64
                    u.StateTerm(s, t)
                    cache[i] = t
                }
            )
            rowTerms = cache
        }
    }

    public func Workspace(scorer ResidualChoiceScorer?, maxK int32) ResidualWorkspace -> ResidualWorkspace(
        D,
        maxK,
        scorer,
        Universal.Hu,
        C
    )

    // Scores episodes [start, end): returns the weighted mean CE (weights by episode). Accumulates gradients into
    // `grads` and writes padded logits into `logitsOut[i]` when given.
    public func Run(
        scorer ResidualChoiceScorer?,
        e Episodes,
        start int32,
        end int32,
        weights[]float64,
        ws ResidualWorkspace,
        grads[]?[]float64,
        logitsOut[]?[]float64
    ) float64 {
        let maximum = e.Maximum
        let wantGrad = grads != nil && scorer != nil
        if let sc = scorer {
            for c in 0 ... C {
                sc.OptionTerm(Options[c], OptionQ[c], ws.ClassTerm[c])
                if wantGrad {
                    Array.Clear(ws.GClassTerm[c], 0, ws.GClassTerm[c].Length)
                }
            }
            sc.QuestionTerm(Q, ws.QTerm)
            Array.Clear(ws.GQTerm, 0, ws.GQTerm.Length)
        }
        var total = 0.0
        for i in start ... end {
            OperationScope.Check()
            total += weights[i]
        }
        total = Math.Max(total, 1e-300)
        var loss = 0.0
        for i in start ... end {
            OperationScope.Check()
            let row = e.Rows[i]
            let mask = e.Mask[i]
            let idx = e.Options[i]
            var k = 0
            while k < maximum && mask[k] {
                k += 1
            }
            let st = States[row]
            for j in 0 ... D {
                ws.S[j] = float64(st[j])
            }
            var stateTerm = ws.StateTerm
            if let cache = rowTerms {
                stateTerm = cache[row]
            } else {
                Universal.StateTerm(ws.S, ws.StateTerm)
            }
            Universal.Base(ws.S, stateTerm, idx, k, ws.Base, ws.UC, ws.Cos, ws.Pm)
            var logits = ws.Base
            if let sc = scorer {
                for j in 0 ... k {
                    let cls = idx[j]
                    ws.OptRefs[j] = Options[cls]
                    ws.TermRefs[j] = ws.ClassTerm[cls]
                    ws.GTermRefs[j] = ws.GClassTerm[cls]
                }
                sc.Forward(ws, Q, k, k < maximum, hasCos: true)
                logits = ws.Logits
            }
            let target = if e.Target[i] == maximum {
                k
            } else {
                e.Target[i]
            }
            var mx = Double.NegativeInfinity
            for j in 0 ... k + 1 {
                if logits[j] > mx {
                    mx = logits[j]
                }
            }
            var se = 0.0
            for j in 0 ... k + 1 {
                se += Math.Exp(logits[j] - mx)
            }
            let lse = mx + Math.Log(se)
            let w = weights[i]
            loss += w * (lse - logits[target])
            if let out = logitsOut {
                let padded = [maximum + 1]float64
                for j in 0 ... maximum {
                    padded[j] = if j < k {
                        logits[j]
                    } else {
                        -1e4
                    }
                }
                padded[maximum] = logits[k]
                out[i] = padded
            }
            if wantGrad {
                let scale = w / total
                for j in 0 ... k + 1 {
                    ws.Dl[j] = Math.Exp(logits[j] - lse) * scale
                }
                ws.Dl[target] -= scale
                scorer!!.Backward(ws, k, grads!!)
            }
        }
        if wantGrad {
            let sc = scorer!!
            let g = grads!!
            for c in 0 ... C {
                sc.OptionTermGrad(ws.GClassTerm[c], Options[c], OptionQ[c], g)
            }
            sc.QuestionTermGrad(ws.GQTerm, Q, g)
        }
        return loss / total
    }

    // Padded logits for every episode (universal head alone when `scorer` is nil).
    public func Predict(scorer ResidualChoiceScorer?, e Episodes)[][]float64 {
        let ws = Workspace(scorer, e.Maximum)
        let w = [e.Rows.Length]float64
        for i in 0 ... w.Length {
            w[i] = 1.0
        }
        return PredictWithWorkspace(scorer, e, ws, w)
    }

    internal func PredictWithWorkspace(
        scorer ResidualChoiceScorer?,
        e Episodes,
        ws ResidualWorkspace,
        weights[]float64
    )[][]float64 {
        let out = [e.Rows.Length][]float64
        Run(scorer, e, 0, e.Rows.Length, weights, ws, nil, out)
        return out
    }
}

// One `_train` run: the scorer plus per-epoch validation loss, logits and k=2 correctness.
internal data class ResidualRun(
    Scorer ResidualChoiceScorer,
    Losses List[float64],
    Logits List[[][]float64],
    K2Correct List[[]bool]
)

// A registered residual Choice family (Venn `form="residual"`): frozen universal head + per-family `FamilyScorer`.
public class ResidualChoiceFamily : IChoiceFamily {
    public let Scorer ResidualChoiceScorer
    public let Universal CosineAbstentionHead
    // The instructions vector used during training.
    public let Question[]float32
    private let name string
    private let tag VectorTag
    private let labels[]string
    private let optionVectors[][]float32
    private let temperature float64
    private let calibrated bool
    private let k2Fallback bool
    private let report JsonObject
    private var provenance string = "caller"
    private var verifiedIdentity string? = nil

    public init(
        name string,
        tag VectorTag,
        scorer ResidualChoiceScorer,
        universal CosineAbstentionHead,
        question[]float32,
        labels[]string,
        optionVectors[][]float32,
        temperature float64,
        calibrated bool,
        k2Fallback bool,
        report JsonObject
    ) {
        this.name = name
        this.tag = tag
        Scorer = scorer
        Universal = universal
        Question = question
        this.labels = labels
        this.optionVectors = optionVectors
        this.temperature = temperature
        this.calibrated = calibrated
        this.k2Fallback = k2Fallback
        this.report = FamilyIdentity.UnverifiedReport(report)
    }

    public prop Name string -> name
    public prop Objective string -> "choice"
    public prop Form string -> "residual"
    public prop Tag VectorTag -> tag
    public prop Report JsonObject -> report
    internal prop Provenance string -> provenance
    internal prop VerifiedIdentity string? -> verifiedIdentity

    internal func MarkFitted() {
        provenance = "fitted"
        verifiedIdentity = Identity
    }

    internal func MarkLoaded() {
        provenance = if FamilyIdentity.HasProvenance(report) {
            "fitted"
        } else {
            "legacy"
        }
        verifiedIdentity = Identity
    }
    public prop Identity string? -> FamilyIdentity.FromManifest(Manifest(nil), report)
    public prop Labels[]string -> labels
    public prop OptionVectors[][]float32 -> optionVectors
    public prop Temperature float64 -> temperature
    public prop Calibrated bool -> calibrated
    public prop K2Fallback bool -> k2Fallback
    public prop Fields bool -> false

    shared {
        public let WeightDecays[]float64 = []float64{0.001, 0.01, 0.1}

        // Venn `fit_family`: chooses weight decay and epochs by `folds`-fold CV inside the train rows (grouped when
        // `groups` is given, patience 4), retrains on every train row, fits the temperature (selection slice, else
        // out-of-fold logits) and reports calibration and the k=2 gain over the universal head. `vectors` are
        // single-vector states (unit-normalized here); `labels` index `labelNames`/`optionVectors`; `question` is the
        // family instructions vector. CV runs execute in parallel (each run is independently seeded).
        public func Fit(
            name string,
            tag VectorTag,
            head CosineAbstentionHead,
            question[]float32,
            vectors[][]float32,
            labels[]int32,
            labelNames[]string,
            optionVectors[][]float32,
            seed int64 = 0,
            split FamilySplit? = nil,
            groups[]?string = nil,
            folds int32 = 5,
            maxEpochs int32 = 24,
            balanced bool = false,
            classWeights Dictionary[int32, float64]? = nil,
            patience int32 = 4,
            cancellationToken CancellationToken = default(CancellationToken),
            minimumReportRows int32 = 500,
            calibrationErrorBar float64 = 0.05,
            fitOptions FitOptions? = nil
        ) ResidualChoiceFamily {
            return FitWeighted(
                name,
                tag,
                head,
                question,
                vectors,
                labels,
                labelNames,
                optionVectors,
                seed,
                split,
                groups,
                folds,
                maxEpochs,
                balanced,
                classWeights,
                patience,
                cancellationToken,
                minimumReportRows,
                calibrationErrorBar,
                fitOptions,
                nil
            )
        }

        internal func FitWeighted(
            name string,
            tag VectorTag,
            head CosineAbstentionHead,
            question[]float32,
            vectors[][]float32,
            labels[]int32,
            labelNames[]string,
            optionVectors[][]float32,
            seed int64,
            split FamilySplit?,
            groups[]?string,
            folds int32,
            maxEpochs int32,
            balanced bool,
            classWeights Dictionary[int32, float64]?,
            patience int32,
            cancellationToken CancellationToken,
            minimumReportRows int32,
            calibrationErrorBar float64,
            fitOptions FitOptions?,
            rowWeights[]?float64
        ) ResidualChoiceFamily {
            using let operation = OperationScope.Enter(cancellationToken)
            FamilyMath.CheckCalibrationCriteria(minimumReportRows, calibrationErrorBar)
            let watch = Stopwatch.StartNew()
            FamilyMath.CheckLabels(labelNames, "family_options")
            if labelNames.Length != optionVectors.Length || labelNames.Length < 2 {
                throw ContractError("family_options", "Provide one option vector per label (at least two)")
            }
            if vectors.Length != labels.Length || vectors.Length == 0 {
                throw ContractError("family_examples", "Provide one label per example")
            }
            if let g = groups {
                if g.Length != labels.Length {
                    throw ContractError("family_examples", "Provide a group_id for every example")
                }
            }
            if maxEpochs < 1 {
                throw ContractError("family_cv", "max_epochs must be positive")
            }
            if folds < 2 || folds > 20 {
                throw ContractError("family_cv", "cv must be {\"folds\": 2..20, \"max_epochs\": 1..100}")
            }
            if patience < 1 {
                throw ContractError("family_cv", "patience must be positive")
            }
            if let cw = classWeights {
                for kv in cw {
                    if kv.Key < 0 || kv.Key >= labelNames.Length || !Double.IsFinite(kv.Value) || kv.Value <= 0.0 {
                        throw ContractError(
                            "family_weights",
                            "class_weights must map valid label indices to positive finite numbers"
                        )
                    }
                }
            }
            for l in labels {
                OperationScope.Check()
                if l < 0 || l >= labelNames.Length {
                    throw ContractError("family_examples", "Example labels must index the family options")
                }
            }
            let stateOwners = Dictionary[int32, int32](ChoiceStateComparer(vectors))
            for i in 0 ... vectors.Length {
                OperationScope.Check()
                if stateOwners.TryGetValue(i, out let owner) {
                    if groups == nil || groups[i] != groups[owner] {
                        throw ContractError("family_examples", "Identical states must share a cross-validation group")
                    }
                } else {
                    stateOwners[i] = i
                }
            }
            let n = labels.Length
            var train = [n]int32
            var selection = [0]int32
            var reportRows = [0]int32
            if let sp = split {
                FamilyArrays.CheckSplit(sp, n)
                if let g = groups {
                    let owner = Dictionary[string, int32]()
                    let slices = [][]int32{sp.Train, sp.Selection, sp.Report}
                    for part in 0 ... slices.Length {
                        for row in slices[part] {
                            OperationScope.Check()
                            if owner.TryGetValue(g[row], out let previous) && previous != part {
                                throw ContractError("family_split", "A group may not span split slices")
                            }
                            owner[g[row]] = part
                        }
                    }
                }
                train = sp.Train
                selection = sp.Selection
                reportRows = sp.Report
                for part in[][]int32{train, selection, reportRows} {
                    for i in part {
                        if i < 0 || i >= n {
                            throw ContractError("family_split", "Split indices are out of range")
                        }
                    }
                }
            } else {
                for i in 0 ... n {
                    OperationScope.Check()
                    train[i] = i
                }
            }
            let classes = SortedRows(labels)
            let trainCounts = Dictionary[int32, int32]()
            for i in train {
                trainCounts[labels[i]] = trainCounts.GetValueOrDefault(labels[i]) + 1
            }
            for c in classes {
                if trainCounts.GetValueOrDefault(c) < 2 {
                    throw ContractError("family_examples", "Every label needs at least two train rows")
                }
            }
            let weights = rowWeights ?? FamilyMath.RowWeights(labels, balanced, classWeights)
            if weights.Length != labels.Length {
                throw ContractError("family_examples", "Provide one weight per example")
            }
            for weight in weights {
                if !Double.IsFinite(weight) || weight <= 0.0 {
                    throw ContractError("family_examples", "Example weights must be positive finite numbers")
                }
            }
            let universal = head.Clone()
            let ctx = ResidualContext(
                universal,
                question,
                optionVectors,
                vectors,
                true,
                tag.Representation == "features",
                fitOptions
            )
            var trainGroups[]?string = nil
            var k = Math.Min(folds, train.Length)
            if let g = groups {
                let tg = [train.Length]string
                for i in 0 ... train.Length {
                    tg[i] = g[train[i]]
                }
                trainGroups = tg
                k = Math.Min(k, HashSet[string](tg).Count)
            }
            if k < 2 {
                throw ContractError("family_examples", "Cross-validation needs at least two folds")
            }
            let trainLabels = [train.Length]int32
            for i in 0 ... train.Length {
                trainLabels[i] = labels[train[i]]
            }
            let positions = FamilyMath.CvFolds(trainLabels, k, seed, trainGroups)
            let foldRows = [k][]int32
            for f in 0 ... k {
                OperationScope.Check()
                foldRows[f] = [positions[f].Length]int32
                for i in 0 ... positions[f].Length {
                    foldRows[f][i] = train[positions[f][i]]
                }
            }
            let rng = Rng(seed)
            let foldValidation = [k]Episodes
            for f in 0 ... k {
                OperationScope.Check()
                foldValidation[f] = FamilyMath.SampleEpisodes(labels, foldRows[f], classes, foldRows[f].Length, rng)
            }
            let foldK2 = [k]Episodes
            for f in 0 ... k {
                OperationScope.Check()
                foldK2[f] = FamilyMath.SampleEpisodes(labels, foldRows[f], classes, foldRows[f].Length, rng, 2)
            }
            let decays = WeightDecays
            let taskCount = decays.Length * k
            let results = [taskCount]ResidualRun
            let sortedTrain = SortedRows(train)
            let cancellationOptions = ParallelOptions()
            cancellationOptions.CancellationToken = OperationScope.Token
            cancellationOptions.MaxDegreeOfParallelism = if let options = fitOptions {
                options.MaxDegreeOfParallelism
            } else {
                -1
            }
            Parallel.For(
                0,
                taskCount,
                cancellationOptions,
                (t int32) -> {
                    OperationScope.Check()
                    let wd = decays[t / k]
                    let f = t % k
                    let rows = Without(sortedTrain, foldRows[f])
                    let valWeights = EpisodeWeights(weights, foldValidation[f])
                    results[t] = TrainRun(
                        ctx,
                        labels,
                        weights,
                        rows,
                        classes,
                        seed + int64(f),
                        wd,
                        maxEpochs,
                        foldValidation[f],
                        valWeights,
                        patience,
                        foldK2[f]
                    )
                }
            )
            let curves = [decays.Length][]float64
            var chosenWd = 0
            var chosenEpochs = 1
            var bestLoss = Double.PositiveInfinity
            for w in 0 ... decays.Length {
                let curve = [maxEpochs]float64
                for f in 0 ... k {
                    let losses = results[w * k + f].Losses
                    for e in 0 ... maxEpochs {
                        curve[e] += losses[e] / float64(k)
                    }
                }
                curves[w] = curve
                let at = Prob.ArgMax(Negate(curve))
                if curve[at] < bestLoss {
                    bestLoss = curve[at]
                    chosenWd = w
                    chosenEpochs = at + 1
                }
            }
            let oofLogits = List[[]float64]()
            let oofTargets = List[int32]()
            let oofRows = List[int32]()
            for f in 0 ... k {
                oofLogits.AddRange(results[chosenWd * k + f].Logits[chosenEpochs - 1])
                oofTargets.AddRange(foldValidation[f].Target)
                oofRows.AddRange(foldValidation[f].Rows)
            }
            let finalRun = TrainRun(
                ctx,
                labels,
                weights,
                sortedTrain,
                classes,
                seed,
                decays[chosenWd],
                chosenEpochs,
                nil,
                nil,
                nil,
                nil
            )
            let model = finalRun.Scorer
            model.RoundToFloat32()
            var t = 1.0
            var temperatureSource = ""
            if selection.Length > 0 {
                let sel = FamilyMath.SampleEpisodes(labels, selection, classes, selection.Length, rng)
                t = TemperatureCalibration.Fit(ctx.Predict(model, sel), sel.Target)
                temperatureSource = "selection slice"
            } else {
                t = TemperatureCalibration.Fit(oofLogits.ToArray(), oofTargets.ToArray())
                temperatureSource = "out-of-fold logits"
            }
            let oofT = oofTargets.ToArray()
            let cvP = FamilyMath.Probabilities(oofLogits.ToArray(), t)
            let (cvEce, cvInterval) = FamilyMath.EceInterval(cvP, oofT, seed, 500, Pick(groups, oofRows.ToArray()))
            let info = JsonObject()
            info["calibration_input_kind"] = "vector"
            info["calibration_minimum_report_rows"] = minimumReportRows
            info["calibration_error_bar"] = calibrationErrorBar
            info["examples"] = n
            info["split_counts"] = Ints([]int32{train.Length, selection.Length, reportRows.Length})
            info["temperature"] = t
            info["temperature_source"] = temperatureSource
            let settings = JsonObject()
            settings["weight_decay"] = decays[chosenWd]
            settings["epochs"] = chosenEpochs
            settings["chosen_by"] = "$k-fold cross-validation" + if groups != nil {
                " grouped by group_id"
            } else {
                ""
            }
            info["settings"] = settings
            let byWd = JsonObject()
            for w in 0 ... decays.Length {
                byWd[decays[w].ToString(System.Globalization.CultureInfo.InvariantCulture)] = Js.FromVector64(curves[w])
            }
            info["cv_loss_by_weight_decay"] = byWd
            info["cv_accuracy"] = Accuracy(cvP, oofT)
            info["cv_ece"] = cvEce
            info["cv_ece_ci95"] = Js.FromVector64(cvInterval)
            if balanced {
                info["class_weight"] = "balanced"
            } else if let cw = classWeights {
                let o = JsonObject()
                for kv in cw {
                    o[labelNames[kv.Key]] = kv.Value
                }
                info["class_weight"] = o
            } else {
                info["class_weight"] = nil
            }
            info["epochs"] = chosenEpochs
            info["early_stopped"] = false
            info["scorer"] = model.Kind
            info["seed"] = seed
            info["training_sha256"] = FamilyIdentity.ChoiceTraining32(vectors, labels, weights, groups)
            info["split_hashes"] = FamilyIdentity.SplitHashes(FamilySplit(train, selection, reportRows))
            var learned[]bool
            var baseline[]bool
            if reportRows.Length > 0 {
                let rep = FamilyMath.SampleEpisodes(labels, reportRows, classes, reportRows.Length, rng)
                let p = FamilyMath.Probabilities(ctx.Predict(model, rep), t)
                let (ece, interval) = FamilyMath.EceInterval(p, rep.Target, seed, 500, Pick(groups, rep.Rows))
                let required = Math.Max(0, minimumReportRows - reportRows.Length)
                info["report_accuracy"] = Accuracy(p, rep.Target)
                info["report_ece"] = ece
                info["report_ece_ci95"] = Js.FromVector64(interval)
                info["calibrated"] = required == 0 && interval[1] <= calibrationErrorBar
                info["additional_report_items_needed"] = required
                let k2 = FamilyMath.SampleEpisodes(labels, reportRows, classes, reportRows.Length, rng, 2)
                learned = Correct(ctx.Predict(model, k2), k2.Target)
                baseline = Correct(ctx.Predict(nil, k2), k2.Target)
            } else {
                info["report_accuracy"] = nil
                info["report_ece"] = nil
                info["report_ece_ci95"] = nil
                info["calibrated"] = false
                info["additional_report_items_needed"] = minimumReportRows
                let l = List[bool]()
                let b = List[bool]()
                for f in 0 ... k {
                    l.AddRange(results[chosenWd * k + f].K2Correct[chosenEpochs - 1])
                    b.AddRange(Correct(ctx.Predict(nil, foldK2[f]), foldK2[f].Target))
                }
                learned = l.ToArray()
                baseline = b.ToArray()
            }
            let difference = [learned.Length]float64
            for i in 0 ... difference.Length {
                difference[i] = (
                    if learned[i] {
                        1.0
                    } else {
                        0.0
                    }
                ) - (
                    if baseline[i] {
                        1.0
                    } else {
                        0.0
                    }
                )
            }
            let draws = [500]float64
            for r in 0 ... 500 {
                OperationScope.Check()
                var acc = 0.0
                for _ in 0 ... difference.Length {
                    acc += difference[rng.NextInt(difference.Length)]
                }
                draws[r] = acc / float64(Math.Max(1, difference.Length))
            }
            let gain = []float64{Prob.Quantile(draws, 0.025), Prob.Quantile(draws, 0.975)}
            info["k2_gain_ci95"] = Js.FromVector64(gain)
            info["k2_fallback"] = gain[0] <= 0
            info["wall_seconds"] = watch.Elapsed.TotalSeconds
            let isCalibrated = Js.Bool(info["calibrated"]) ?? false
            let family = ResidualChoiceFamily(
                name,
                tag,
                model,
                universal,
                Copy(question),
                Copy(labelNames),
                CopyRows(optionVectors),
                t,
                isCalibrated,
                gain[0] <= 0,
                info
            )
            FamilyIdentity.CopyProvenance(info, family.Report)
            family.MarkFitted()
            return family
        }

        // Venn `_train`: AdamW(lr 1e-3) on `rows` with min(8192, max(2048, 2·rows)) fresh episodes per epoch in
        // batches of 128; with validation episodes records per-epoch loss/logits/k2 correctness and stops after
        // `patience` epochs without a 1e-5 improvement (remaining epochs repeat the last values).
        internal func TrainRun(
            ctx ResidualContext,
            labels[]int32,
            weights[]float64,
            rows[]int32,
            classes[]int32,
            seed int64,
            weightDecay float64,
            epochs int32,
            validation Episodes?,
            valWeights[]?float64,
            patience int32?,
            k2 Episodes?
        ) ResidualRun {
            let model = ResidualChoiceScorer.Create(labels.Length, ctx.D, seed)
            let rng = Rng(seed)
            let parameters = model.Parameters
            let optimizer = AdamW(parameters, 1e-3, weightDecay)
            let grads = model.ZeroGradients()
            let ws = ctx.Workspace(model, classes.Length)
            let k2Weights = if let e2 = k2 {
                let w = [e2.Rows.Length]float64
                for i in 0 ... w.Length {
                    w[i] = 1.0
                }
                w
            } else {
                nil
            }
            let losses = List[float64]()
            let logits = List[[][]float64]()
            let k2Correct = List[[]bool]()
            var best = Double.PositiveInfinity
            var bad = 0
            for _ in 0 ... epochs {
                OperationScope.Check()
                if let p = patience && bad >= p {
                    losses.Add(losses[losses.Count - 1])
                    logits.Add(logits[logits.Count - 1])
                    if k2Correct.Count > 0 {
                        k2Correct.Add(k2Correct[k2Correct.Count - 1])
                    }
                    continue
                }
                let count = Math.Min(8192, Math.Max(2048, rows.Length * 2))
                let training = FamilyMath.SampleEpisodes(labels, rows, classes, count, rng)
                let ew = EpisodeWeights(weights, training)
                var offset = 0
                while offset < count {
                    if offset == 128 {
                        OperationProbe.Reach("residual")
                    }
                    OperationScope.Check()
                    let end = Math.Min(offset + 128, count)
                    for g in grads {
                        Array.Clear(g, 0, g.Length)
                    }
                    ctx.Run(model, training, offset, end, ew, ws, grads, nil)
                    optimizer.Step(parameters, grads)
                    offset = end
                }
                if let v = validation {
                    let out = [v.Rows.Length][]float64
                    let vw = valWeights!!
                    let loss = ctx.Run(model, v, 0, v.Rows.Length, vw, ws, nil, out)
                    losses.Add(loss)
                    logits.Add(out)
                    if let e2 = k2 {
                        k2Correct.Add(Correct(ctx.PredictWithWorkspace(model, e2, ws, k2Weights!!), e2.Target))
                    }
                    if loss < best - 1e-5 {
                        best = loss
                        bad = 0
                    } else {
                        bad += 1
                    }
                }
            }
            return ResidualRun(model, losses, logits, k2Correct)
        }

        private func EpisodeWeights(weights[]float64, e Episodes)[]float64 {
            let r = [e.Rows.Length]float64
            for i in 0 ... r.Length {
                r[i] = weights[e.Rows[i]]
            }
            return r
        }

        private func SortedRows(rows[]int32)[]int32 {
            let s = SortedSet[int32](rows)
            let r = [s.Count]int32
            s.CopyTo(r)
            return r
        }

        // np.setdiff1d(rows, remove): sorted unique rows not in `remove`.
        private func Without(rows[]int32, remove[]int32)[]int32 {
            let drop = HashSet[int32](remove)
            let r = List[int32]()
            for i in rows {
                OperationScope.Check()
                if !drop.Contains(i) {
                    r.Add(i)
                }
            }
            return r.ToArray()
        }

        private func Negate(x[]float64)[]float64 {
            let r = [x.Length]float64
            for i in 0 ... x.Length {
                r[i] = -x[i]
            }
            return r
        }

        private func Pick(groups[]?string, rows[]int32)[]?string {
            guard let g = groups else {
                return nil
            }
            let r = [rows.Length]string
            for i in 0 ... rows.Length {
                OperationScope.Check()
                r[i] = g[rows[i]]
            }
            return r
        }

        private func Correct(logits[][]float64, targets[]int32)[]bool {
            let r = [logits.Length]bool
            for i in 0 ... r.Length {
                r[i] = Prob.ArgMax(logits[i]) == targets[i]
            }
            return r
        }

        private func Accuracy(p[][]float64, targets[]int32) float64 {
            var hits = 0
            for i in 0 ... p.Length {
                if Prob.ArgMax(p[i]) == targets[i] {
                    hits += 1
                }
            }
            return float64(hits) / float64(Math.Max(1, p.Length))
        }

        private func Ints(values[]int32) JsonArray {
            let a = JsonArray()
            for v in values {
                Js.Add(a, JsonValue.Create(v))
            }
            return a
        }

        private func Copy[T](a[]T)[]T {
            let r = [a.Length]T
            Array.Copy(a, r, a.Length)
            return r
        }

        private func CopyRows(rows[][]float32)[][]float32 {
            let r = [rows.Length][]float32
            for i in 0 ... rows.Length {
                r[i] = Copy[float32](rows[i])
            }
            return r
        }

        // Reloads a family saved by `Save`: reads `<basePath>.safetensors`, verifies the sha256 weight digest and
        // uses the stored universal head (falling back to `head` when the file has none).
        public func Load(manifest JsonObject, basePath string, head CosineAbstentionHead? = nil) ResidualChoiceFamily {
            let path = basePath + ".safetensors"
            let tensors = SafeTensors.Read(path)
            let rows = List[[]float32]()
            let names = List[string](tensors.Keys)
            names.Sort(StringComparer.Ordinal)
            for key in names {
                rows.Add(tensors[key].Data)
            }
            if Js.Str(manifest["sha256"]) != FamilyIdentity.Float32RowsSha(rows.ToArray()) {
                throw InvalidDataException("Residual family checksum mismatch")
            }
            let scorer = ResidualChoiceScorer.FromTensors(tensors)
            if let exactSha = Js.Str(manifest["scorer_f64_sha256"]) {
                var count = 0
                for p in scorer.Parameters {
                    count += p.Length
                }
                let exact = FamilyArrays.ReadFloat64(basePath + ".residual.f64", count, exactSha)
                var offset = 0
                for p in scorer.Parameters {
                    Array.Copy(exact, offset, p, 0, p.Length)
                    offset += p.Length
                }
            }
            var universal = head
            let embedded = tensors.ContainsKey("universal.none.0.weight")
            if embedded {
                let u = Dictionary[string, SafeTensor]()
                for kv in tensors {
                    if kv.Key.StartsWith("universal.", StringComparison.Ordinal) {
                        let t = kv.Value
                        let key = kv.Key.Substring(10)
                        u[key] = SafeTensor(key, t.Shape, t.Data)
                    }
                }
                universal = CosineAbstentionHead.FromTensors(u)
            }
            guard let uh = universal else {
                throw FamilyCompatibilityException("Legacy residual family requires a compatible universal head")
            }
            if !embedded &&
                (manifest.ContainsKey("universal_temperature") || manifest.ContainsKey("universal_none_intercept")) {
                throw InvalidDataException("Universal head parameters require embedded weights")
            }
            if let t = Js.Num(manifest["universal_temperature"]) {
                if !(t > 0) || !Double.IsFinite(t) {
                    throw InvalidDataException("Invalid universal temperature")
                }
                uh.Temperature = t
            }
            if let intercept = Js.Num(manifest["universal_none_intercept"]) {
                if !Double.IsFinite(intercept) {
                    throw InvalidDataException("Invalid universal intercept")
                }
                uh.NoneIntercept = intercept
            }
            if uh.Dimensions != scorer.Dimensions {
                if embedded {
                    throw InvalidDataException("Stored residual family and universal head dimensions disagree")
                }
                throw FamilyCompatibilityException(
                    "Configured universal head dimensions differ from the residual family"
                )
            }
            let tag = FamilyFormats.StoredTag(manifest["tag"])
            if tag.Dimensions != scorer.Dimensions {
                throw InvalidDataException("Residual family tag and scorer dimensions disagree")
            }
            guard let name = Js.Str(Js.Get(manifest, "name")), let labelArr = Js.Arr(Js.Get(manifest, "labels")),
            let question = Js.Vector(Js.Get(manifest, "question")), let options = Js.Matrix(
                Js.Get(manifest, "options")
            ),
            let temperature = Js.Num(Js.Get(manifest, "temperature")) else {
                throw InvalidDataException("Incomplete residual family manifest")
            }
            if labelArr.Count < 2 || options.Length != labelArr.Count || question.Length != scorer.Dimensions {
                throw InvalidDataException("Residual family manifest shapes disagree")
            }
            if !Double.IsFinite(temperature) || temperature <= 0.0 {
                throw InvalidDataException("Residual family temperature must be positive and finite")
            }
            let labels = [labelArr.Count]string
            let seen = HashSet[string](StringComparer.Ordinal)
            for i in 0 ... labels.Length {
                guard let label = Js.Str(labelArr[i]) else {
                    throw InvalidDataException("Residual family labels must be strings")
                }
                if label.Length == 0 || label == "none" || !seen.Add(label) {
                    throw InvalidDataException("Residual family labels must be distinct and nonempty")
                }
                if options[i].Length != scorer.Dimensions {
                    throw InvalidDataException("Residual family option vector dimensions disagree")
                }
                labels[i] = label
            }
            let reportNode = Js.Get(manifest, "report")
            var report = JsonObject()
            if reportNode != nil && !Js.IsNull(reportNode) {
                guard let repObj = Js.Obj(reportNode) else {
                    throw InvalidDataException("Residual family report must be a JSON object")
                }
                report = repObj.DeepClone().AsObject()
            }
            let family = ResidualChoiceFamily(
                name,
                tag,
                scorer,
                uh,
                question,
                labels,
                options,
                temperature,
                Js.Bool(Js.Get(manifest, "calibrated")) ?? false,
                Js.Bool(Js.Get(manifest, "k2_fallback")) ?? false,
                report
            )
            FamilyIdentity.Verify(manifest, family)
            family.MarkLoaded()
            return family
        }
    }

    // SHA-256 over the float32 tensor data in ordinal name order (scorer and "universal."-prefixed head tensors).
    private func Tensors() List[SafeTensor] {
        let list = Scorer.ToTensors()
        for t in Universal.ToTensors() {
            list.Add(SafeTensor("universal." + t.Name, t.Shape, t.Data))
        }
        return list
    }

    public prop Sha256 string {
        get {
            let list = Tensors()
            list.Sort((a, b) -> String.CompareOrdinal(a.Name, b.Name))
            let rows = [list.Count][]float32
            for i in 0 ... rows.Length {
                rows[i] = list[i].Data
            }
            return FamilyIdentity.Float32RowsSha(rows)
        }
    }

    // Writes `<basePath>.safetensors` and returns the manifest fields.
    public func Save(basePath string) JsonObject {
        FamilyIdentity.RequireVerifiedProvenance(this, verifiedIdentity)
        let manifest = Manifest(basePath)
        FamilyIdentity.AddProvenance(manifest, this)
        return manifest
    }

    private func Manifest(basePath string?) JsonObject {
        let exact = List[float64]()
        for p in Scorer.Parameters {
            exact.AddRange(p)
        }
        let exactValues = exact.ToArray()
        if let base = basePath {
            let path = base + ".safetensors"
            if let dir = System.IO.Path.GetDirectoryName(path) {
                if dir.Length > 0 {
                    Directory.CreateDirectory(dir)
                }
            }
            SafeTensors.Write(path, Tensors())
            FamilyArrays.WriteFloat64(base + ".residual.f64", exactValues)
        }
        let o = JsonObject()
        o["format_version"] = 1
        o["name"] = name
        o["objective"] = Objective
        o["form"] = Form
        o["tag"] = tag.ToJson()
        o["labels"] = Js.FromStrings(labels)
        o["options"] = Js.FromMatrix(optionVectors)
        o["question"] = Js.FromVector(Question)
        o["fields"] = false
        o["temperature"] = temperature
        o["calibrated"] = calibrated
        o["k2_fallback"] = k2Fallback
        o["scorer"] = Scorer.Kind
        o["scorer_f64_sha256"] = FamilyIdentity.Float64Sha(exactValues)
        o["dimensions"] = Scorer.Dimensions
        o["rank"] = Scorer.Rank
        o["hidden"] = Scorer.Hidden
        o["universal_class"] = "CosineAbstention"
        o["universal_temperature"] = Universal.Temperature
        o["universal_none_intercept"] = Universal.NoneIntercept
        if let base = basePath {
            o["weights"] = System.IO.Path.GetFileName(base + ".safetensors")
        }
        o["sha256"] = Sha256
        o["report"] = report.DeepClone()
        return o
    }

    // Venn `FamilyQuestion`: binds a question vector and an ordered subset of the family's labels (their option
    // vectors must equal the registered ones within 1e-6).
    public func Bind(question[]float32, labels[]string, options[][]float32) IChoiceScorer {
        if labels.Length != options.Length || labels.Length == 0 {
            throw ContractError("family_options", "Provide one option vector per label")
        }
        for i in 0 ... labels.Length {
            let at = Array.IndexOf(this.labels, labels[i])
            if at < 0 {
                throw ContractError("family_options", "Options must belong to the named family")
            }
            let registered = optionVectors[at]
            if options[i].Length != registered.Length {
                throw ContractError("family_options", "Re-register changed family option vectors")
            }
            for j in 0 ... registered.Length {
                if Math.Abs(float64(options[i][j]) - float64(registered[j])) > 1e-6 + 1e-5 * Math.Abs(
                    float64(registered[j])
                ) {
                    throw ContractError("family_options", "Re-register changed family option vectors")
                }
            }
        }
        return ResidualQuestion(Scorer, Universal, question, options)
    }
}

// A residual family bound to one question and option set, for scoring many states (Venn `FamilyQuestion`).
public class ResidualQuestion : IChoiceScorer {
    public let Scorer ResidualChoiceScorer
    public let Prepared PreparedQuestion
    private let q[]float64
    private let options[][]float64
    private let terms[][]float64
    private let qTerm[]float64
    private let local ThreadLocal[ResidualWorkspace]

    public init(scorer ResidualChoiceScorer, universal CosineAbstentionHead, question[]float32, options[][]float32) {
        Scorer = scorer
        Prepared = universal.Prepare(question, options)
        let d = scorer.Dimensions
        q = VectorMath.ToFloat64(question)
        let k = options.Length
        this.options = [k][]float64
        terms = [k][]float64
        for i in 0 ... k {
            let o = VectorMath.ToFloat64(options[i])
            let oq = [d]float64
            for j in 0 ... d {
                oq[j] = o[j] * q[j]
            }
            this.options[i] = o
            terms[i] = [scorer.TermWidth]float64
            scorer.OptionTerm(o, oq, terms[i])
        }
        qTerm = [scorer.Hidden]float64
        scorer.QuestionTerm(q, qTerm)
        let hu = universal.Hidden
        local = ThreadLocal[ResidualWorkspace](() -> ResidualWorkspace(d, k, scorer, hu, 0))
    }

    public prop OptionCount int32 -> options.Length

    // Option logits then "none" for one state (unit-normalized here, like Venn's `pool`).
    public func Logits(state[]float32)[]float64 {
        if state.Length != Scorer.Dimensions {
            throw ArgumentException(
                "State dimension (${state.Length}) does not match scorer dimensions (${Scorer.Dimensions})"
            )
        }
        let unit = VectorMath.Normalize(state)
        let ws = local.Value
        let k = options.Length
        let base = Prepared.Logits(unit)
        Array.Copy(base, ws.Base, k + 1)
        for j in 0 ... unit.Length {
            ws.S[j] = float64(unit[j])
        }
        Array.Copy(qTerm, ws.QTerm, qTerm.Length)
        for i in 0 ... k {
            ws.OptRefs[i] = options[i]
            ws.TermRefs[i] = terms[i]
        }
        Scorer.Forward(ws, q, k, false)
        let out = [k + 1]float64
        Array.Copy(ws.Logits, out, k + 1)
        return out
    }
}
