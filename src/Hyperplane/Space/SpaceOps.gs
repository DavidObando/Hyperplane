package Hyperplane

import System
import System.Collections.Generic
import System.Threading

public data class NearestResult(Label string, Margin float64, LabelIndex int32)

public data class ShiftResult(Shifted bool, PValue float64, EffectSize float64, Test string)

public data class MembershipResult(IsMember bool, Distance float64, ReferenceCutoff float64)

public data class CounterfactualRow(
    BaseChoice string,
    VariantChoice string,
    ChoiceChanged bool,
    AbstentionChanged bool,
    BaseTies[]string,
    VariantTies[]string,
    MaxSharedLogitDelta float64,
    SharedScoresUnchanged bool
)

public data class CounterfactualResult(
    SameOptionSet bool,
    Added[]string,
    Removed[]string,
    ComparedOptions[]string,
    Rows[]CounterfactualRow
)

// Geometric operations over a vector space (Venn `venn/index`). None of these return posteriors.
public shared class SpaceOps {
    // Label of the best-scoring reference, and the margin between the best and second-best per-label maxima.
    // `labels` are the distinct reference labels in sorted order; `referenceLabel[i]` indexes into them.
    public func Nearest(
        scores[]float64,
        referenceLabel[]int32,
        labels[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    ) NearestResult {
        using let operation = OperationScope.Enter(cancellationToken)
        if labels.Length < 2 {
            throw ContractError("nearest_labels", "Need at least two reference outcomes")
        }
        if scores.Length != referenceLabel.Length {
            throw ContractError("nearest_input", "Scores and reference labels must have equal length")
        }
        let best = [labels.Length]float64
        for i in 0 ... best.Length {
            best[i] = Double.NegativeInfinity
        }
        for r in 0 ... scores.Length {
            OperationScope.Check()
            let score = scores[r]
            if !Double.IsFinite(score) {
                throw ContractError("nearest_input", "Reference scores must be finite")
            }
            let l = referenceLabel[r]
            if l < 0 || l >= labels.Length {
                throw ContractError("nearest_input", "Reference label index is out of range")
            }
            if score > best[l] {
                best[l] = score
            }
        }
        // Stable ascending argsort: the last of tied maxima wins, as with numpy on ties.
        let order = [labels.Length]int32
        for i in 0 ... order.Length {
            order[i] = i
        }
        let sorted = List[int32](order)
        sorted.Sort(
            (a, b) -> {
                let c = best[a].CompareTo(best[b])
                return if c != 0 {
                    c
                } else {
                    a.CompareTo(b)
                }
            }
        )
        let top = sorted[sorted.Count - 1]
        let second = sorted[sorted.Count - 2]
        if !Double.IsFinite(best[top]) || !Double.IsFinite(best[second]) {
            throw ContractError("nearest_labels", "Need at least two scored reference outcomes")
        }
        return NearestResult(labels[top], best[top] - best[second], top)
    }

    // Each row's squared distance to the centroid of the other rows.
    public func LeaveOneOutDistances(
        values[][]float32,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]float64 {
        using let operation = OperationScope.Enter(cancellationToken)
        let n = values.Length
        if n < 2 {
            throw ContractError("set_input", "Leave-one-out distances need at least two rows")
        }
        let d = values[0].Length
        if d < 1 {
            throw ContractError("set_input", "Provide nonempty finite vectors with matching dimensions")
        }
        let sum = [d]float64
        for row in values {
            OperationScope.Check()
            if row.Length != d || !VectorMath.IsFinite(row) {
                throw ContractError("set_input", "Provide finite vectors with matching dimensions")
            }
            for j in 0 ... d {
                sum[j] += float64(row[j])
            }
        }
        let out = [n]float64
        for i in 0 ... n {
            OperationScope.Check()
            var acc = 0.0
            for j in 0 ... d {
                let c = (sum[j] - float64(values[i][j])) / float64(n - 1)
                let diff = float64(values[i][j]) - c
                acc += diff * diff
            }
            out[i] = acc
        }
        return out
    }

    // Each row's squared distance to its k-th nearest other row; larger means more isolated.
    public func KnnOutlierScores(
        values[][]float32,
        k int32 = 5,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]float64 {
        using let operation = OperationScope.Enter(cancellationToken)
        let n = values.Length
        if k < 1 || k >= n {
            throw ContractError("set_input", "Provide finite vectors and 1 <= k < row count")
        }
        let d = values[0].Length
        if d < 1 {
            throw ContractError("set_input", "Provide nonempty finite vectors with matching dimensions")
        }
        let norms = [n]float64
        for i in 0 ... n {
            OperationScope.Check()
            let row = values[i]
            if row.Length != d || !VectorMath.IsFinite(row) {
                throw ContractError("set_input", "Provide finite vectors and 1 <= k < row count")
            }
            norms[i] = VectorMath.Dot(row, row)
        }
        let out = [n]float64
        let distances = [n - 1]float64
        if n <= 4096 {
            let pairDist = [n * n]float64
            for i in 0 ... n {
                OperationScope.Check()
                let ni = norms[i]
                let rowI = i * n
                for j in i + 1 ... n {
                    let dist = Math.Max(0.0, ni + norms[j] - 2.0 * VectorMath.Dot(values[i], values[j]))
                    pairDist[rowI + j] = dist
                    pairDist[j * n + i] = dist
                }
            }
            for i in 0 ... n {
                OperationScope.Check()
                let rowI = i * n
                var c = 0
                for j in 0 ... n {
                    if i != j {
                        distances[c] = pairDist[rowI + j]
                        c += 1
                    }
                }
                Array.Sort(distances)
                out[i] = distances[k - 1]
            }
        } else {
            for i in 0 ... n {
                OperationScope.Check()
                let ni = norms[i]
                var c = 0
                for j in 0 ... n {
                    if i != j {
                        distances[c] = Math.Max(0.0, ni + norms[j] - 2.0 * VectorMath.Dot(values[i], values[j]))
                        c += 1
                    }
                }
                Array.Sort(distances)
                out[i] = distances[k - 1]
            }
        }
        return out
    }

    // Candidate-vs-members k-NN density test (k = min(10, members − 1)); member iff the candidate's k-th cosine
    // distance is within the 95th percentile of the members' own k-th distances.
    public func Membership(
        candidate[]float32,
        members[][]float32,
        cancellationToken CancellationToken = default(CancellationToken)
    ) MembershipResult {
        using let operation = OperationScope.Enter(cancellationToken)
        let k = Math.Min(10, members.Length - 1)
        if k < 1 {
            throw ContractError("set_input", "Membership needs at least two members")
        }
        let d = candidate.Length
        if d < 1 || !VectorMath.IsFinite(candidate) {
            throw ContractError("set_input", "Membership requires finite nonempty vectors with matching dimensions")
        }
        for member in members {
            OperationScope.Check()
            if member.Length != d || !VectorMath.IsFinite(member) {
                throw ContractError("set_input", "Membership requires finite nonempty vectors with matching dimensions")
            }
        }
        let c = VectorMath.Normalize(candidate)
        let m = VectorMath.NormalizeRows(members)
        let n = m.Length
        let reference = [n]float64
        let row = [n - 1]float64
        if n <= 4096 {
            let pairDist = [n * n]float64
            for i in 0 ... n {
                OperationScope.Check()
                let rowI = i * n
                for j in i + 1 ... n {
                    OperationScope.Check()
                    let dist = Math.Max(0.0, 1.0 - VectorMath.Dot(m[i], m[j]))
                    pairDist[rowI + j] = dist
                    pairDist[j * n + i] = dist
                }
            }
            for i in 0 ... n {
                OperationScope.Check()
                let rowI = i * n
                var idx = 0
                for j in 0 ... n {
                    if i != j {
                        row[idx] = pairDist[rowI + j]
                        idx += 1
                    }
                }
                Array.Sort(row)
                reference[i] = row[k - 1]
            }
        } else {
            for i in 0 ... n {
                OperationScope.Check()
                var idx = 0
                for j in 0 ... n {
                    OperationScope.Check()
                    if i != j {
                        row[idx] = Math.Max(0.0, 1.0 - VectorMath.Dot(m[i], m[j]))
                        idx += 1
                    }
                }
                Array.Sort(row)
                reference[i] = row[k - 1]
            }
        }
        let toCandidate = [n]float64
        for j in 0 ... n {
            toCandidate[j] = Math.Max(0.0, 1.0 - VectorMath.Dot(m[j], c))
        }
        Array.Sort(toCandidate)
        let distance = toCandidate[k - 1]
        let cutoff = Prob.Quantile(reference, 0.95)
        return MembershipResult(distance <= cutoff, distance, cutoff)
    }

    // Permutation-calibrated RBF MMD test between two populations. The p-value is not P(shifted).
    public func PopulationShift(
        a[][]float32,
        b[][]float32,
        bandwidth float64 = 1.0,
        permutations int32 = 199,
        seed int64 = 42,
        alpha float64 = 0.05,
        cancellationToken CancellationToken = default(CancellationToken)
    ) ShiftResult {
        using let operation = OperationScope.Enter(cancellationToken)
        if a.Length < 2 || b.Length < 2 || permutations < 19 {
            throw ArgumentException("Need two nonempty populations and at least 19 permutations")
        }
        if !Double.IsFinite(bandwidth) || bandwidth <= 0 {
            throw ArgumentException("Bandwidth must be positive and finite")
        }
        if !Double.IsFinite(alpha) || alpha <= 0 || alpha >= 1 {
            throw ArgumentException("Alpha must be finite and in (0,1)")
        }
        let total = int64(a.Length) + int64(b.Length)
        if total > 1024 {
            throw ContractError(
                "space_rows",
                "PopulationShift supports at most 512 rows per population (1024 combined)",
                413
            )
        }
        let cells = total * total
        if cells > int64(Array.MaxLength) {
            throw ContractError("space_rows", "PopulationShift kernel exceeds the array limit", 413)
        }
        if a.Length > 512 || b.Length > 512 {
            throw ContractError("space_rows", "PopulationShift supports at most 512 rows per population", 413)
        }
        let n = int32(total)
        let all = [n][]float32
        Array.Copy(a, 0, all, 0, a.Length)
        Array.Copy(b, 0, all, a.Length, b.Length)
        let d = all[0].Length
        if d < 1 {
            throw ArgumentException("Population vectors must be nonempty and finite")
        }
        let norms = [n]float64
        for i in 0 ... n {
            OperationScope.Check()
            if all[i].Length != d || !VectorMath.IsFinite(all[i]) {
                throw ArgumentException("Population vectors must be finite with matching dimensions")
            }
            norms[i] = VectorMath.Dot(all[i], all[i])
        }
        let kernel = [int32(cells)]float64
        for i in 0 ... n {
            OperationScope.Check()
            kernel[i * n + i] = 1.0
            for j in i + 1 ... n {
                let dist = Math.Max(norms[i] + norms[j] - 2.0 * VectorMath.Dot(all[i], all[j]), 0.0)
                let scaled = Math.Sqrt(dist) / bandwidth
                let v = Math.Exp(-0.5 * scaled * scaled)
                kernel[i * n + j] = v
                kernel[j * n + i] = v
            }
        }
        let weights = [n]float64
        for i in 0 ... n {
            OperationScope.Check()
            weights[i] = if i < a.Length {
                1.0 / float64(a.Length)
            } else {
                -1.0 / float64(b.Length)
            }
        }
        let observed = Quadratic(kernel, weights, n)
        let rng = Rng(seed)
        var exceed = 0
        let shuffled = [n]float64
        for permutation in 0 ... permutations {
            if permutation == 1 {
                OperationProbe.Reach("population")
            }
            OperationScope.Check()
            Array.Copy(weights, shuffled, n)
            rng.Shuffle[float64](shuffled)
            if Quadratic(kernel, shuffled, n) >= observed {
                exceed += 1
            }
        }
        let p = float64(1 + exceed) / float64(permutations + 1)
        return ShiftResult(
            p <= alpha,
            p,
            Math.Sqrt(Math.Max(observed, 0.0)),
            "permutation-calibrated RBF MMD; p-value is not P(shifted)"
        )
    }

    private func Quadratic(kernel[]float64, w[]float64, n int32) float64 {
        var total = 0.0
        for i in 0 ... n {
            OperationScope.Check()
            var acc = 0.0
            let row = i * n
            for j in 0 ... n {
                acc += kernel[row + j] * w[j]
            }
            total += w[i] * acc
        }
        return total
    }

    // Compares Choice logits (options then a final "none" column) across two candidate frames by option identity.
    public func CompareChoiceLogits(
        baseOptions[]string,
        baseLogits[][]float64,
        variantOptions[]string,
        variantLogits[][]float64,
        atol float64 = 1e-6,
        cancellationToken CancellationToken = default(CancellationToken)
    ) CounterfactualResult {
        using let operation = OperationScope.Enter(cancellationToken)
        if !(atol >= 0) || !Double.IsFinite(atol) {
            throw ArgumentException("atol must be finite and nonnegative")
        }
        ValidateFrame(baseOptions, baseLogits)
        ValidateFrame(variantOptions, variantLogits)
        if baseLogits.Length != variantLogits.Length {
            throw ArgumentException("Both frames must have corresponding state rows")
        }
        let original = List[string](baseOptions)
        original.Add("none")
        let changed = List[string](variantOptions)
        changed.Add("none")
        let afterPosition = Dictionary[string, int32]()
        for i in 0 ... changed.Count {
            afterPosition[changed[i]] = i
        }
        let common = List[string]()
        let commonLeft = List[int32]()
        let commonRight = List[int32]()
        for i in 0 ... original.Count {
            let name = original[i]
            if afterPosition.TryGetValue(name, out let rightIdx) {
                common.Add(name)
                commonLeft.Add(i)
                commonRight.Add(rightIdx)
            }
        }
        let leftIndices = commonLeft.ToArray()
        let rightIndices = commonRight.ToArray()
        let rows = List[CounterfactualRow]()
        for r in 0 ... baseLogits.Length {
            OperationScope.Check()
            let left = baseLogits[r]
            let right = variantLogits[r]
            let leftBest = Prob.ArgMax(left)
            let rightBest = Prob.ArgMax(right)
            var maxDelta = 0.0
            var unchanged = true
            for c in 0 ... leftIndices.Length {
                let delta = Math.Abs(left[leftIndices[c]] - right[rightIndices[c]])
                if !Double.IsFinite(delta) {
                    throw ArgumentException("Shared logit deltas cannot be represented as finite float64 values")
                }
                maxDelta = Math.Max(maxDelta, delta)
                if delta > atol {
                    unchanged = false
                }
            }
            let leftChoice = original[leftBest]
            let rightChoice = changed[rightBest]
            rows.Add(
                CounterfactualRow(
                    leftChoice,
                    rightChoice,
                    leftChoice != rightChoice,
                    (leftChoice == "none") != (rightChoice == "none"),
                    Ties(left, original, atol),
                    Ties(right, changed, atol),
                    maxDelta,
                    unchanged
                )
            )
        }
        let added = List[string]()
        for name in variantOptions {
            if !original.Contains(name) {
                added.Add(name)
            }
        }
        let removed = List[string]()
        for name in baseOptions {
            if !afterPosition.ContainsKey(name) {
                removed.Add(name)
            }
        }
        let same = HashSet[string](baseOptions).SetEquals(variantOptions)
        return CounterfactualResult(same, added.ToArray(), removed.ToArray(), common.ToArray(), rows.ToArray())
    }

    private func Ties(row[]float64, names List[string], atol float64)[]string {
        var maximum = Double.NegativeInfinity
        for v in row {
            maximum = Math.Max(maximum, v)
        }
        let ties = List[string]()
        for i in 0 ... row.Length {
            if maximum - row[i] <= atol {
                ties.Add(names[i])
            }
        }
        return ties.ToArray()
    }

    private func ValidateFrame(options[]string, logits[][]float64) {
        let seen = HashSet[string]()
        if options.Length == 0 {
            throw ArgumentException("Options must be unique nonempty identities other than 'none'")
        }
        for o in options {
            if o.Length == 0 || o == "none" || !seen.Add(o) {
                throw ArgumentException("Options must be unique nonempty identities other than 'none'")
            }
        }
        if logits.Length < 1 {
            throw ArgumentException("Logits must be (states, options + one none column)")
        }
        for row in logits {
            if row.Length != options.Length + 1 {
                throw ArgumentException("Logits must be (states, options + one none column)")
            }
            for v in row {
                if !Double.IsFinite(v) {
                    throw ArgumentException("Logits must be finite; compare only unmasked Choice columns")
                }
            }
        }
    }
}
