package Hyperplane

import System
import System.Collections.Generic
import System.Linq
import System.Text.Json.Nodes
import System.Threading

// A persisted, registered family. `Save` writes weight files beside `basePath` (a path without extension) and
// returns the manifest fields the family needs to reload (merged into the family manifest by `FamilyStore`).
public interface IFamily {
    prop Name string {
        get
    }
    // "choice", "pointwise" or "regress".
    prop Objective string {
        get
    }
    // "linear", "residual", "ridge" or "kernel_ridge".
    prop Form string {
        get
    }
    prop Tag VectorTag {
        get
    }
    prop Report JsonObject {
        get
    }
    // Custom implementations have no implied, verifiable identity unless they provide one.
    prop Identity string? {
        get -> nil
    }
    func Save(basePath string) JsonObject;
}

// Scores one state against a bound question/option set: k option logits followed by the "none" logit.
public interface IChoiceScorer {
    func Logits(state[]float32)[]float64;
}

// Scores one multi-vector (field) state against a bound question/option set: k option logits followed by "none".
public interface IFieldChoiceScorer : IChoiceScorer {
    func FieldLogits(fields[][]float32)[]float64;
}

// A Choice family trained over labeled option vectors (Venn `form=linear|residual`).
public interface IChoiceFamily : IFamily {
    prop Labels[]string {
        get
    }
    prop OptionVectors[][]float32 {
        get
    }
    prop Temperature float64 {
        get
    }
    prop Calibrated bool {
        get
    }
    // When true, two-option questions fall back to the generic head (the family showed no k=2 gain).
    prop K2Fallback bool {
        get
    }
    // Multi-vector (field) states.
    prop Fields bool {
        get
    }
    // Binds the family to a question vector and an ordered subset of its labels with their option vectors.
    func Bind(question[]float32, labels[]string, options[][]float32) IChoiceScorer;
}

// A numeric family (Venn `objective=regress`).
public interface IRegressionFamily : IFamily {
    // True when the family answers only from text (it uses text-derived inputs).
    prop TextOnly bool {
        get
    }
    // One answer per row: {score, interval, interval_level, calibrated, source}.
    func Answers(values[][]float32, texts[]?string)[]JsonObject;

    func AnswersWithCancellation(values[][]float32, texts[]?string, cancellationToken CancellationToken)[]JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        let rows = Answers(values, texts)
        OperationScope.Check()
        return rows
    }
}

// Train/selection/report row indices.
public data class FamilySplit(Train[]int32, Selection[]int32, Report[]int32)

// Per-fit concurrency limit; -1 uses the runtime's default scheduling.
public class FitOptions {
    public let MaxDegreeOfParallelism int32

    public init(maxDegreeOfParallelism int32 = -1) {
        if maxDegreeOfParallelism == 0 || maxDegreeOfParallelism < -1 {
            throw ArgumentOutOfRangeException("maxDegreeOfParallelism")
        }
        MaxDegreeOfParallelism = maxDegreeOfParallelism
    }
}

// Multiple-choice training episodes: `Options` is [count][maximum] class indices (padded with the first option),
// `Mask` marks real options, `Target` is the true option position or `maximum` for "none".
public data class Episodes(Rows[]int32, Options[][]int32, Mask[][]bool, Target[]int32, Maximum int32)

// Helpers shared by Choice and numeric families (Venn `venn/heads/family.py`). Seeded draws use Hyperplane's `Rng`,
// so splits are deterministic but not numpy-identical.
public shared class FamilyMath {
    public func CheckCalibrationCriteria(minimumRows int32, errorBar float64) {
        if minimumRows < 1 || minimumRows > 1000000 || !Double.IsFinite(errorBar) || errorBar < 0 || errorBar > 1 {
            throw ContractError(
                "calibration_criteria",
                "Minimum report rows must be 1..1000000 and error bar must be finite and in [0,1]"
            )
        }
    }

    private func CheckEceInputs(p[][]float64, targets[]int32) {
        if p.Length == 0 || p.Length != targets.Length {
            throw ArgumentException("Calibration needs nonempty probabilities and one target per row")
        }
        let width = p[0].Length
        for i in 0 ... p.Length {
            OperationScope.Check()
            if p[i].Length != width || targets[i] < 0 || targets[i] >= width {
                throw ArgumentException("Calibration rows must have equal width and valid target indices")
            }
            for value in p[i] {
                if !Double.IsFinite(value) || value < 0 || value > 1 {
                    throw ArgumentException("Calibration probabilities must be finite and in [0,1]")
                }
            }
        }
    }

    // Debiased expected calibration error over `bins` equal-width confidence bins.
    public func DebiasedEce(p[][]float64, targets[]int32, bins int32 = 15) float64 {
        if bins < 1 {
            throw ArgumentException("Calibration needs a positive bin count")
        }
        CheckEceInputs(p, targets)
        let n = p.Length
        let counts = [bins]int32
        let accs = [bins]float64
        let confs = [bins]float64
        for i in 0 ... n {
            let best = Prob.ArgMax(p[i])
            let conf = p[i][best]
            let g = Math.Min(int32(conf * float64(bins)), bins - 1)
            counts[g] += 1
            if best == targets[i] {
                accs[g] += 1.0
            }
            confs[g] += conf
        }
        return EceFromBins(counts, accs, confs, n)
    }

    private func EceFromBins(counts[]int32, accs[]float64, confs[]float64, total int32) float64 {
        var result = 0.0
        for g in 0 ... counts.Length {
            let count = counts[g]
            if count > 0 {
                let accuracy = accs[g] / float64(count)
                let variance = accuracy * (1.0 - accuracy) / float64(Math.Max(count - 1, 1))
                let gap = accuracy - confs[g] / float64(count)
                result += float64(count) / float64(total) * Math.Sqrt(Math.Max(gap * gap - variance, 0.0))
            }
        }
        return result
    }

    // The debiased ECE and its 95% bootstrap interval (resampling rows, or whole groups when given).
    public func EceInterval(p[][]float64, targets[]int32, seed int64 = 0, repeats int32 = 500, groups[]?string = nil)(
        float64,
        []float64
    ) {
        if repeats < 1 || (groups != nil && groups.Length != p.Length) {
            throw ArgumentException("Bootstrap needs positive repeats and one group per row when supplied")
        }
        CheckEceInputs(p, targets)
        let bins = 15
        let n = p.Length
        let confidence = [n]float64
        let correct = [n]float64
        let group = [n]int32
        let counts = [bins]int32
        let accs = [bins]float64
        let confs = [bins]float64
        for i in 0 ... n {
            let best = Prob.ArgMax(p[i])
            let conf = p[i][best]
            let c = if best == targets[i] {
                1.0
            } else {
                0.0
            }
            let g = Math.Min(int32(conf * float64(bins)), bins - 1)
            confidence[i] = conf
            correct[i] = c
            group[i] = g
            counts[g] += 1
            accs[g] += c
            confs[g] += conf
        }
        let ece = EceFromBins(counts, accs, confs, n)
        let rng = Rng(seed)
        let draws = [repeats]float64
        var positions List[[]int32]? = nil
        if let g = groups {
            positions = GroupPositions(g)
        }
        for r in 0 ... repeats {
            OperationScope.Check()
            Array.Clear(counts, 0, bins)
            Array.Clear(accs, 0, bins)
            Array.Clear(confs, 0, bins)
            var total = 0
            if let pos = positions {
                let groupCount = pos.Count
                for _ in 0 ... groupCount {
                    let members = pos[rng.NextInt(groupCount)]
                    for idx in members {
                        let g = group[idx]
                        counts[g] += 1
                        accs[g] += correct[idx]
                        confs[g] += confidence[idx]
                    }
                    total += members.Length
                }
            } else {
                for _ in 0 ... n {
                    let idx = rng.NextInt(n)
                    let g = group[idx]
                    counts[g] += 1
                    accs[g] += correct[idx]
                    confs[g] += confidence[idx]
                }
                total = n
            }
            draws[r] = EceFromBins(counts, accs, confs, total)
        }
        return (ece, []float64{Prob.Quantile(draws, 0.025), Prob.Quantile(draws, 0.975)})
    }

    // Row positions per distinct group, groups in ordinal order.
    public func GroupPositions(groups[]string) List[[]int32] {
        let byGroup = SortedDictionary[string, List[int32]](StringComparer.Ordinal)
        for i in 0 ... groups.Length {
            OperationScope.Check()
            if !byGroup.ContainsKey(groups[i]) {
                byGroup[groups[i]] = List[int32]()
            }
            let bucket = byGroup[groups[i]]
            bucket.Add(i)
        }
        let r = List[[]int32]()
        for kv in byGroup {
            r.Add(kv.Value.ToArray())
        }
        return r
    }

    // About 60/20/20 train/selection/report within each label; every label needs at least five rows.
    public func SplitLabels(labels[]int32, seed int64) FamilySplit {
        let rng = Rng(seed)
        let parts = []List[int32]{List[int32](), List[int32](), List[int32]()}
        let distinct = SortedSet[int32](labels)
        for label in distinct {
            let indices = List[int32]()
            for i in 0 ... labels.Length {
                if labels[i] == label {
                    indices.Add(i)
                }
            }
            if indices.Count < 5 {
                throw ContractError("family_examples", "Each registered label needs at least five distinct examples")
            }
            let shuffled = indices.ToArray()
            rng.Shuffle[int32](shuffled)
            let train = Math.Max(1, int32(float64(shuffled.Length) * 0.6))
            let stop = Math.Max(1, int32(float64(shuffled.Length) * 0.2))
            for i in 0 ... shuffled.Length {
                let target = if i < train {
                    parts[0]
                } else if i < train + stop {
                    parts[1]
                } else {
                    parts[2]
                }
                target.Add(shuffled[i])
            }
        }
        return FamilySplit(parts[0].ToArray(), parts[1].ToArray(), parts[2].ToArray())
    }

    // Like SplitLabels but every row of a group stays in one slice; each group must carry one label.
    public func SplitGroups(labels[]int32, groups[]string, seed int64) FamilySplit {
        let positions = GroupPositions(groups)
        let groupLabels = [positions.Count]int32
        for g in 0 ... positions.Count {
            let first = labels[positions[g][0]]
            for i in positions[g] {
                if labels[i] != first {
                    throw ContractError("family_examples", "Each example group must have one label")
                }
            }
            groupLabels[g] = first
        }
        let split = SplitLabels(groupLabels, seed)
        return FamilySplit(
            Expand(split.Train, positions),
            Expand(split.Selection, positions),
            Expand(split.Report, positions)
        )
    }

    private func Expand(groupIndices[]int32, positions List[[]int32])[]int32 {
        let r = List[int32]()
        for g in groupIndices {
            r.AddRange(positions[g])
        }
        r.Sort()
        return r.ToArray()
    }

    // Label-stratified folds: rows (or whole groups) ordered by label with a seeded tiebreak, dealt round robin.
    // Returns k sorted arrays of positions into `labels`.
    public func CvFolds(labels[]int32, k int32, seed int64, groups[]?string = nil)[][]int32 {
        let rng = Rng(seed)
        let folds = [k]List[int32]
        let result = [k][]int32
        if let g = groups {
            let positions = GroupPositions(g)
            let firstLabel = [positions.Count]int32
            let tiebreak = [positions.Count]float64
            for i in 0 ... positions.Count {
                firstLabel[i] = labels[positions[i][0]]
                tiebreak[i] = rng.NextDouble()
            }
            let order = OrderBy(firstLabel, tiebreak)
            for f in 0 ... k {
                OperationScope.Check()
                let rows = List[int32]()
                var i = f
                while i < order.Length {
                    rows.AddRange(positions[order[i]])
                    i += k
                }
                rows.Sort()
                result[f] = rows.ToArray()
            }
            return result
        }
        let tiebreak = [labels.Length]float64
        for i in 0 ... labels.Length {
            OperationScope.Check()
            tiebreak[i] = rng.NextDouble()
        }
        let order = OrderBy(labels, tiebreak)
        for f in 0 ... k {
            OperationScope.Check()
            let rows = List[int32]()
            var i = f
            while i < order.Length {
                rows.Add(order[i])
                i += k
            }
            rows.Sort()
            result[f] = rows.ToArray()
        }
        return result
    }

    private func OrderBy(primary[]int32, secondary[]float64)[]int32 {
        let order = [primary.Length]int32
        for i in 0 ... order.Length {
            order[i] = i
        }
        Array.Sort(
            order,
            (a, b) -> {
                let c = primary[a].CompareTo(primary[b])
                return if c != 0 {
                    c
                } else {
                    secondary[a].CompareTo(secondary[b])
                }
            }
        )
        return order
    }

    // Per-row loss weights: all 1, "balanced" (n / (classes · count)), or per-class weights (missing classes weigh 1).
    public func RowWeights(labels[]int32, balanced bool, classWeights Dictionary[int32, float64]? = nil)[]float64 {
        let w = [labels.Length]float64
        if balanced {
            let counts = Dictionary[int32, int32]()
            for l in labels {
                counts[l] = counts.GetValueOrDefault(l) + 1
            }
            for i in 0 ... w.Length {
                w[i] = float64(labels.Length) / (float64(counts.Count) * float64(counts[labels[i]]))
            }
            return w
        }
        for i in 0 ... w.Length {
            w[i] = if let cw = classWeights {
                cw.GetValueOrDefault(labels[i], 1.0)
            } else {
                1.0
            }
        }
        return w
    }

    // Samples `count` episodes from `indices`: k distinct option classes (2..maxK at random when k is nil) and, with
    // probability `noneRate` when at least three classes exist, the true class omitted (target = "none").
    public func SampleEpisodes(
        labels[]int32,
        indices[]int32,
        classes[]int32,
        count int32,
        rng Rng,
        k int32? = nil,
        noneRate float64 = 0.3,
        maxK int32? = nil
    ) Episodes {
        let maximum = k ?? (maxK ?? classes.Length)
        if maximum < 2 || maximum > classes.Length {
            throw ContractError("family_examples", "Infeasible distinct-option count")
        }
        let rows = [count]int32
        if count > indices.Length {
            for i in 0 ... count {
                rows[i] = indices[rng.NextInt(indices.Length)]
            }
        } else {
            let picked = rng.Choice(indices, count)
            Array.Copy(picked, rows, count)
        }
        let options = [count][]int32
        let mask = [count][]bool
        let targets = [count]int32
        for i in 0 ... count {
            var size = k ?? (2 + rng.NextInt(maximum - 1))
            let truth = labels[rows[i]]
            let others = List[int32]()
            for c in classes {
                if c != truth {
                    others.Add(c)
                }
            }
            let absent = classes.Length >= 3 && rng.NextDouble() < noneRate
            if absent && size == classes.Length {
                size -= 1
            }
            let selected = List[int32](
                rng.Choice(
                    others.ToArray(),
                    if absent {
                        size
                    } else {
                        size - 1
                    }
                )
            )
            if !absent {
                selected.Add(truth)
            }
            let arr = selected.ToArray()
            rng.Shuffle[int32](arr)
            options[i] = [maximum]int32
            mask[i] = [maximum]bool
            for j in 0 ... maximum {
                options[i][j] = if j < size {
                    arr[j]
                } else {
                    arr[0]
                }
                mask[i][j] = j < size
            }
            targets[i] = if absent {
                maximum
            } else {
                Array.IndexOf(arr, truth)
            }
        }
        return Episodes(rows, options, mask, targets, maximum)
    }

    // Softmax of each row of logits divided by `temperature`.
    public func Probabilities(logits[][]float64, temperature float64)[][]float64 {
        let r = [logits.Length][]float64
        for i in 0 ... logits.Length {
            OperationScope.Check()
            r[i] = Prob.Softmax(logits[i], temperature)
        }
        return r
    }

    // Labels must be distinct, nonempty and not "none".
    public func CheckLabels(labels[]string, code string) {
        let seen = HashSet[string]()
        for l in labels {
            if l.Length == 0 || l == "none" || !seen.Add(l) {
                throw ContractError(code, "Option labels must be distinct and cannot be none")
            }
        }
    }
}
