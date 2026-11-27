package Hyperplane

import System
import System.Collections.Generic

// Coalesce identical observations before splitting or fitting, while retaining raw inputs for provenance.
internal class ChoiceExamples {
    public let Raw[][]float64
    public let Vectors[][]float64
    public let Labels[]int32
    public let Weights[]float64
    public let Texts[]string
    public let Groups[]?string
    public let FitGroups[]?string
    public let Split FamilySplit?
    public let StateGrouped bool

    public init(
        raw[][]float64,
        vectors[][]float64,
        labels[]int32,
        weights[]float64,
        texts[]string,
        groups[]?string,
        split FamilySplit?,
        residual bool
    ) {
        let n = labels.Length
        let partition = [n]int32
        Array.Fill(partition, -1)
        if let s = split {
            FamilyArrays.CheckSplit(s, n)
            let slices = [][]int32{s.Train, s.Selection, s.Report}
            for p in 0 ... 3 {
                for i in slices[p] {
                    partition[i] = p
                }
            }
        } else {
            Array.Fill(partition, 0)
        }
        let rawRows = List[[]float64]()
        let rows = List[[]float64]()
        let targets = List[int32]()
        let mass = List[float64]()
        let rowTexts = List[string]()
        let rowGroups = List[string]()
        let mapping = [n]int32
        let keys = Dictionary[int32, int32](ChoiceObservationComparer(raw, labels, texts, groups))
        let stateOwners = Dictionary[int32, int32](ChoiceStateComparer(vectors, residual))
        for i in 0 ... n {
            OperationScope.Check()
            var stateOwner = i
            if stateOwners.TryGetValue(i, out let previous) {
                stateOwner = previous
            } else {
                stateOwners[i] = i
            }
            if partition[stateOwner] != partition[i] {
                throw ContractError(
                    "family_split",
                    "Identical normalized states cannot span split slices or excluded rows"
                )
            }
            if keys.TryGetValue(i, out let existing) {
                mapping[i] = existing
                mass[existing] += weights[i]
                if !Double.IsFinite(mass[existing]) || mass[existing] > 100000000.0 {
                    throw ContractError("family_examples", "Total example weight must not exceed 100000000")
                }
            } else {
                let index = rows.Count
                keys[i] = index
                mapping[i] = index
                rawRows.Add(raw[i])
                rows.Add(vectors[i])
                targets.Add(labels[i])
                mass.Add(weights[i])
                rowTexts.Add(texts[i])
                if let g = groups {
                    rowGroups.Add(g[i])
                }
            }
        }
        Raw = rawRows.ToArray()
        Vectors = rows.ToArray()
        Labels = targets.ToArray()
        Weights = mass.ToArray()
        Texts = rowTexts.ToArray()
        Groups = if groups != nil {
            rowGroups.ToArray()
        } else {
            nil
        }
        if let s = split {
            let parts = []List[int32]{List[int32](), List[int32](), List[int32]()}
            let added = HashSet[int32]()
            let slices = [][]int32{s.Train, s.Selection, s.Report}
            for p in 0 ... 3 {
                for i in slices[p] {
                    if added.Add(mapping[i]) {
                        parts[p].Add(mapping[i])
                    }
                }
            }
            Split = FamilySplit(parts[0].ToArray(), parts[1].ToArray(), parts[2].ToArray())
        } else {
            Split = nil
        }

        // Connected components of state and caller groups prevent leakage in CV and explicit splits.
        let parents = [rows.Count]int32
        let mergedOwners = Dictionary[int32, int32](ChoiceStateComparer(Vectors, residual))
        let groupOwners = Dictionary[string, int32]()
        var repeatedState = false
        for i in 0 ... rows.Count {
            parents[i] = i
        }
        for i in 0 ... rows.Count {
            OperationScope.Check()
            if mergedOwners.TryGetValue(i, out let owner) {
                Union(parents, i, owner)
                repeatedState = true
            } else {
                mergedOwners[i] = i
            }
            if let g = Groups {
                if groupOwners.TryGetValue(g[i], out let owner) {
                    Union(parents, i, owner)
                } else {
                    groupOwners[g[i]] = i
                }
            }
        }
        if repeatedState {
            let combined = [rows.Count]string
            for i in 0 ... rows.Count {
                combined[i] = Root(parents, i).ToString(System.Globalization.CultureInfo.InvariantCulture)
            }
            FitGroups = combined
        } else {
            FitGroups = Groups
        }
        StateGrouped = repeatedState
    }

    private func Root(parents[]int32, index int32) int32 {
        var i = index
        while parents[i] != i {
            parents[i] = parents[parents[i]]
            i = parents[i]
        }
        return i
    }

    private func Union(parents[]int32, a int32, b int32) {
        let ra = Root(parents, a)
        let rb = Root(parents, b)
        if ra != rb {
            parents[ra] = rb
        }
    }
}

// Dictionary keys are row indices; equality checks existing vectors even on hash collisions. Observation
// equality preserves signed zero as canonical JSON does, while state equality intentionally folds it.
internal class ChoiceObservationComparer : IEqualityComparer[int32] {
    private let rows[][]float64
    private let labels[]int32
    private let texts[]string
    private let groups[]?string

    public init(rows[][]float64, labels[]int32, texts[]string, groups[]?string) {
        this.rows = rows
        this.labels = labels
        this.texts = texts
        this.groups = groups
    }

    public func Equals(a int32, b int32) bool {
        if labels[a] != labels[b] || !StringComparer.Ordinal.Equals(texts[a], texts[b]) {
            return false
        }
        if let g = groups {
            if !StringComparer.Ordinal.Equals(g[a], g[b]) {
                return false
            }
        }
        let left = rows[a]
        let right = rows[b]
        if left.Length != right.Length {
            return false
        }
        for i in 0 ... left.Length {
            if BitConverter.DoubleToInt64Bits(left[i]) != BitConverter.DoubleToInt64Bits(right[i]) {
                return false
            }
        }
        return true
    }

    public func GetHashCode(index int32) int32 {
        var hash = HashCode()
        hash.Add[int32](labels[index])
        hash.Add[string](texts[index], StringComparer.Ordinal)
        if let g = groups {
            hash.Add[string](g[index], StringComparer.Ordinal)
        }
        let row = rows[index]
        hash.Add[int32](row.Length)
        for value in row {
            hash.Add[int64](BitConverter.DoubleToInt64Bits(value))
        }
        return hash.ToHashCode()
    }
}

// Residual states are compared after the same float32 conversion and normalization used by the scorer.
internal class ChoiceStateComparer : IEqualityComparer[int32] {
    private let rows64[]?[]float64
    private let rows32[]?[]float32
    private let norms[]?float64

    public init(rows[][]float64, residual bool) {
        rows64 = rows
        rows32 = nil
        if residual {
            let values = [rows.Length]float64
            for i in 0 ... rows.Length {
                OperationScope.Check()
                var sum = 0.0
                for value in rows[i] {
                    let v = float64(float32(value))
                    sum += v * v
                }
                values[i] = Math.Max(Math.Sqrt(sum), 1e-12)
            }
            norms = values
        } else {
            norms = nil
        }
    }

    public init(rows[][]float32) {
        rows64 = nil
        rows32 = rows
        let values = [rows.Length]float64
        for i in 0 ... rows.Length {
            OperationScope.Check()
            values[i] = Math.Max(VectorMath.Norm(rows[i]), 1e-12)
        }
        norms = values
    }

    private func Length(index int32) int32 {
        if let rows = rows64 {
            return rows[index].Length
        }
        return rows32!![index].Length
    }

    private func SingleBits(index int32, position int32) int32 {
        let value = if let rows = rows64 {
            float32(rows[index][position])
        } else {
            rows32!![index][position]
        }
        let normalized = float32(float64(value) / norms!![index])
        return if normalized == 0.0f {
            0
        } else {
            BitConverter.SingleToInt32Bits(normalized)
        }
    }

    private func DoubleBits(index int32, position int32) int64 {
        let value = rows64!![index][position]
        return if value == 0.0 {
            0L
        } else {
            BitConverter.DoubleToInt64Bits(value)
        }
    }

    public func Equals(a int32, b int32) bool {
        let count = Length(a)
        if count != Length(b) {
            return false
        }
        for i in 0 ... count {
            if norms != nil {
                if SingleBits(a, i) != SingleBits(b, i) {
                    return false
                }
            } else {
                if DoubleBits(a, i) != DoubleBits(b, i) {
                    return false
                }
            }
        }
        return true
    }

    public func GetHashCode(index int32) int32 {
        var hash = HashCode()
        let count = Length(index)
        hash.Add[int32](count)
        for i in 0 ... count {
            if norms != nil {
                hash.Add[int32](SingleBits(index, i))
            } else {
                hash.Add[int64](DoubleBits(index, i))
            }
        }
        return hash.ToHashCode()
    }
}

internal class ChoiceLabeledStateComparer : IEqualityComparer[int32] {
    private let states ChoiceStateComparer
    private let labels[]int32

    public init(states ChoiceStateComparer, labels[]int32) {
        this.states = states
        this.labels = labels
    }

    public func Equals(a int32, b int32) bool -> labels[a] == labels[b] && states.Equals(a, b)

    public func GetHashCode(index int32) int32 -> HashCode.Combine(labels[index], states.GetHashCode(index))
}
