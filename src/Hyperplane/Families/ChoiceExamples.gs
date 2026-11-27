package Hyperplane

import System
import System.Collections.Generic
import System.Text.Json.Nodes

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
        let keys = Dictionary[string, int32]()
        let statePartition = Dictionary[string, int32]()
        for i in 0 ... n {
            OperationScope.Check()
            let stateKey = ChoiceStateKey.From64(vectors[i], residual)
            if statePartition.TryGetValue(stateKey, out let previous) && previous != partition[i] {
                throw ContractError(
                    "family_split",
                    "Identical normalized states cannot span split slices or excluded rows"
                )
            }
            statePartition[stateKey] = partition[i]
            let key = JsonObject()
            key["vector"] = Js.FromVector64(raw[i])
            key["label"] = labels[i]
            key["text"] = texts[i]
            if let g = groups {
                key["group"] = g[i]
            }
            let encoded = CanonicalJson.Serialize(key)
            if keys.TryGetValue(encoded, out let existing) {
                mapping[i] = existing
                mass[existing] += weights[i]
                if !Double.IsFinite(mass[existing]) || mass[existing] > 100000000.0 {
                    throw ContractError("family_examples", "Total example weight must not exceed 100000000")
                }
            } else {
                let index = rows.Count
                keys[encoded] = index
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
        let stateOwners = Dictionary[string, int32]()
        let groupOwners = Dictionary[string, int32]()
        var repeatedState = false
        for i in 0 ... rows.Count {
            parents[i] = i
        }
        for i in 0 ... rows.Count {
            OperationScope.Check()
            let key = ChoiceStateKey.From64(rows[i], residual)
            if stateOwners.TryGetValue(key, out let owner) {
                Union(parents, i, owner)
                repeatedState = true
            } else {
                stateOwners[key] = i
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

internal shared class ChoiceStateKey {
    public func From64(row[]float64, residual bool) string {
        if residual {
            let converted = [row.Length]float32
            for i in 0 ... row.Length {
                converted[i] = float32(row[i])
            }
            return From32(VectorMath.Normalize(converted))
        }
        let canonical = [row.Length]float64
        for i in 0 ... row.Length {
            canonical[i] = if row[i] == 0.0 {
                0.0
            } else {
                row[i]
            }
        }
        return Convert.ToBase64String(Hashing.Float64Bytes(canonical))
    }

    public func From32(row[]float32) string {
        let canonical = [row.Length]float32
        for i in 0 ... row.Length {
            canonical[i] = if row[i] == 0.0f {
                0.0f
            } else {
                row[i]
            }
        }
        return Convert.ToBase64String(Hashing.Float32Bytes([][]float32{canonical}))
    }
}
