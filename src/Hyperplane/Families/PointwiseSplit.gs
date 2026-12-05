package Hyperplane

import System
import System.Collections.Generic
import System.Linq
import System.Threading

// Partitions connected components of context, candidate and caller group identities. A component is indivisible:
// splitting on just one of these identities would allow a repeated vector or group to leak into another slice.
public shared class PointwiseSplit {
    public func Create(
        contexts[][]float32,
        candidates[][]float32,
        labels[]int32,
        groups[]string,
        seed int64 = 0,
        cancellationToken CancellationToken = default(CancellationToken)
    ) FamilySplit {
        return CreateWithComponents(contexts, candidates, labels, groups, seed, cancellationToken).Item1
    }

    internal func CreateWithComponents(
        contexts[][]float32,
        candidates[][]float32,
        labels[]int32,
        groups[]string,
        seed int64 = 0,
        cancellationToken CancellationToken = default(CancellationToken)
    )(FamilySplit, []int32) {
        using let operation = OperationScope.Enter(cancellationToken)
        let n = labels.Length
        if n < 6 || contexts.Length != n || candidates.Length != n || groups.Length != n {
            throw ContractError(
                "pointwise_split",
                "Provide at least six matching context, candidate, group and outcome rows"
            )
        }
        let parent = Components(contexts, candidates, labels, groups)
        let components = SortedDictionary[int32, List[int32]]()
        for i in 0 ... n {
            let root = Root(parent, i)
            if !components.ContainsKey(root) {
                components[root] = List[int32]()
            }
            components[root].Add(i)
        }
        if components.Count < 3 {
            throw ContractError(
                "pointwise_split",
                "Need at least three independent groups after connecting repeated contexts and candidates"
            )
        }
        let items = components.Values.ToArray()
        let rng = Rng(seed)
        rng.Shuffle[List[int32]](items)
        // Largest components first, with seeded tie order. Greedy assignment balances both class counts.
        let ordered = items.OrderByDescending(g -> g.Count).ToArray()
        let partitions = []List[int32]{List[int32](), List[int32](), List[int32]()}
        let counts = [3, 2]int32
        let totals = [2]int32
        for label in labels {
            totals[label] += 1
        }
        let fractions = []float64{0.6, 0.2, 0.2}
        for group in ordered {
            OperationScope.Check()
            let groupCounts = [2]int32
            for i in group {
                groupCounts[labels[i]] += 1
            }
            var best = 0
            var bestCost = Double.PositiveInfinity
            for p in 0 ... 3 {
                var cost = 0.0
                for k in 0 ... 2 {
                    let target = Math.Max(1.0, fractions[p] * float64(totals[k]))
                    let before = float64(counts[p, k]) / target
                    let after = float64(counts[p, k] + groupCounts[k]) / target
                    cost += (after * after - before * before) * target
                }
                if cost < bestCost {
                    best = p
                    bestCost = cost
                }
            }
            partitions[best].AddRange(group)
            for k in 0 ... 2 {
                counts[best, k] += groupCounts[k]
            }
        }
        for p in 0 ... 3 {
            if partitions[p].Count == 0 {
                throw ContractError(
                    "pointwise_split",
                    "Unable to populate all slices without splitting a connected group"
                )
            }
            partitions[p].Sort()
        }
        if counts[0, 0] < 2 || counts[0, 1] < 2 {
            throw ContractError("pointwise_split", "Training slice needs at least two examples of each outcome")
        }
        return (FamilySplit(partitions[0].ToArray(), partitions[1].ToArray(), partitions[2].ToArray()), parent)
    }

    internal func Components(contexts[][]float32, candidates[][]float32, labels[]int32, groups[]string)[]int32 {
        let n = labels.Length
        let parent = [n]int32
        for i in 0 ... n {
            OperationScope.Check()
            if groups[i] == nil ||
                groups[i].Length == 0 ||
                groups[i].Length > 256 ||
                (labels[i] != 0 && labels[i] != 1) ||
                contexts[i].Length == 0 ||
                candidates[i].Length == 0 ||
                !VectorMath.IsFinite(contexts[i]) || !VectorMath.IsFinite(candidates[i]) {
                throw ContractError("pointwise_split", "Every row needs a group, binary outcome and finite vectors")
            }
            parent[i] = i
        }
        let groupOwners = Dictionary[string, int32](StringComparer.Ordinal)
        let contextOwners = Dictionary[int32, int32](ChoiceStateComparer(contexts))
        let candidateOwners = Dictionary[int32, int32](ChoiceStateComparer(candidates))
        for i in 0 ... n {
            OperationScope.Check()
            if groupOwners.TryGetValue(groups[i], out let prevGroup) {
                Union(parent, i, prevGroup)
            } else {
                groupOwners[groups[i]] = i
            }
            if contextOwners.TryGetValue(i, out let prevCtx) {
                Union(parent, i, prevCtx)
            } else {
                contextOwners[i] = i
            }
            if candidateOwners.TryGetValue(i, out let prevCand) {
                Union(parent, i, prevCand)
            } else {
                candidateOwners[i] = i
            }
        }
        for i in 0 ... n {
            parent[i] = Root(parent, i)
        }
        return parent
    }

    // Returns empty if the available independent groups cannot support binary validation in every fold.
    internal func Folds(components[]int32, labels[]int32, training[]int32, seed int64)[][]int32 {
        let grouped = SortedDictionary[int32, List[int32]]()
        for i in training {
            if !grouped.ContainsKey(components[i]) {
                grouped[components[i]] = List[int32]()
            }
            grouped[components[i]].Add(i)
        }
        if grouped.Count < 3 {
            return [0][]int32
        }
        let items = grouped.Values.ToArray()
        let rng = Rng(seed)
        rng.Shuffle[List[int32]](items)
        let ordered = items.OrderByDescending(g -> g.Count).ToArray()
        let folds = []List[int32]{List[int32](), List[int32](), List[int32]()}
        let counts = [3, 2]int32
        let totals = [2]int32
        for i in training {
            totals[labels[i]] += 1
        }
        for group in ordered {
            OperationScope.Check()
            let groupCounts = [2]int32
            for i in group {
                groupCounts[labels[i]] += 1
            }
            var best = 0
            var bestCost = Double.PositiveInfinity
            for f in 0 ... 3 {
                var cost = 0.0
                for k in 0 ... 2 {
                    let target = Math.Max(1.0, float64(totals[k]) / 3.0)
                    let before = float64(counts[f, k]) / target
                    let after = float64(counts[f, k] + groupCounts[k]) / target
                    cost += (after * after - before * before) * target
                }
                if cost < bestCost {
                    best = f
                    bestCost = cost
                }
            }
            folds[best].AddRange(group)
            for k in 0 ... 2 {
                counts[best, k] += groupCounts[k]
            }
        }
        let result = [3][]int32
        for f in 0 ... 3 {
            for k in 0 ... 2 {
                if counts[f, k] == 0 || counts[f, k] == totals[k] {
                    return [0][]int32
                }
            }
            folds[f].Sort()
            result[f] = folds[f].ToArray()
        }
        return result
    }

    private func Root(parent[]int32, value int32) int32 {
        var i = value
        while parent[i] != i {
            parent[i] = parent[parent[i]]
            i = parent[i]
        }
        return i
    }

    private func Union(parent[]int32, left int32, right int32) {
        let a = Root(parent, left)
        let b = Root(parent, right)
        if a != b {
            parent[a] = b
        }
    }
}
