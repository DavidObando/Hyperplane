package Hyperplane

import System
import System.Collections.Generic
import System.Text.Json.Nodes

// Expand outwards in a sorted projection onto the widest coordinate. Filtering happens
// during expansion so ineligible rows never consume the distance-evaluation budget.
internal class OutcomeCandidateIndex {
    private let axis int32
    private let order[]int32
    private let vectors[][]float32

    public init(rows[][]float32) {
        vectors = rows
        let dimensions = rows[0].Length
        let low = [dimensions]float32
        let high = [dimensions]float32
        Array.Copy(rows[0], low, dimensions)
        Array.Copy(rows[0], high, dimensions)
        order = [rows.Length]int32
        for i in 0 ... rows.Length {
            OperationScope.Check()
            order[i] = i
            for j in 0 ... dimensions {
                low[j] = Math.Min(low[j], rows[i][j])
                high[j] = Math.Max(high[j], rows[i][j])
            }
        }
        var widest = 0
        for j in 1 ... dimensions {
            if float64(high[j]) - float64(low[j]) > float64(high[widest]) - float64(low[widest]) {
                widest = j
            }
        }
        axis = widest
        OutcomeNeighborOrder.Sort(
            order,
            (a, b) -> {
                let cmp = rows[a][widest].CompareTo(rows[b][widest])
                if cmp == 0 {
                    return a.CompareTo(b)
                }
                return cmp
            }
        )
    }

    private func Gap(index int32, target float64) float64 {
        if index < 0 || index >= order.Length {
            return Double.PositiveInfinity
        }
        return Math.Abs(float64(vectors[order[index]][axis]) - target)
    }

    public func Candidates(query[]float32, budget int32, metadata[]JsonObject?, filters JsonObject?) List[int32] {
        var lo = 0
        var hi = order.Length
        let target = float64(query[axis])
        while lo < hi {
            let mid = lo + (hi - lo) / 2
            if float64(vectors[order[mid]][axis]) < target {
                lo = mid + 1
            } else {
                hi = mid
            }
        }
        var left = lo - 1
        var right = lo
        let result = List[int32](budget)
        while result.Count < budget && (left >= 0 || right < order.Length) {
            OperationScope.Check()
            var pos int32
            if Gap(left, target) <= Gap(right, target) {
                pos = order[left]
                left -= 1
            } else {
                pos = order[right]
                right += 1
            }
            if InMemoryOutcomeStore.Matches(metadata[pos], filters) {
                result.Add(pos)
            }
        }
        return result
    }
}

// A writable in-memory index. Exact-key hits bypass the projection; other searches
// rerank up to max(k, candidateCount) eligible rows per option by full squared L2.
public class ApproximateOutcomeStore : IWritableOutcomeStore {
    private let memory InMemoryOutcomeStore
    private let budget int32

    public init(
        tag VectorTag,
        candidateCount int32 = 128,
        exactMatchPolicy OutcomeExactMatchPolicy = OutcomeExactMatchPolicy.VennFloat16
    ) {
        if candidateCount < 1 {
            throw ArgumentOutOfRangeException("candidateCount")
        }
        budget = candidateCount
        memory = InMemoryOutcomeStore(tag, exactMatchPolicy, candidateCount, nil)
    }

    public prop Tag VectorTag -> memory.Tag
    public prop Count int32 -> memory.Count
    public prop CandidateCount int32 -> budget
    public prop ExactMatchPolicy OutcomeExactMatchPolicy -> memory.ExactMatchPolicy
    public prop ReadAfterWrite string -> memory.ReadAfterWrite
    public prop Distance string -> memory.Distance

    public func Add(id string, option string, vector[]float32, outcome float64, metadata JsonObject? = nil) {
        memory.Add(id, option, vector, outcome, metadata)
    }

    public func Search(queries[][]float32, options[]string, k int32, filters JsonObject?, exactMatch bool) Dictionary[
        string,
        [][]Evidence
    ] -> memory.Search(queries, options, k, filters, exactMatch)

    public func Export() Dictionary[string, OptionCases] -> memory.Export()
}
