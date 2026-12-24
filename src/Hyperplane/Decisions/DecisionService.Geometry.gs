package Hyperplane

import System
import System.Collections.Generic
import System.IO
import System.Linq
import System.Text
import System.Text.Json
import System.Text.Json.Nodes
import System.Threading

public partial class DecisionService {
    private func NearestReference(
        question JsonObject,
        values StateValue,
        threshold float64?,
        snapshot DecisionRegistry
    ) JsonObject {
        let store = SnapshotIndex(snapshot, Js.Str(Js.Get(question, "index_ref")))
        CheckFeatureTags(store.Tag, values.Tag)
        guard let outcomes = store.Outcomes else {
            throw ContractError("nearest_input", "NearestReference needs one vector and labeled store")
        }
        if values.Plural {
            throw ContractError("nearest_input", "NearestReference needs one vector and labeled store")
        }
        let x = VectorMath.Normalize(values.Rows[0])
        let n = store.Vectors.Length
        let scores = [n]float64
        for i in 0 ... n {
            OperationScope.Check()
            scores[i] = VectorMath.Dot(x, store.Vectors[i])
        }
        let parsedOutcomes = if let cached = Volatile.Read(in store.CachedOutcomeLabels) {
            cached
        } else {
            let (d, rl) = OutcomeLabels(outcomes)
            let created = CachedIndexOutcomes(d, rl)
            Volatile.Write(ref store.CachedOutcomeLabels, created)
            created
        }
        let distinct = parsedOutcomes.Distinct
        let referenceLabel = parsedOutcomes.ReferenceLabel
        if distinct.Length < 2 {
            throw ContractError("nearest_labels", "Need at least two reference outcomes")
        }
        let nearest = SpaceOps.Nearest(scores, referenceLabel, distinct)
        let familyName = Js.Str(Js.Get(question, "family")) ?? ""
        let t = TemperatureFor(familyName, "NearestReference", snapshot)
        let probability = Prob.Sigmoid(nearest.Margin / t)
        let k = if question.ContainsKey("k") {
            Js.Int(question["k"]) ?? -1
        } else {
            5
        }
        if k < 1 || k > 100 || (question.ContainsKey("k") && Js.Num(question["k"]) != float64(k)) {
            throw ContractError("nearest_k", "Reference count must be in 1..100")
        }
        // Bounded min-heap of size `take <= 100` keeping the top-k largest (score, index) pairs.
        let take = Math.Min(k, n)
        let heapScore = [take]float64
        let heapIdx = [take]int32
        var heapSize = 0
        for i in 0 ... n {
            if (i & 255) == 0 {
                OperationScope.Check()
            }
            let sc = scores[i]
            if heapSize < take {
                heapScore[heapSize] = sc
                heapIdx[heapSize] = i
                SiftUpMin(heapScore, heapIdx, heapSize)
                heapSize += 1
            } else if sc > heapScore[0] || (sc == heapScore[0] && i > heapIdx[0]) {
                heapScore[0] = sc
                heapIdx[0] = i
                SiftDownMin(heapScore, heapIdx, 0, heapSize)
            }
        }
        var end = heapSize - 1
        while end > 0 {
            let ts = heapScore[0]
            heapScore[0] = heapScore[end]
            heapScore[end] = ts
            let ti = heapIdx[0]
            heapIdx[0] = heapIdx[end]
            heapIdx[end] = ti
            SiftDownMin(heapScore, heapIdx, 0, end)
            end -= 1
        }
        let evidence = JsonArray()
        for i in 0 ... heapSize {
            Js.Add(evidence, store.Ids[heapIdx[i]])
        }
        let label = nearest.Label
        let result = JsonObject()
        result["answer"] = if threshold == nil || probability >= threshold {
            label
        } else {
            "none"
        }
        let probabilities = JsonObject()
        probabilities[label] = probability
        probabilities["none"] = 1.0 - probability
        result["probabilities"] = probabilities
        result["confidence"] = probability
        result["calibrated"] = false
        if AllowUnboundCalibration && SnapshotCalibration(snapshot, familyName, "NearestReference") != nil {
            result["calibration_warning"] = "unbound legacy temperature"
        }
        result["evidence_ids"] = evidence
        result["margin"] = nearest.Margin
        result["none_semantics"] = "cannot affirm nearest outcome; not calibrated corpus-wide OOD"
        if let identity = store.ReaderIdentity {
            result["reader_identity"] = identity.ToJson()
        }
        return result
    }

    // Distinct outcome labels (numeric order when every outcome is a number, ordinal otherwise) and each row's label index.
    private func SiftUpMin(scores[]float64, indices[]int32, index int32) {
        var i = index
        while i > 0 {
            let parent = (i - 1) >> 1
            if scores[i] < scores[parent] || (scores[i] == scores[parent] && indices[i] < indices[parent]) {
                let ts = scores[i]
                scores[i] = scores[parent]
                scores[parent] = ts
                let ti = indices[i]
                indices[i] = indices[parent]
                indices[parent] = ti
                i = parent
            } else {
                break
            }
        }
    }

    private func SiftDownMin(scores[]float64, indices[]int32, index int32, size int32) {
        var i = index
        while true {
            let left = (i << 1) + 1
            if left >= size {
                break
            }
            let right = left + 1
            var smallest = left
            if right < size &&
                (scores[right] < scores[left] || (scores[right] == scores[left] && indices[right] < indices[left])) {
                smallest = right
            }
            if scores[smallest] < scores[i] || (scores[smallest] == scores[i] && indices[smallest] < indices[i]) {
                let ts = scores[i]
                scores[i] = scores[smallest]
                scores[smallest] = ts
                let ti = indices[i]
                indices[i] = indices[smallest]
                indices[smallest] = ti
                i = smallest
            } else {
                break
            }
        }
    }

    private func OutcomeLabels(outcomes JsonArray)([]string, []int32) {
        let n = outcomes.Count
        let text = [n]string
        var numeric = true
        let numbers = [n]float64
        for i in 0 ... n {
            OperationScope.Check()
            text[i] = IdText(outcomes[i])
            if text[i] == "none" {
                throw ContractError("nearest_labels", "Outcome labels cannot be 'none'")
            }
            if let v = Js.Num(outcomes[i]) {
                numbers[i] = v
            } else {
                numeric = false
            }
        }
        let distinct = List[int32]()
        let seen = HashSet[string]()
        for i in 0 ... n {
            OperationScope.Check()
            if seen.Add(text[i]) {
                distinct.Add(i)
            }
        }
        distinct.Sort(
            (a, b) -> if numeric {
                numbers[a].CompareTo(numbers[b])
            } else {
                String.CompareOrdinal(text[a], text[b])
            }
        )
        let labels = distinct.Select(i -> text[i]).ToArray()
        let position = Dictionary[string, int32]()
        for i in 0 ... labels.Length {
            position[labels[i]] = i
        }
        let reference = [n]int32
        for i in 0 ... n {
            OperationScope.Check()
            reference[i] = position[text[i]]
        }
        return (labels, reference)
    }

    private func PopulationShift(question JsonObject, values StateValue, revision string) JsonObject {
        if !question.ContainsKey("batch_b") {
            throw ContractError("population_input", "Provide two populations")
        }
        let other = Vector(question["batch_b"], revision)
        CheckFeatureTags(values.Tag, other.Tag)
        if !values.Plural || !other.Plural || values.Rows.Length < 2 || other.Rows.Length < 2 {
            throw ContractError("population_input", "Provide two populations")
        }
        let bandwidth = if question.ContainsKey("bandwidth") {
            Js.Num(question["bandwidth"]) ?? Double.NaN
        } else {
            1.0
        }
        if !Double.IsFinite(bandwidth) || bandwidth <= 0 {
            throw ContractError("population_input", "Bandwidth must be positive and finite")
        }
        var shift ShiftResult
        try {
            shift = SpaceOps.PopulationShift(values.Rows, other.Rows, bandwidth, 200)
        } catch (e ArgumentException) {
            throw ContractError("population_input", e.Message)
        }
        let result = JsonObject()
        result["shifted"] = shift.Shifted
        result["p_value"] = shift.PValue
        result["effect_size"] = shift.EffectSize
        result["test"] = shift.Test
        result["answer"] = shift.Shifted
        result["probabilities"] = nil
        result["confidence"] = nil
        result["calibrated"] = false
        result["p_value_is_posterior"] = false
        return result
    }

    private func SetMembership(question JsonObject, values StateValue, threshold float64?) JsonObject {
        let result = JsonObject()
        if question.ContainsKey("members") {
            let members = Vector(question["members"])
            CheckFeatureTags(values.Tag, members.Tag)
            if values.Plural || !members.Plural {
                throw ContractError("set_input", "Provide candidate and members")
            }
            if threshold != nil {
                throw ContractError("threshold", "Geometric membership has no probability threshold")
            }
            let m = SpaceOps.Membership(values.Rows[0], members.Rows)
            result["answer"] = m.IsMember
            result["distance"] = m.Distance
            result["reference_cutoff"] = m.ReferenceCutoff
            result["probabilities"] = nil
            result["confidence"] = nil
            result["calibrated"] = false
            result["experimental"] = true
            result["scope"] = "geometric k-NN density; not a posterior"
            return result
        }
        if !values.Plural || values.Rows.Length < 2 {
            throw ContractError("set_input", "Odd-one-out requires multiple vectors")
        }
        let method = Js.Str(Js.Get(question, "method")) ?? "centroid"
        if question.ContainsKey("method") && Js.Str(question["method"]) == nil {
            throw ContractError("set_input", "Use centroid or knn5")
        }
        if method == "knn5" {
            if threshold != nil {
                throw ContractError("threshold", "Density ranking has no probability threshold")
            }
            let count = if question.ContainsKey("outliers") {
                Js.Int(question["outliers"]) ?? 0
            } else {
                1
            }
            if count < 1 ||
                count >= values.Rows.Length ||
                (question.ContainsKey("outliers") && Js.Num(question["outliers"]) != float64(count)) {
                throw ContractError("set_input", "Outlier count must be in 1..row_count-1")
            }
            let scores = SpaceOps.KnnOutlierScores(values.Rows)
            let order = List[int32](Enumerable.Range(0, scores.Length))
            order.Sort(
                (a, b) -> {
                    let c = scores[b].CompareTo(scores[a])
                    return if c != 0 {
                        c
                    } else {
                        b.CompareTo(a)
                    }
                }
            )
            if count == 1 {
                result["answer"] = order[0]
            } else {
                let top = JsonArray()
                for i in 0 ... count {
                    Js.Add(top, order[i])
                }
                result["answer"] = top
            }
            result["distances"] = Js.FromVector64(scores)
            result["probabilities"] = nil
            result["confidence"] = nil
            result["calibrated"] = false
            result["scope"] = "k-NN density ranking; not a posterior"
            return result
        }
        if method != "centroid" {
            throw ContractError("set_input", "Use centroid or knn5")
        }
        let distance = SpaceOps.LeaveOneOutDistances(values.Rows)
        let p = Prob.Softmax(distance, 1.0)
        let probabilities = JsonObject()
        for i in 0 ... p.Length {
            probabilities["$i"] = p[i]
        }
        let confidence = p.Max()
        if let t = threshold && confidence < t {
            result["answer"] = "none"
        } else {
            result["answer"] = Prob.ArgMax(distance)
        }
        result["probabilities"] = probabilities
        result["confidence"] = confidence
        result["calibrated"] = false
        result["distances"] = Js.FromVector64(distance)
        return result
    }
}
