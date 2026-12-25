package Hyperplane

import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Text.Json.Nodes
import System.Threading

// Exported store cases flattened for fitting: float16-rounded state keys, stored option index, outcome and slice
// (0 train, 1 early stop, 2 report).
public data class OutcomeRecords(X[][]float32, Action[]int32, Outcome[]float64, Slice[]int32)

// The store's own policy at each state: greedy option index, per-option utilities (NaN if unsupported) and the
// mean outcome of the k nearest returned cases across all options (the AWR baseline).
public data class MemoryPolicy(Greedy[]int32, Utilities[][]float64, Baseline[]float64)

// Rank-r bilinear score per option: (L·x)·(R·o) + bias (Venn `BilinearHead`).
public class BilinearHead {
    public let StateDimensions int32
    public let OptionDimensions int32
    public let Rank int32
    // Row-major [Rank, StateDimensions].
    public let Left[]float64
    // Row-major [Rank, OptionDimensions].
    public let Right[]float64
    public let Bias[]float64

    public init(stateDimensions int32, optionDimensions int32, rank int32 = 16, seed int64 = 0) {
        StateDimensions = stateDimensions
        OptionDimensions = optionDimensions
        Rank = rank
        Left = [rank * stateDimensions]float64
        Right = [rank * optionDimensions]float64
        Bias = [1]float64
        let rng = Rng(seed)
        let bl = 1.0 / Math.Sqrt(float64(stateDimensions))
        for i in 0 ... Left.Length {
            Left[i] = (2.0 * rng.NextDouble() - 1.0) * bl
        }
        let br = 1.0 / Math.Sqrt(float64(optionDimensions))
        for i in 0 ... Right.Length {
            Right[i] = (2.0 * rng.NextDouble() - 1.0) * br
        }
    }

    public prop Parameters int32 -> Left.Length + Right.Length + 1

    public func Project(weights[]float64, width int32, v[]float32)[]float64 {
        let r = [Rank]float64
        ProjectInto(weights, width, v, r)
        return r
    }

    internal func ProjectInto(weights[]float64, width int32, v[]float32, dest[]float64) {
        if v.Length != width {
            throw ArgumentException("Vector dimension (${v.Length}) does not match expected width ($width)")
        }
        for k in 0 ... Rank {
            var acc = 0.0
            let row = k * width
            for j in 0 ... width {
                acc += weights[row + j] * float64(v[j])
            }
            dest[k] = acc
        }
    }

    public func OptionProjections(options[][]float32)[][]float64 {
        let r = [options.Length][]float64
        for o in 0 ... options.Length {
            r[o] = Project(Right, OptionDimensions, options[o])
        }
        return r
    }

    // Scores per option for one state.
    public func Scores(x[]float32, projectedOptions[][]float64)[]float64 {
        let u = Project(Left, StateDimensions, x)
        let s = [projectedOptions.Length]float64
        for o in 0 ... s.Length {
            s[o] = VectorMath.Dot64(u, projectedOptions[o]) + Bias[0]
        }
        return s
    }

    public func Predict(x[][]float32, options[][]float32)[][]float64 {
        let v = OptionProjections(options)
        let r = [x.Length][]float64
        for i in 0 ... x.Length {
            OperationScope.Check()
            r[i] = Scores(x[i], v)
        }
        return r
    }

    public func Clone() BilinearHead {
        let c = BilinearHead(StateDimensions, OptionDimensions, Rank)
        Array.Copy(Left, c.Left, Left.Length)
        Array.Copy(Right, c.Right, Right.Length)
        c.Bias[0] = Bias[0]
        return c
    }

    public func ToTensors() List[SafeTensor] {
        let list = List[SafeTensor]()
        list.Add(SafeTensor("left.weight", []int64{int64(Rank), int64(StateDimensions)}, VectorMath.ToFloat32(Left)))
        list.Add(SafeTensor("right.weight", []int64{int64(Rank), int64(OptionDimensions)}, VectorMath.ToFloat32(Right)))
        list.Add(SafeTensor("bias", []int64{}, []float32{float32(Bias[0])}))
        return list
    }

    shared {
        public func FromTensors(tensors Dictionary[string, SafeTensor]) BilinearHead {
            if !tensors.TryGetValue("left.weight", out let left) || !tensors.TryGetValue(
                "right.weight",
                out let right
            ) ||
                !tensors.TryGetValue("bias", out let bias) {
                throw InvalidDataException("Missing bilinear head tensor")
            }
            if left.Shape.Length != 2 ||
                right.Shape.Length != 2 ||
                left.Shape[0] < 1 ||
                left.Shape[1] < 1 ||
                right.Shape[1] < 1 ||
                left.Shape[0] != right.Shape[0] ||
                left.Shape[0] > int64(Int32.MaxValue) ||
                left.Shape[1] > int64(Int32.MaxValue) ||
                right.Shape[1] > int64(Int32.MaxValue) {
                throw InvalidDataException("Invalid bilinear head tensor shapes")
            }
            if bias.Data.Length != 1 {
                throw InvalidDataException("Invalid bilinear head bias tensor")
            }
            let rank = int32(left.Shape[0])
            let stateDims = int32(left.Shape[1])
            let optionDims = int32(right.Shape[1])
            if int64(rank) * int64(stateDims) != int64(left.Data.Length) ||
                int64(rank) * int64(optionDims) != int64(right.Data.Length) {
                throw InvalidDataException("Bilinear head tensor data length does not match shape")
            }
            if !VectorMath.IsFinite(left.Data) || !VectorMath.IsFinite(right.Data) || !VectorMath.IsFinite(bias.Data) {
                throw InvalidDataException("Bilinear head tensors must be finite")
            }
            let head = BilinearHead(stateDims, optionDims, rank)
            for i in 0 ... head.Left.Length {
                head.Left[i] = float64(left.Data[i])
            }
            for i in 0 ... head.Right.Length {
                head.Right[i] = float64(right.Data[i])
            }
            head.Bias[0] = float64(bias.Data[0])
            return head
        }
    }

    // PyTorch state_dict visits direct parameters before child modules: bias, left.weight, right.weight.
    public func Digest() string {
        let rows = [3][]float32
        rows[0] = []float32{float32(Bias[0])}
        rows[1] = VectorMath.ToFloat32(Left)
        rows[2] = VectorMath.ToFloat32(Right)
        return Hashing.Sha256Hex(Hashing.Float32Bytes(rows))
    }

    internal func LegacyDigest() string {
        return Hashing.Sha256Hex(
            Hashing.Float32Bytes(
                [][]float32{VectorMath.ToFloat32(Left), VectorMath.ToFloat32(Right), []float32{float32(Bias[0])}}
            )
        )
    }
}

// A compiled outcome head: answers nearest_outcome questions without a store lookup.
public class OutcomeHeadFamily {
    public let Head BilinearHead
    public let Options[]string
    public let OptionVectors[][]float32
    public let Tag VectorTag
    public let Objective string
    public let Goal string
    public let MemoryQuestion JsonObject
    public let Report JsonObject

    public init(
        head BilinearHead,
        options[]string,
        optionVectors[][]float32,
        tag VectorTag,
        objective string,
        goal string,
        memoryQuestion JsonObject,
        report JsonObject
    ) {
        Head = head
        Options = options
        OptionVectors = optionVectors
        Tag = tag
        Objective = objective
        Goal = goal
        MemoryQuestion = memoryQuestion
        Report = report
    }

    public prop Sha256 string -> Head.Digest()

    public func Predict(vectors[][]float32)[][]float64 -> Head.Predict(vectors, OptionVectors)

    // Writes `family.json` and `weights.safetensors` into `directory`.
    public func Save(directory string) {
        Directory.CreateDirectory(directory)
        SafeTensors.Write(Path.Combine(directory, "weights.safetensors"), Head.ToTensors())
        let o = JsonObject()
        o["format_version"] = 1
        o["options"] = Js.FromStrings(Options)
        o["option_vectors"] = Js.FromMatrix(OptionVectors)
        o["tag"] = Tag.ToJson()
        o["objective"] = Objective
        o["goal"] = Goal
        o["rank"] = Head.Rank
        o["memory_question"] = MemoryQuestion.DeepClone()
        o["report"] = Report.DeepClone()
        o["sha256"] = Sha256
        o["digest_algorithm"] = "venn-state-dict-f32-v1"
        File.WriteAllText(Path.Combine(directory, "family.json"), Js.Write(o, true, true) + "\n")
    }

    shared {
        public func Load(directory string) OutcomeHeadFamily {
            var parsed JsonNode? = nil
            try {
                parsed = JsonNode.Parse(File.ReadAllText(Path.Combine(directory, "family.json")))
            } catch (System.Text.Json.JsonException) {
                throw InvalidDataException("Invalid outcome family manifest JSON")
            }
            guard let o = Js.Obj(parsed) else {
                throw InvalidDataException("Outcome family manifest must be a JSON object")
            }
            let head = BilinearHead.FromTensors(SafeTensors.Read(Path.Combine(directory, "weights.safetensors")))
            var arr JsonArray? = nil
            var optionVectors[]?[]float32 = nil
            var objective string? = nil
            var goal string? = nil
            var memoryQuestion JsonObject? = nil
            var report JsonObject? = nil
            var tagNode JsonNode? = nil
            var rankNode JsonNode? = nil
            var digest string? = nil
            var algorithm string? = nil
            var marked = false
            try {
                arr = Js.Arr(Js.Get(o, "options"))
                optionVectors = Js.Matrix(Js.Get(o, "option_vectors"))
                objective = Js.Str(Js.Get(o, "objective"))
                goal = Js.Str(Js.Get(o, "goal"))
                memoryQuestion = Js.Obj(Js.Get(o, "memory_question"))
                report = Js.Obj(Js.Get(o, "report"))
                tagNode = Js.Get(o, "tag")
                rankNode = Js.Get(o, "rank")
                digest = Js.Str(Js.Get(o, "sha256"))
                marked = o.ContainsKey("digest_algorithm")
                algorithm = Js.Str(Js.Get(o, "digest_algorithm"))
            } catch (ArgumentException) {
                throw InvalidDataException("Outcome family manifest has duplicate keys")
            }
            guard let optArr = arr,
            let vectors = optionVectors,
            let obj = objective,
            let g = goal,
            let mem = memoryQuestion,
            let rep = report,
            let tNode = tagNode else {
                throw InvalidDataException("Incomplete outcome family manifest")
            }
            if optArr.Count < 1 ||
                vectors.Length != optArr.Count ||
                (obj != "bc" && obj != "awr") ||
                (g != "maximize" && g != "minimize") {
                throw InvalidDataException("Invalid outcome family manifest fields")
            }
            let options = [optArr.Count]string
            let seen = HashSet[string](StringComparer.Ordinal)
            for i in 0 ... options.Length {
                guard let label = Js.Str(optArr[i]) else {
                    throw InvalidDataException("Outcome family options must be strings")
                }
                if label.Length == 0 || label == "none" || !seen.Add(label) {
                    throw InvalidDataException("Outcome family options must be distinct and nonempty")
                }
                if vectors[i].Length != head.OptionDimensions {
                    throw InvalidDataException("Outcome family option vector dimensions disagree with head")
                }
                options[i] = label
            }
            if let rn = rankNode {
                if Js.Int(rn) != head.Rank {
                    throw InvalidDataException("Outcome family rank disagrees with head")
                }
            }
            var tag VectorTag
            try {
                tag = VectorTag.Parse(tNode)
            } catch (e ContractError) {
                throw InvalidDataException(e.Message, e)
            }
            if head.StateDimensions != tag.Dimensions {
                throw InvalidDataException("Outcome family head dimensions disagree with tag")
            }
            let family = OutcomeHeadFamily(head, options, vectors, tag, obj, g, mem, rep)
            let legacy = !marked && digest == head.LegacyDigest()
            if (marked && algorithm != "venn-state-dict-f32-v1") || (digest != family.Sha256 && !legacy) {
                throw InvalidDataException("Outcome family checksum mismatch")
            }
            return family
        }
    }
}

// Fitting helpers for compiled outcome heads (Venn `venn/heads/outcome.py`).
public shared class OutcomeHeads {
    public const Chunk int32 = 64
    public const MinimumCases int32 = 320

    // Assigns insertion-order chunks of cases to slices 0/1/2 (60/20/20) by a seeded permutation.
    public func ChunkSplit(count int32, seed int64, chunk int32 = 64)[]int32 {
        let chunks = (count + chunk - 1) / chunk
        let order = Rng(seed).Permutation(chunks)
        let b0 = int32(Math.Round(float64(chunks) * 0.6))
        let b1 = b0 + int32(Math.Round(float64(chunks) * 0.2))
        let assignment = [chunks]int32
        for i in 0 ... chunks {
            assignment[order[i]] = if i < b0 {
                0
            } else if i < b1 {
                1
            } else {
                2
            }
        }
        let r = [count]int32
        for i in 0 ... count {
            r[i] = assignment[i / chunk]
        }
        return r
    }

    public func RecordsFromStore(
        store IOutcomeStore,
        options[]string,
        seed int64 = 0,
        cancellationToken CancellationToken = default(CancellationToken)
    ) OutcomeRecords {
        using let operation = OperationScope.Enter(cancellationToken)
        let exported = store.ExportWithCancellation(OperationScope.Token)
        let xs = List[[]float32]()
        let actions = List[int32]()
        let outcomes = List[float64]()
        let splits = List[int32]()
        let sizes = List[int32]()
        for index in 0 ... options.Length {
            let cases = exported.GetValueOrDefault(options[index])
            if cases == nil {
                continue
            }
            if cases.Vectors.Length != cases.Outcomes.Length {
                throw ContractError("outcome_request", "Exported cases must be finite vectors with one outcome each")
            }
            for i in 0 ... cases.Vectors.Length {
                OperationScope.Check()
                let key = [cases.Vectors[i].Length]float32
                for j in 0 ... key.Length {
                    key[j] = float32(Half(cases.Vectors[i][j]))
                }
                if !VectorMath.IsFinite(key) || !Double.IsFinite(cases.Outcomes[i]) {
                    throw ContractError(
                        "outcome_request",
                        "Exported cases must be finite vectors with one outcome each"
                    )
                }
                xs.Add(key)
                actions.Add(index)
                let reward = float32(cases.Outcomes[i])
                if !Single.IsFinite(reward) {
                    throw ContractError("outcome_request", "Training outcomes must be representable as finite float32")
                }
                outcomes.Add(float64(reward))
            }
            splits.AddRange(ChunkSplit(cases.Vectors.Length, seed * 7 + int64(index)))
            var begin = 0
            while begin < cases.Vectors.Length {
                OperationScope.Check()
                sizes.Add(Math.Min(Chunk, cases.Vectors.Length - begin))
                begin += Chunk
            }
        }
        if xs.Count < MinimumCases {
            throw ContractError("outcome_request", "Registering a head needs at least $MinimumCases stored cases")
        }
        var split = splits.ToArray()
        if HashSet[int32](split).Count < 3 {
            let assignment = ChunkSplit(sizes.Count * Chunk, seed)
            let rebuilt = List[int32]()
            for c in 0 ... sizes.Count {
                for _ in 0 ... sizes[c] {
                    rebuilt.Add(assignment[c * Chunk])
                }
            }
            split = rebuilt.ToArray()
        }
        return OutcomeRecords(xs.ToArray(), actions.ToArray(), outcomes.ToArray(), split)
    }

    public func ComputeMemoryPolicy(
        store IOutcomeStore,
        x[][]float32,
        options[]string,
        k int32 = 11,
        exactMatch bool = false,
        unsupportedValue float64? = nil,
        goal string = "maximize",
        batch int32 = 1024,
        cancellationToken CancellationToken = default(CancellationToken)
    ) MemoryPolicy {
        using let operation = OperationScope.Enter(cancellationToken)
        let sign = if goal == "maximize" {
            1.0
        } else {
            -1.0
        }
        let greedy = [x.Length]int32
        let utilities = [x.Length][]float64
        let baseline = [x.Length]float64
        var begin = 0
        while begin < x.Length {
            OperationScope.Check()
            let count = Math.Min(batch, x.Length - begin)
            let block = [count][]float32
            Array.Copy(x, begin, block, 0, count)
            let found = store.SearchWithCancellation(block, options, k, nil, exactMatch, OperationScope.Token)
            for row in 0 ... count {
                OperationScope.Check()
                let pool = List[KeyValuePair[float64, float64]]()
                let u = [options.Length]float64
                var best = Double.NegativeInfinity
                var bestIndex = -1
                for index in 0 ... options.Length {
                    OperationScope.Check()
                    let evidence = found[options[index]][row]
                    var mean float64? = nil
                    if evidence.Length > 0 {
                        let rewards = [evidence.Length]float64
                        for i, e in evidence {
                            OperationScope.Check()
                            rewards[i] = e.Outcome
                            pool.Add(KeyValuePair[float64, float64](e.Distance, e.Outcome))
                        }
                        mean = Prob.Mean(rewards)
                    } else {
                        mean = unsupportedValue
                    }
                    u[index] = mean ?? Double.NaN
                    if let m = mean {
                        if sign * m > best {
                            best = sign * m
                            bestIndex = index
                        }
                    }
                }
                utilities[begin + row] = u
                greedy[begin + row] = Math.Max(bestIndex, 0)
                if pool.Count > 0 {
                    // The k nearest pooled cases via a bounded max-heap; ties keep earlier cases (smaller index).
                    let take = Math.Min(k, pool.Count)
                    let heapDist = [take]float64
                    let heapIdx = [take]int32
                    let heapVal = [take]float64
                    var heapSize = 0
                    for i in 0 ... pool.Count {
                        if (i & 255) == 0 {
                            if i == 256 {
                                OperationProbe.Reach("pooled")
                            }
                            OperationScope.Check()
                        }
                        let dist = pool[i].Key
                        let val = pool[i].Value
                        if heapSize < take {
                            heapDist[heapSize] = dist
                            heapIdx[heapSize] = i
                            heapVal[heapSize] = val
                            SiftUpPoolMax(heapDist, heapIdx, heapVal, heapSize)
                            heapSize += 1
                        } else if dist < heapDist[0] || (dist == heapDist[0] && i < heapIdx[0]) {
                            heapDist[0] = dist
                            heapIdx[0] = i
                            heapVal[0] = val
                            SiftDownPoolMax(heapDist, heapIdx, heapVal, 0, heapSize)
                        }
                    }
                    // Extract in ascending (distance, index) order so summation order matches stable selection.
                    var end = heapSize - 1
                    while end > 0 {
                        if (end & 255) == 0 {
                            OperationScope.Check()
                        }
                        let td = heapDist[0]
                        heapDist[0] = heapDist[end]
                        heapDist[end] = td
                        let ti = heapIdx[0]
                        heapIdx[0] = heapIdx[end]
                        heapIdx[end] = ti
                        let tv = heapVal[0]
                        heapVal[0] = heapVal[end]
                        heapVal[end] = tv
                        SiftDownPoolMax(heapDist, heapIdx, heapVal, 0, end)
                        end -= 1
                    }
                    baseline[begin + row] = Prob.Mean(heapVal)
                }
            }
            begin += count
        }
        OperationScope.Check()
        return MemoryPolicy(greedy, utilities, baseline)
    }

    private func SiftUpPoolMax(dist[]float64, idx[]int32, val[]float64, index int32) {
        var i = index
        while i > 0 {
            let parent = (i - 1) >> 1
            if dist[i] > dist[parent] || (dist[i] == dist[parent] && idx[i] > idx[parent]) {
                let td = dist[i]
                dist[i] = dist[parent]
                dist[parent] = td
                let ti = idx[i]
                idx[i] = idx[parent]
                idx[parent] = ti
                let tv = val[i]
                val[i] = val[parent]
                val[parent] = tv
                i = parent
            } else {
                break
            }
        }
    }

    private func SiftDownPoolMax(dist[]float64, idx[]int32, val[]float64, index int32, size int32) {
        var i = index
        while true {
            let left = (i << 1) + 1
            if left >= size {
                break
            }
            let right = left + 1
            var largest = left
            if right < size && (dist[right] > dist[left] || (dist[right] == dist[left] && idx[right] > idx[left])) {
                largest = right
            }
            if dist[largest] > dist[i] || (dist[largest] == dist[i] && idx[largest] > idx[i]) {
                let td = dist[i]
                dist[i] = dist[largest]
                dist[largest] = td
                let ti = idx[i]
                idx[i] = idx[largest]
                idx[largest] = ti
                let tv = val[i]
                val[i] = val[largest]
                val[largest] = tv
                i = largest
            } else {
                break
            }
        }
    }

    // AWR weights exp(sign·(outcome − baseline)/τ) clipped at `clip`; τ is the training-slice outcome spread.
    public func AdvantageWeights(
        outcomes[]float64,
        baseline[]float64,
        split[]int32,
        goal string = "maximize",
        clip float64 = 20.0
    )([]float64, float64) {
        if outcomes.Length != baseline.Length || outcomes.Length != split.Length {
            throw ArgumentException("Provide one baseline and split per outcome")
        }
        if (goal != "maximize" && goal != "minimize") || !Double.IsFinite(clip) || clip <= 0.0 {
            throw ArgumentException("Use maximize or minimize and a finite positive clip")
        }
        let train = List[float64]()
        for i in 0 ... outcomes.Length {
            if (i & 255) == 0 {
                OperationScope.Check()
            }
            if !Double.IsFinite(outcomes[i]) || !Double.IsFinite(baseline[i]) {
                throw ArgumentException("Outcomes and baselines must be finite")
            }
            if split[i] == 0 {
                train.Add(outcomes[i])
            }
        }
        if train.Count == 0 {
            throw ArgumentException("Advantage weights need at least one training outcome")
        }
        var tau = Prob.Std(train.ToArray())
        if !Double.IsFinite(tau) || tau == 0 {
            tau = 1.0
        }
        let sign = if goal == "maximize" {
            1.0
        } else {
            -1.0
        }
        let w = [outcomes.Length]float64
        for i in 0 ... w.Length {
            if (i & 255) == 0 {
                OperationScope.Check()
            }
            let delta = outcomes[i] - baseline[i]
            let advantage = if Double.IsInfinity(delta) {
                outcomes[i] / tau - baseline[i] / tau
            } else {
                delta / tau
            }
            w[i] = float64(float32(Math.Min(Math.Exp(sign * advantage), clip)))
            if !Double.IsFinite(w[i]) {
                throw ArgumentException("Clipped advantage weight must fit in float32")
            }
        }
        return (w, tau)
    }

    // Fits a bilinear head by (weighted) cross-entropy on `labels` with AdamW, early stopping on slice 1.
    public func Fit(
        records OutcomeRecords,
        labels[]int32,
        optionVectors[][]float32,
        weights[]?float64 = nil,
        seed int64 = 0,
        rank int32 = 16,
        maxEpochs int32 = 20,
        patience int32 = 3,
        batch int32 = 4096,
        lr float64 = 1e-3,
        weightDecay float64 = 0.01,
        warmStart BilinearHead? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    )(BilinearHead, JsonObject) {
        return FitWithFeatures(
            records,
            labels,
            optionVectors,
            weights,
            seed,
            rank,
            maxEpochs,
            patience,
            batch,
            lr,
            weightDecay,
            warmStart,
            cancellationToken,
            false
        )
    }

    internal func FitWithFeatures(
        records OutcomeRecords,
        labels[]int32,
        optionVectors[][]float32,
        weights[]?float64,
        seed int64,
        rank int32,
        maxEpochs int32,
        patience int32,
        batch int32,
        lr float64,
        weightDecay float64,
        warmStart BilinearHead?,
        cancellationToken CancellationToken,
        allowZeroStates bool
    )(BilinearHead, JsonObject) {
        using let operation = OperationScope.Enter(cancellationToken)
        ValidateTraining(
            records,
            labels,
            optionVectors,
            weights,
            rank,
            batch,
            patience,
            lr,
            weightDecay,
            allowZeroStates
        )
        if let initial = warmStart {
            if initial.StateDimensions != records.X[0].Length || initial.OptionDimensions != optionVectors[0].Length {
                throw ContractError("outcome_request", "Warm-start dimensions must match training states and options")
            }
        }
        let slices = List[List[int32]]()
        for _ in 0 ... 3 {
            slices.Add(List[int32]())
        }
        for i in 0 ... records.Slice.Length {
            OperationScope.Check()
            let bucket = slices[records.Slice[i]]
            bucket.Add(i)
        }
        if maxEpochs < 1 || slices[0].Count == 0 || slices[1].Count == 0 || slices[2].Count == 0 {
            throw ContractError(
                "outcome_request",
                "Outcome fitting needs at least one epoch and nonempty train, early-stop and report slices"
            )
        }
        let watch = Stopwatch.StartNew()
        let head = if let w = warmStart {
            w.Clone()
        } else {
            BilinearHead(records.X[0].Length, optionVectors[0].Length, rank, seed)
        }
        let parameters = [3][]float64
        parameters[0] = head.Left
        parameters[1] = head.Right
        parameters[2] = head.Bias
        let optimizer = AdamW(parameters, lr, weightDecay)
        let rng = Rng(seed + 1)
        var best = Double.PositiveInfinity
        var bestState BilinearHead? = nil
        var since = 0
        var epochs = 0
        let history = JsonArray()
        for epoch in 0 ... maxEpochs {
            OperationScope.Check()
            let order = slices[0].ToArray()
            rng.Shuffle[int32](order)
            var begin = 0
            while begin < order.Length {
                OperationScope.Check()
                let count = Math.Min(batch, order.Length - begin)
                let rows = [count]int32
                Array.Copy(order, begin, rows, 0, count)
                let grads = Gradients(head, records.X, labels, optionVectors, weights, rows)
                optimizer.Step(parameters, grads)
                begin += count
            }
            let early = MeanLoss(head, records.X, labels, optionVectors, weights, slices[1].ToArray())
            if !Double.IsFinite(early) {
                throw ContractError("outcome_training", "Outcome training produced a non-finite early-stop loss", 422)
            }
            Js.Add(history, JsonValue.Create(early))
            epochs = epoch + 1
            if early < best - 1e-6 {
                best = early
                since = 0
                bestState = head.Clone()
            } else {
                since += 1
                if since >= patience {
                    break
                }
            }
        }
        guard let fitted = bestState else {
            throw ContractError("outcome_training", "Outcome training produced no finite model", 422)
        }
        let losses = JsonObject()
        let names = []string{"train", "early_stop", "report"}
        for s in 0 ... 3 {
            losses[names[s]] = MeanLoss(fitted, records.X, labels, optionVectors, weights, slices[s].ToArray())
        }
        let projected = fitted.OptionProjections(optionVectors)
        var agreeLabel = 0
        var agreeAction = 0
        for i in slices[2] {
            let guess = Prob.ArgMax(fitted.Scores(records.X[i], projected))
            if guess == labels[i] {
                agreeLabel += 1
            }
            if guess == records.Action[i] {
                agreeAction += 1
            }
        }
        losses["report_agreement_with_labels"] = float64(agreeLabel) / float64(Math.Max(1, slices[2].Count))
        losses["report_agreement_with_stored_option"] = float64(agreeAction) / float64(Math.Max(1, slices[2].Count))
        let report = JsonObject()
        report["parameters"] = fitted.Parameters
        report["rank"] = fitted.Rank
        report["epochs"] = epochs
        report["early_stop_history"] = history
        report["losses"] = losses
        report["weighted"] = weights != nil
        report["warm_start"] = warmStart != nil
        let rec = JsonObject()
        rec["total"] = records.X.Length
        rec["train"] = slices[0].Count
        rec["early_stop"] = slices[1].Count
        rec["report"] = slices[2].Count
        report["records"] = rec
        let hp = JsonObject()
        hp["max_epochs"] = maxEpochs
        hp["patience"] = patience
        hp["batch"] = batch
        hp["lr"] = lr
        hp["weight_decay"] = weightDecay
        report["hyperparameters"] = hp
        report["seconds"] = watch.Elapsed.TotalSeconds
        return (fitted, report)
    }

    private func ValidateTraining(
        records OutcomeRecords,
        labels[]int32,
        optionVectors[][]float32,
        weights[]?float64,
        rank int32,
        batch int32,
        patience int32,
        lr float64,
        weightDecay float64,
        allowZeroStates bool
    ) {
        if records.X.Length == 0 ||
            labels.Length != records.X.Length ||
            records.Action.Length != labels.Length ||
            records.Outcome.Length != labels.Length ||
            records.Slice.Length != labels.Length ||
            optionVectors.Length == 0 ||
            rank < 1 ||
            rank > 256 ||
            batch < 1 ||
            patience < 1 ||
            !Double.IsFinite(lr) || lr <= 0 || !Double.IsFinite(weightDecay) || weightDecay < 0 {
            throw ContractError("outcome_request", "Invalid outcome training dimensions or optimizer settings")
        }
        let validStates = if allowZeroStates {
            VectorMath.CheckFeatureRows(records.X, records.X[0].Length)
        } else {
            VectorMath.CheckRows(records.X, records.X[0].Length)
        }
        if !validStates || !VectorMath.CheckRows(optionVectors, optionVectors[0].Length) {
            throw ContractError("outcome_request", "Outcome training requires consistent finite vectors")
        }
        if let w = weights {
            if w.Length != labels.Length {
                throw ContractError("outcome_request", "Provide one finite nonnegative weight per example")
            }
        }
        for i in 0 ... labels.Length {
            OperationScope.Check()
            if labels[i] < 0 ||
                labels[i] >= optionVectors.Length ||
                records.Action[i] < 0 ||
                records.Action[i] >= optionVectors.Length ||
                records.Slice[i] < 0 ||
                records.Slice[i] > 2 ||
                !Double.IsFinite(records.Outcome[i]) {
                throw ContractError("outcome_request", "Invalid training labels, outcomes or split slices")
            }
            if let w = weights {
                if !Double.IsFinite(w[i]) || w[i] < 0 {
                    throw ContractError("outcome_request", "Provide one finite nonnegative weight per example")
                }
            }
        }
    }

    // Weighted mean cross-entropy over `rows` (Σ w·CE / Σ w; unit weights without `weights`).
    public func MeanLoss(
        head BilinearHead,
        x[][]float32,
        labels[]int32,
        optionVectors[][]float32,
        weights[]?float64,
        rows[]int32
    ) float64 {
        let v = head.OptionProjections(optionVectors)
        var total = 0.0
        var count = 0.0
        for i in rows {
            OperationScope.Check()
            let w = if let ws = weights {
                ws[i]
            } else {
                1.0
            }
            total += w * Prob.CrossEntropy(head.Scores(x[i], v), labels[i])
            count += w
        }
        return total / Math.Max(count, 1e-9)
    }

    private func Gradients(
        head BilinearHead,
        x[][]float32,
        labels[]int32,
        optionVectors[][]float32,
        weights[]?float64,
        rows[]int32
    )[][]float64 {
        let rank = head.Rank
        let ds = head.StateDimensions
        let dopt = head.OptionDimensions
        let k = optionVectors.Length
        let v = head.OptionProjections(optionVectors)
        let gLeft = [head.Left.Length]float64
        let gRight = [head.Right.Length]float64
        let gBias = [1]float64
        let gV = [k][]float64
        for o in 0 ... k {
            gV[o] = [rank]float64
        }
        var norm = 0.0
        for i in rows {
            OperationScope.Check()
            norm += if let ws = weights {
                ws[i]
            } else {
                1.0
            }
        }
        norm = Math.Max(norm, 1e-9)
        let u = [rank]float64
        let s = [k]float64
        let p = [k]float64
        let gU = [rank]float64
        for i in rows {
            OperationScope.Check()
            let w = if let ws = weights {
                ws[i]
            } else {
                1.0
            }
            head.ProjectInto(head.Left, ds, x[i], u)
            if i == rows[0] {
                OperationProbe.Reach("outcome")
            }
            for o in 0 ... k {
                s[o] = VectorMath.Dot64(u, v[o]) + head.Bias[0]
            }
            Prob.SoftmaxInto(s, 1.0, p)
            p[labels[i]] -= 1.0
            Array.Clear(gU, 0, rank)
            for o in 0 ... k {
                let d = p[o] * w / norm
                gBias[0] += d
                for r in 0 ... rank {
                    gU[r] += d * v[o][r]
                    gV[o][r] += d * u[r]
                }
            }
            for r in 0 ... rank {
                let gr = gU[r]
                if gr != 0 {
                    let row = r * ds
                    for j in 0 ... ds {
                        gLeft[row + j] += gr * float64(x[i][j])
                    }
                }
            }
        }
        for o in 0 ... k {
            for r in 0 ... rank {
                let gr = gV[o][r]
                if gr != 0 {
                    let row = r * dopt
                    for j in 0 ... dopt {
                        gRight[row + j] += gr * float64(optionVectors[o][j])
                    }
                }
            }
        }
        let grads = [3][]float64
        grads[0] = gLeft
        grads[1] = gRight
        grads[2] = gBias
        return grads
    }
}
