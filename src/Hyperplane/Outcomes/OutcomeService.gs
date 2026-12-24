package Hyperplane

import System
import System.Collections.Concurrent
import System.Collections.Generic
import System.Diagnostics
import System.Text.Json
import System.Text.Json.Nodes
import System.Threading

// Answers `nearest_outcome` questions by comparing option outcomes among a state's nearest stored cases, and
// compiles stores into small heads (Venn `OutcomeService`). Errors are ContractError("outcome_request", ...).
public class OutcomeService {
    private let stores ConcurrentDictionary[string, IOutcomeStore] = ConcurrentDictionary[string, IOutcomeStore]()
    private let families ConcurrentDictionary[string, OutcomeHeadFamily] = ConcurrentDictionary[
        string,
        OutcomeHeadFamily
    ]()
    private let rngGate Object = Object()
    private let defaultRng Rng

    public init(seed int64? = nil) {
        defaultRng = Rng(seed ?? Environment.TickCount64)
    }

    private func Fail(message string) ContractError -> ContractError("outcome_request", message)

    public func RegisterStore(store IOutcomeStore) string {
        if store.ReadAfterWrite.Trim().Length == 0 || store.Distance.Trim().Length == 0 {
            throw Fail("Outcome adapter must declare nonempty read_after_write and distance")
        }
        let handle = Guid.NewGuid().ToString("N")
        stores[handle] = store
        return handle
    }

    public func Store(handle string) IOutcomeStore {
        if stores.TryGetValue(handle, out let s) {
            return s
        }
        throw Fail("Unknown app-owned outcome store")
    }

    public func FindStore(handle string) IOutcomeStore? {
        if stores.TryGetValue(handle, out let s) {
            return s
        }
        return nil
    }

    public func RemoveStore(handle string) bool -> stores.TryRemove(handle, out let _)

    private func RegisteredFamily(name string) OutcomeHeadFamily {
        if families.TryGetValue(name, out let f) {
            return f
        }
        throw Fail("Unknown registered family")
    }

    public func Family(name string) OutcomeHeadFamily -> Snapshot(RegisteredFamily(name))

    public func AddFamily(name string, family OutcomeHeadFamily) {
        if name.Length == 0 {
            throw Fail("Invalid family name")
        }
        families[name] = Snapshot(family)
    }

    private func Snapshot(family OutcomeHeadFamily) OutcomeHeadFamily {
        let vectors = [family.OptionVectors.Length][]float32
        for i in 0 ... vectors.Length {
            vectors[i] = (family.OptionVectors[i].Clone() as []float32)!!
        }
        return OutcomeHeadFamily(
            family.Head.Clone(),
            (family.Options.Clone() as []string)!!,
            vectors,
            family.Tag.Copy(),
            family.Objective,
            family.Goal,
            family.MemoryQuestion.DeepClone().AsObject(),
            family.Report.DeepClone().AsObject()
        )
    }

    public func SaveFamily(name string, directory string) string {
        let f = RegisteredFamily(name)
        f.Save(directory)
        return f.Sha256
    }

    public func LoadFamily(name string, directory string) string {
        let f = OutcomeHeadFamily.Load(directory)
        AddFamily(name, f)
        return f.Sha256
    }

    public func HeadValues(name string, vectors[][]float32)[][]float64 -> RegisteredFamily(name).Predict(vectors)

    // Compiles the store `fromStore` into a bilinear head. `objective` is "bc" (imitate the store's greedy answer)
    // or "awr" (imitate the stored option with advantage weights). Option vectors default to one-hot rows.
    public func RegisterFamily(
        name string,
        fromStore string,
        options[]string,
        optionVectors[]?[]float32 = nil,
        objective string = "awr",
        k int32 = 11,
        exactMatch bool = false,
        unsupportedValue float64? = nil,
        goal string = "maximize",
        seed int64 = 0,
        warmStart string? = nil,
        rank int32 = 16,
        maxEpochs int32 = 20,
        patience int32 = 3,
        batch int32 = 4096,
        lr float64 = 1e-3,
        weightDecay float64 = 0.01,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        let watch = Stopwatch.StartNew()
        let store = Store(fromStore)
        ValidateOptions(options)
        if name.Length == 0 ||
            (objective != "bc" && objective != "awr") ||
            k < 1 ||
            k > 1024 ||
            (goal != "maximize" && goal != "minimize") ||
            rank < 1 ||
            rank > 256 {
            throw Fail("Invalid family name, options, objective, k, exact_match, goal or rank")
        }
        if let u = unsupportedValue {
            if !Double.IsFinite(u) {
                throw Fail("Unsupported utility prior must be finite")
            }
        }
        var vectors[][]float32
        if let ov = optionVectors {
            vectors = ov
        } else {
            vectors = [options.Length][]float32
            for i in 0 ... options.Length {
                vectors[i] = [options.Length]float32
                vectors[i][i] = 1
            }
        }
        if vectors.Length != options.Length || vectors.Length == 0 || !VectorMath.CheckRows(
            vectors,
            vectors[0].Length
        ) {
            throw Fail("Provide one finite option vector per option")
        }
        for v in vectors {
            if !VectorMath.IsFinite(v) {
                throw Fail("Provide one finite option vector per option")
            }
        }
        var warm BilinearHead? = nil
        if let ws = warmStart {
            let previous = families.GetValueOrDefault(ws)
            if previous == nil {
                throw Fail("warm_start must name a registered family with the same options, option vectors and rank")
            }
            if previous.Tag.Representation == "features" || store.Tag.Representation == "features" {
                try {
                    previous.Tag.Check(store.Tag)
                } catch (e ContractError) {
                    throw Fail("warm_start must use the same features tag")
                }
            }
            if !SameStrings(previous.Options, options) ||
                previous.OptionVectors.Length != vectors.Length ||
                previous.OptionVectors[0].Length != vectors[0].Length ||
                previous.Head.Rank != rank ||
                previous.Head.StateDimensions != store.Tag.Dimensions ||
                !SameOptionVectors(previous.OptionVectors, vectors) {
                throw Fail("warm_start must name a registered family with the same options, option vectors and rank")
            }
            warm = previous.Head
        }
        let records = OutcomeHeads.RecordsFromStore(store, options, seed)
        if records.X[0].Length != store.Tag.Dimensions {
            throw Fail("Exported cases do not match the store's representation tag")
        }
        let policy = OutcomeHeads.ComputeMemoryPolicy(store, records.X, options, k, exactMatch, unsupportedValue, goal)
        let labelsSeconds = watch.Elapsed.TotalSeconds
        var labels = policy.Greedy
        var weights[]?float64 = nil
        var tau float64? = nil
        if objective == "awr" {
            labels = records.Action
            let (w, t) = OutcomeHeads.AdvantageWeights(records.Outcome, policy.Baseline, records.Slice, goal)
            weights = w
            tau = t
        }
        let (head, report) = OutcomeHeads.FitWithFeatures(
            records,
            labels,
            vectors,
            weights,
            seed,
            rank,
            maxEpochs,
            patience,
            batch,
            lr,
            weightDecay,
            warm,
            OperationScope.Token,
            store.Tag.Representation == "features"
        )
        var agree = 0
        let counts = [options.Length]int32
        for i in 0 ... policy.Greedy.Length {
            if (i & 255) == 0 {
                OperationScope.Check()
            }
            if policy.Greedy[i] == records.Action[i] {
                agree += 1
            }
            counts[policy.Greedy[i]] += 1
        }
        let labelInfo = JsonObject()
        labelInfo["objective"] = objective
        labelInfo["seconds"] = labelsSeconds
        labelInfo["tau"] = if let t = tau {
            JsonValue.Create(t)
        } else {
            nil
        }
        labelInfo["store_greedy_agreement_with_stored_option"] = float64(agree) / float64(policy.Greedy.Length)
        let countsObj = JsonObject()
        for i in 0 ... options.Length {
            countsObj[options[i]] = counts[i]
        }
        labelInfo["store_greedy_counts"] = countsObj
        report["labels"] = labelInfo
        let memory = JsonObject()
        memory["k"] = k
        memory["exact_match"] = exactMatch
        memory["unsupported_value"] = if let u = unsupportedValue {
            JsonValue.Create(u)
        } else {
            nil
        }
        let family = OutcomeHeadFamily(head, options, vectors, store.Tag, objective, goal, memory, report)
        OperationScope.Check()
        AddFamily(name, family)
        let summary = JsonObject()
        summary["name"] = name
        summary["sha256"] = family.Sha256
        summary["objective"] = objective
        summary["parameters"] = head.Parameters
        summary["cases"] = records.X.Length
        summary["seconds"] = watch.Elapsed.TotalSeconds
        summary["report"] = report.DeepClone()
        return summary
    }

    private func SameStrings(a[]string, b[]string) bool {
        if a.Length != b.Length {
            return false
        }
        for i in 0 ... a.Length {
            if a[i] != b[i] {
                return false
            }
        }
        return true
    }

    private func SameOptionVectors(a[][]float32, b[][]float32) bool {
        if a.Length != b.Length {
            return false
        }
        for i in 0 ... a.Length {
            if a[i].Length != b[i].Length {
                return false
            }
            for j in 0 ... a[i].Length {
                if a[i][j] != b[i][j] {
                    return false
                }
            }
        }
        return true
    }

    private func ValidateOptions(options[]string) {
        if options.Length < 1 || options.Length > 256 {
            throw Fail("Invalid options, k, min_support or goal")
        }
        let seen = HashSet[string]()
        for o in options {
            if o.Length == 0 || o == "none" || !seen.Add(o) {
                throw Fail("Invalid options, k, min_support or goal")
            }
        }
    }

    private func StringList(node JsonNode?)[]?string {
        guard let a = Js.Arr(node) else {
            return nil
        }
        let r = [a.Count]string
        for i in 0 ... a.Count {
            guard let s = Js.Str(a[i]) else {
                return nil
            }
            r[i] = s
        }
        return r
    }

    // Answers 1..32 named nearest_outcome questions for 1..128 tagged states (`[{vector, tag}]`).
    // `epsilon` gives one exploration probability per state (default 0).
    public func DecideBatch(
        states JsonNode?,
        questions JsonNode?,
        epsilon[]?float64 = nil,
        rng Rng? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        guard let qs = Js.Obj(questions) else {
            throw Fail("Provide 1..32 named nearest_outcome questions")
        }
        if qs.Count < 1 || qs.Count > 32 {
            throw Fail("Provide 1..32 named nearest_outcome questions")
        }
        guard let list = Js.Arr(states) else {
            throw Fail("Provide 1..128 tagged states")
        }
        if list.Count < 1 || list.Count > 128 {
            throw Fail("Provide 1..128 tagged states")
        }
        var tag VectorTag
        let values = [list.Count][]float32
        try {
            guard let first = Js.Obj(list[0]) else {
                throw Fail("Every vector needs its complete representation tag")
            }
            tag = VectorTag.Parse(Js.Get(first, "tag"))
            for i in 0 ... list.Count {
                guard let s = Js.Obj(list[i]) else {
                    throw Fail("Every vector needs its complete representation tag")
                }
                tag.Check(VectorTag.Parse(Js.Get(s, "tag")))
                guard let v = Js.Vector(Js.Get(s, "vector")) else {
                    throw Fail("Invalid vectors for the representation tag")
                }
                values[i] = v
            }
        } catch (e ContractError) when e.Code != "outcome_request" {
            throw Fail(e.Message)
        }
        for v in values {
            OperationScope.Check()
            if v.Length != tag.Dimensions || !VectorMath.IsFinite(v) ||
                (tag.Representation != "features" && VectorMath.Norm(v) <= 1e-12) {
                throw Fail("Invalid vectors for the representation tag")
            }
        }
        let eps = epsilon ?? [values.Length]float64
        if eps.Length != values.Length {
            throw Fail("Provide one exploration probability in [0,1] per state")
        }
        for e in eps {
            if !Double.IsFinite(e) || !(e >= 0 && e <= 1) {
                throw Fail("Provide one exploration probability in [0,1] per state")
            }
        }
        let results = [values.Length]JsonObject
        for i in 0 ... values.Length {
            OperationScope.Check()
            let r = JsonObject()
            r["answers"] = JsonObject()
            r["vector"] = Js.FromVector(values[i])
            r["vector_tag"] = tag.ToJson()
            results[i] = r
        }
        for kv in qs {
            OperationScope.Check()
            let name = kv.Key
            guard let question = Js.Obj(kv.Value) else {
                throw Fail("Use named nearest_outcome questions")
            }
            if name.Length == 0 || Js.Str(Js.Get(question, "type")) != "nearest_outcome" {
                throw Fail("Use named nearest_outcome questions")
            }
            if !Js.IsNull(Js.Get(question, "family")) {
                AnswerFromFamily(name, question, values, tag, results, rng, eps)
                continue
            }
            AnswerFromStore(name, question, values, tag, results, rng, eps)
        }
        let output = JsonObject()
        let arr = JsonArray()
        for r in results {
            Js.Add(arr, r)
        }
        output["results"] = arr
        output["vector_tag"] = tag.ToJson()
        return output
    }

    private func Random(rng Rng?) float64 {
        if let r = rng {
            return r.NextDouble()
        }
        lock rngGate {
            return defaultRng.NextDouble()
        }
    }

    private func RandomInt(rng Rng?, n int32) int32 {
        if let r = rng {
            return r.NextInt(n)
        }
        lock rngGate {
            return defaultRng.NextInt(n)
        }
    }

    private func IntOr(question JsonObject, key string, fallback int32) int32? {
        let node = Js.Get(question, key)
        if node == nil {
            return fallback
        }
        return Js.Int(node)
    }

    private func AnswerFromStore(
        name string,
        question JsonObject,
        values[][]float32,
        tag VectorTag,
        results[]JsonObject,
        rng Rng?,
        eps[]float64
    ) {
        let handle = Js.Str(Js.Get(question, "store"))
        let store = stores.GetValueOrDefault(handle ?? "")
        if store == nil {
            throw Fail("Unknown app-owned outcome store")
        }
        try {
            tag.Check(store.Tag)
        } catch (e ContractError) {
            throw Fail(e.Message)
        }
        let options = StringList(Js.Get(question, "options"))
        let k = IntOr(question, "k", 11)
        let minimum = IntOr(question, "min_support", 1)
        let goalNode = Js.Get(question, "goal")
        let goal = if goalNode == nil {
            "maximize"
        } else {
            Js.Str(goalNode) ?? ""
        }
        if options == nil ||
            k == nil ||
            minimum == nil ||
            k < 1 ||
            k > 1024 ||
            minimum < 1 ||
            minimum > k ||
            (goal != "maximize" && goal != "minimize") {
            throw Fail("Invalid options, k, min_support or goal")
        }
        ValidateOptions(options)
        let opts = options
        let kk = k
        let min = minimum
        let filtersNode = Js.Get(question, "filters")
        var filters JsonObject? = nil
        if filtersNode != nil {
            guard let f = Js.Obj(filtersNode) else {
                throw Fail("Filters must be finite scalar equality predicates")
            }
            if f.Count > 32 {
                throw Fail("Filters must be finite scalar equality predicates")
            }
            for fv in f {
                let kind = Js.Kind(fv.Value)
                if fv.Key.Length == 0 || kind == JsonValueKind.Object || kind == JsonValueKind.Array {
                    throw Fail("Filters must be finite scalar equality predicates")
                }
                if let number = Js.Num(fv.Value) {
                    if !Double.IsFinite(number) {
                        throw Fail("Filters must be finite scalar equality predicates")
                    }
                }
            }
            filters = f
        }
        let exactNode = Js.Get(question, "exact_match")
        let exact = if exactNode == nil {
            false
        } else {
            Js.Bool(exactNode) ?? throw Fail("exact_match must be boolean")
        }
        let priorNode = Js.Get(question, "unsupported_value")
        var prior float64? = nil
        if !Js.IsNull(priorNode) {
            guard let p = Js.Num(priorNode) else {
                throw Fail("Unsupported utility prior must be finite")
            }
            if !Double.IsFinite(p) {
                throw Fail("Unsupported utility prior must be finite")
            }
            prior = p
        }
        let neighbors = store.SearchWithCancellation(values, opts, kk, filters, exact, OperationScope.Token)
        for option in opts {
            let rows[]?[]Evidence = neighbors.GetValueOrDefault(option)
            if rows == nil || rows.Length != values.Length {
                throw Fail("Outcome adapter returned incomplete rows")
            }
        }
        let sign = if goal == "maximize" {
            1.0
        } else {
            -1.0
        }
        for row in 0 ... values.Length {
            OperationScope.Check()
            let stats = JsonObject()
            let means = [opts.Length]float64?
            let supported = [opts.Length]bool
            let utilities = [opts.Length]float64?
            for oi in 0 ... opts.Length {
                OperationScope.Check()
                let evidence = neighbors[opts[oi]][row]
                if evidence.Length > kk {
                    throw Fail("Outcome adapter returned invalid evidence cases")
                }
                let outcomes = [evidence.Length]float64
                let distances = [evidence.Length]float64
                let ids = JsonArray()
                for e in 0 ... evidence.Length {
                    if (e & 255) == 0 {
                        OperationScope.Check()
                    }
                    outcomes[e] = evidence[e].Outcome
                    distances[e] = evidence[e].Distance
                    if !Double.IsFinite(outcomes[e]) || !Double.IsFinite(distances[e]) {
                        throw Fail("Store returned nonfinite evidence")
                    }
                    Js.Add(ids, JsonValue.Create(evidence[e].Id))
                }
                supported[oi] = outcomes.Length >= min
                let s = JsonObject()
                if outcomes.Length > 0 {
                    means[oi] = Prob.Mean(outcomes)
                    s["mean"] = means[oi]!!
                    s["count"] = outcomes.Length
                    s["spread"] = Prob.Std(outcomes)
                    s["mean_distance"] = Prob.Mean(distances)
                } else {
                    s["mean"] = nil
                    s["count"] = 0
                    s["spread"] = nil
                    s["mean_distance"] = nil
                }
                s["evidence_ids"] = ids
                s["supported"] = supported[oi]
                stats[opts[oi]] = s
                utilities[oi] = if supported[oi] {
                    means[oi]
                } else {
                    prior
                }
            }
            var best = Double.NegativeInfinity
            var winner = -1
            for oi in 0 ... opts.Length {
                if supported[oi] && sign * means[oi]!!> best {
                    best = sign * means[oi]!!
                    winner = oi
                }
            }
            let answer = if winner >= 0 {
                opts[winner]
            } else {
                "none"
            }
            var top = Double.NegativeInfinity
            for oi in 0 ... opts.Length {
                if let u = utilities[oi] {
                    top = Math.Max(top, sign * u)
                }
            }
            let greedy = List[int32]()
            for oi in 0 ... opts.Length {
                if Double.IsFinite(top) {
                    if let u = utilities[oi] {
                        if sign * u == top {
                            greedy.Add(oi)
                        }
                    }
                } else {
                    greedy.Add(oi)
                }
            }
            let explore = Random(rng) < eps[row]
            let action = if explore {
                RandomInt(rng, opts.Length)
            } else {
                greedy[RandomInt(rng, greedy.Count)]
            }
            let a = JsonObject()
            a["answer"] = answer
            a["action"] = opts[action]
            a["options"] = stats
            a["action_probability"] = eps[row] / float64(opts.Length) +
                (
                if greedy.Contains(action) {
                    (1.0 - eps[row]) / float64(greedy.Count)
                } else {
                    0.0
                }
            )
            a["probabilities"] = nil
            a["confidence"] = nil
            a["calibrated"] = false
            a["goal"] = goal
            a["exploratory"] = explore || !supported[action]
            a["read_after_write"] = store.ReadAfterWrite
            a["distance"] = store.Distance
            results[row]["answers"]!!.AsObject()[name] = a
        }
    }

    private func AnswerFromFamily(
        name string,
        question JsonObject,
        values[][]float32,
        tag VectorTag,
        results[]JsonObject,
        rng Rng?,
        eps[]float64
    ) {
        let familyName = Js.Str(Js.Get(question, "family")) ?? ""
        let family = families.GetValueOrDefault(familyName)
        if family == nil {
            throw Fail("Unknown registered family")
        }
        try {
            tag.Check(family.Tag)
        } catch (e ContractError) {
            throw Fail(e.Message)
        }
        let optionsNode = Js.Get(question, "options")
        if optionsNode != nil {
            let opts = StringList(optionsNode)
            if opts == nil || !SameStrings(opts, family.Options) {
                throw Fail("Family options must match the registered options")
            }
        }
        let goalNode = Js.Get(question, "goal")
        if goalNode != nil && Js.Str(goalNode) != family.Goal {
            throw Fail("A family answers under the goal it was registered with")
        }
        let scores = family.Predict(values)
        let options = family.Options
        for row in 0 ... values.Length {
            OperationScope.Check()
            let preference = scores[row]
            if preference.Length != options.Length || !VectorMath.IsFinite64(preference) {
                throw Fail("Outcome head produced nonfinite scores")
            }
            let best = Prob.ArgMax(preference)
            let greedy = List[int32]()
            for i in 0 ... preference.Length {
                if preference[i] == preference[best] {
                    greedy.Add(i)
                }
            }
            let explore = Random(rng) < eps[row]
            let action = if explore {
                RandomInt(rng, options.Length)
            } else {
                greedy[RandomInt(rng, greedy.Count)]
            }
            let a = JsonObject()
            a["answer"] = options[best]
            a["action"] = options[action]
            a["options"] = nil
            a["action_probability"] = eps[row] / float64(options.Length) +
                (
                if greedy.Contains(action) {
                    (1.0 - eps[row]) / float64(greedy.Count)
                } else {
                    0.0
                }
            )
            a["family"] = familyName
            a["objective"] = family.Objective
            a["head"] = Js.FromVector64(preference)
            a["probabilities"] = nil
            a["confidence"] = nil
            a["calibrated"] = false
            a["goal"] = family.Goal
            a["exploratory"] = explore
            a["read_after_write"] = nil
            a["distance"] = nil
            results[row]["answers"]!!.AsObject()[name] = a
        }
    }
}
