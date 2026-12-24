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
    // ---- Decide --------------------------------------------------------------------------------------------

    public func DecideBatch(
        states JsonNode?,
        questions JsonNode?,
        epsilon[]?float64 = nil,
        rng Rng? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        return Outcomes.DecideBatch(states, questions, epsilon, rng, OperationScope.Token)
    }

    // Answers the named questions in `request` about its `state`.
    public func Decide(request JsonNode?, cancellationToken CancellationToken = default(CancellationToken)) JsonObject {
        return DecideCore(request, nil, cancellationToken)
    }

    // Answers a registered question named "q" using an untagged numeric state.
    public func Decide(
        state[]?float32,
        questionRef string,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        guard let vector = state else {
            throw ContractError("invalid_vector", "Expected finite $Dimensions-dimensional vectors")
        }
        CheckVectorInput(vector)
        let question = JsonObject()
        question["question_ref"] = questionRef
        let named = JsonObject()
        named["q"] = question
        let request = JsonObject()
        request["questions"] = named
        return DecideCore(request, vector.ToArray(), OperationScope.Token)
    }

    // Bound retained JSON by both node count and string/key length, without serializing caller data.
    private func Cacheable(root JsonNode?) bool {
        let pending = List[JsonNode?]{root}
        let depths = List[int32]{0}
        var count = 0
        var characters = 0
        while pending.Count > 0 {
            OperationScope.Check()
            let last = pending.Count - 1
            let node = pending[last]
            let depth = depths[last]
            pending.RemoveAt(last)
            depths.RemoveAt(last)
            count += 1
            if count > 32768 || depth > 64 {
                return false
            }
            if let obj = Js.Obj(node) {
                for kv in obj {
                    characters += kv.Key.Length
                    pending.Add(kv.Value)
                    depths.Add(depth + 1)
                    if pending.Count + count > 32768 || characters > InlineCharacterCapacity {
                        return false
                    }
                }
            } else if let array = Js.Arr(node) {
                if array.Count + pending.Count + count > 32768 {
                    return false
                }
                for item in array {
                    pending.Add(item)
                    depths.Add(depth + 1)
                }
            } else if Js.Kind(node) == JsonValueKind.String {
                characters += Js.Str(node)!!.Length
            } else if Js.Kind(node) == JsonValueKind.Number {
                if node!!.AsValue().TryGetValue[JsonElement](out let number) {
                    characters += number.GetRawText().Length
                }
            }
            if characters > InlineCharacterCapacity {
                return false
            }
        }
        return true
    }

    private func FindInlinePlan(plans[]InlinePlan, input JsonObject, family string?) InlinePlan? {
        for item in plans {
            OperationScope.Check()
            if item.RequestFamily == family && SameContent(item.Input, input) {
                return item
            }
        }
        return nil
    }

    // Publish immutable snapshots; comparisons and retries never hold the prepared-scorer gate.
    private func PublishInlinePlan(snapshot DecisionRegistry, plan InlinePlan) {
        while true {
            OperationScope.Check()
            let plans = Volatile.Read(in snapshot.InlinePlans)
            if FindInlinePlan(plans, plan.Input, plan.RequestFamily) != nil {
                return
            }
            let retained = Math.Min(plans.Length, 3)
            let next = [retained + 1]InlinePlan
            Array.Copy(plans, plans.Length - retained, next, 0, retained)
            next[retained] = plan
            OperationProbe.Reach("inline-plan-publish")
            OperationScope.Check()
            let previous = Interlocked.CompareExchange(ref snapshot.InlinePlans, next, plans)
            if Object.ReferenceEquals(previous, plans) {
                return
            }
        }
    }

    // Single-pass structural equality preserving signed-zero distinctions, exact numeric values,
    // and JsonObject PropertyNameCaseInsensitive semantics without allocating traversal buffers.
    private func SameContent(a JsonNode?, b JsonNode?) bool {
        OperationProbe.Reach("inline-plan-compare")
        OperationScope.Check()
        var visited = 0
        return SameContentNode(a, b, 0, ref visited)
    }

    private func SameContentNode(a JsonNode?, b JsonNode?, depth int32, ref visited int32) bool {
        visited += 1
        if (visited & 127) == 0 {
            OperationScope.Check()
        }
        if a == nil || b == nil {
            return a == nil && b == nil
        }
        if depth > 512 {
            return false
        }
        let kindA = a.GetValueKind()
        if kindA != b.GetValueKind() {
            return false
        }
        switch kindA {
            case JsonValueKind.True {
                return true
            }
            case JsonValueKind.False {
                return true
            }
            case JsonValueKind.Null {
                return true
            }
            case JsonValueKind.String {
                let sa = Js.Str(a)
                let sb = Js.Str(b)
                return sa != nil && sb != nil && String.Equals(sa, sb, StringComparison.Ordinal)
            }
            case JsonValueKind.Number {
                return SameNumber(a.AsValue(), b.AsValue())
            }
            case JsonValueKind.Array {
                let arrA = a.AsArray()
                let arrB = b.AsArray()
                let count = arrA.Count
                if count != arrB.Count {
                    return false
                }
                for j in 0 ... count {
                    let itemA = arrA[j]
                    let itemB = arrB[j]
                    if let va = itemA as JsonValue, let vb = itemB as JsonValue {
                        // Only fast-path typed CLR float32/float64 JsonValues; JsonElement-backed values
                        // coerce via TryGetSingle/TryGetDouble and could round distinct parsed numbers.
                        if !va.TryGetValue[JsonElement](out let ea) && !vb.TryGetValue[JsonElement](out let eb) {
                            visited += 1
                            if (visited & 127) == 0 {
                                OperationScope.Check()
                            }
                            if va.TryGetValue[float32](out let fa) && vb.TryGetValue[float32](out let fb) {
                                if Single.IsFinite(fa) && Single.IsFinite(fb) {
                                    if BitConverter.SingleToInt32Bits(fa) != BitConverter.SingleToInt32Bits(fb) {
                                        return false
                                    }
                                    continue
                                }
                            } else if va.TryGetValue[float64](out let da) && vb.TryGetValue[float64](out let db) {
                                if Double.IsFinite(da) && Double.IsFinite(db) {
                                    if BitConverter.DoubleToInt64Bits(da) != BitConverter.DoubleToInt64Bits(db) {
                                        return false
                                    }
                                    continue
                                }
                            }
                        }
                    }
                    if !SameContentNode(itemA, itemB, depth + 1, ref visited) {
                        return false
                    }
                }
                return true
            }
            case JsonValueKind.Object {
                let objA = a.AsObject()
                let objB = b.AsObject()
                if objA.Count != objB.Count {
                    return false
                }
                let ciA = objA.Options?.PropertyNameCaseInsensitive ?? false
                let ciB = objB.Options?.PropertyNameCaseInsensitive ?? false
                if ciA != ciB {
                    return false
                }
                let exactKeys = if ciA {
                    HashSet[string](objB.Select(kv -> kv.Key), StringComparer.Ordinal)
                } else {
                    nil
                }
                for kv in objA {
                    if !objB.TryGetPropertyValue(kv.Key, out let otherVal) ||
                        (exactKeys != nil && !exactKeys.Contains(kv.Key)) {
                        return false
                    }
                    if !SameContentNode(kv.Value, otherVal, depth + 1, ref visited) {
                        return false
                    }
                }
                return true
            }
            default {
                return JsonNode.DeepEquals(a, b)
            }
        }
    }

    private func SameNumber(va JsonValue, vb JsonValue) bool {
        if !va.TryGetValue[JsonElement](out let ea) && !vb.TryGetValue[JsonElement](out let eb) {
            if va.TryGetValue[float32](out let fa) && vb.TryGetValue[float32](out let fb) {
                if Single.IsFinite(fa) && Single.IsFinite(fb) {
                    return BitConverter.SingleToInt32Bits(fa) == BitConverter.SingleToInt32Bits(fb)
                }
            }
            if va.TryGetValue[float64](out let da) && vb.TryGetValue[float64](out let db) {
                if Double.IsFinite(da) && Double.IsFinite(db) {
                    return BitConverter.DoubleToInt64Bits(da) == BitConverter.DoubleToInt64Bits(db)
                }
            }
            if va.TryGetValue[int32](out let ia) && vb.TryGetValue[int32](out let ib) {
                return ia == ib
            }
            if va.TryGetValue[int64](out let la) && vb.TryGetValue[int64](out let lb) {
                return la == lb
            }
        }
        try {
            if !JsonNode.DeepEquals(va, vb) {
                return false
            }
            let na = Js.Num(va)
            let nb = Js.Num(vb)
            if na == nil || nb == nil {
                return false
            }
            return BitConverter.DoubleToInt64Bits(na) == BitConverter.DoubleToInt64Bits(nb)
        } catch (Exception) {
            return false
        }
    }

    private func CheckExclusiveStateKeys(o JsonObject) {
        var kinds = 0
        if o.ContainsKey("text") {
            kinds += 1
        }
        if o.ContainsKey("texts") {
            kinds += 1
        }
        if o.ContainsKey("vector") {
            kinds += 1
        }
        if o.ContainsKey("vectors") {
            kinds += 1
        }
        if o.ContainsKey("index_ref") {
            kinds += 1
        }
        if kinds > 1 {
            throw ContractError("state_shape", "Provide one kind of state")
        }
    }

    private func DecideCore(request JsonNode?, typedState[]?float32, cancellationToken CancellationToken) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        let snapshot = Registry()
        guard let body = Js.Obj(request) else {
            throw ContractError("request_shape", "Provide state and named questions")
        }
        guard let named = Js.Obj(Js.Get(body, "questions")) else {
            throw ContractError("request_shape", "Provide state and named questions")
        }
        if named.Count < 1 || named.Count > 32 {
            throw ContractError("question_limit", "Provide 1..32 questions")
        }
        var revision = Revision
        let model = Js.Get(body, "model")
        if let id = Js.Str(model) {
            if id != ModelId {
                throw ContractError("embedder_revision", "Unknown model; use $ModelId")
            }
        } else if let m = Js.Obj(model) {
            if m.ContainsKey("id") && Js.Str(m["id"]) != ModelId {
                throw ContractError("embedder_revision", "Unsupported reader; re-embed with the pinned profile")
            }
            if m.ContainsKey("revision") {
                revision = Js.Str(m["revision"]) ?? ""
            }
        }
        let state = Js.Get(body, "state")
        let stateObject = Js.Obj(state)
        if let so = stateObject {
            if so.ContainsKey("images") || so.ContainsKey("audios") || so.ContainsKey("image") || so.ContainsKey(
                "audio"
            ) {
                throw ContractError("media_unsupported", "This service embeds text only; send vectors for media")
            }
            CheckExclusiveStateKeys(so)
        }
        for kv in named {
            if let q = Js.Obj(kv.Value) {
                if Js.Str(Js.Get(q, "type")) == "nearest_outcome" {
                    if revision != Revision {
                        throw ContractError("embedder_revision", "Outcome stores require the pinned reader revision")
                    }
                    let states = JsonArray()
                    Js.Add(states, Js.Clone(state))
                    let batch = Outcomes.DecideBatch(states, named)
                    guard let first = Js.Clone(Js.Arr(batch["results"])!![0]) as JsonObject else {
                        throw ContractError("outcome_request", "Outcome service returned no result")
                    }
                    first["model"] = Model()
                    first["index_ref"] = nil
                    return first
                }
            }
        }
        var index IndexEntry? = nil
        if let so = stateObject {
            if so.ContainsKey("index_ref") {
                index = SnapshotIndex(snapshot, Js.Str(so["index_ref"]))
            }
        }
        var texts[]?string = nil
        if index == nil {
            if let s = Js.Str(state) {
                texts = []string{s}
            } else if let so = stateObject {
                if let t = Js.Str(Js.Get(so, "text")) {
                    texts = []string{t}
                } else if let list = Js.Arr(Js.Get(so, "texts")) {
                    if list.Count < 1 || list.Count > 512 {
                        throw ContractError("state_texts", "Provide 1..512 texts")
                    }
                    let parsed = [list.Count]string
                    for i in 0 ... list.Count {
                        guard let item = Js.Str(list[i]) else {
                            throw ContractError("state_texts", "Provide 1..512 texts")
                        }
                        parsed[i] = item
                    }
                    texts = parsed
                }
            }
        }
        let values = if let vector = typedState {
            StateValue([][]float32{vector}, false)
        } else if let ix = index {
            let stateValue = StateValue(ix.Vectors, true)
            stateValue.SetTag(ix.Tag)
            stateValue.InputKind = ix.InputKind
            stateValue
        } else {
            VectorForFeatures(state, revision, 512, OperationScope.Token, nil, true)
        }
        let family = Js.Str(Js.Get(body, "family"))
        let answers = JsonObject()
        let events = if diagnostics != nil {
            List[DecisionDiagnostic]()
        } else {
            nil
        }
        let normalized = Dictionary[string, JsonNode?]()
        let cachedPlans = Dictionary[string, InlinePlan]()
        let candidates = Dictionary[string, JsonObject]()
        let questionReaders = Dictionary[string, ReaderIdentity]()
        for kv in named {
            normalized[kv.Key] = if let q = Js.Obj(kv.Value) {
                var hit InlinePlan? = nil
                var eligible = false
                if Dimensions <= 2048 && (family == nil || family.Length <= InlineCharacterCapacity) {
                    if let reference = Js.Str(Js.Get(q, "question_ref")) {
                        if snapshot.Questions.TryGetValue(reference, out let registered) {
                            if let options = Js.Arr(registered.Definition["options"]) && options.Count <= 16 {
                                eligible = true
                            }
                        }
                    } else if !q.ContainsKey("question_ref") && (Js.Str(Js.Get(q, "type")) ?? "Choice") == "Choice" {
                        if let options = Js.Arr(q["options"]) && options.Count <= 16 {
                            eligible = true
                            for option in options {
                                if let item = Js.Obj(option) {
                                    if item.ContainsKey("label") && Js.Str(item["label"]) == nil {
                                        eligible = false
                                        break
                                    }
                                }
                            }
                        }
                    }
                    if eligible {
                        let plans = Volatile.Read(in snapshot.InlinePlans)
                        hit = FindInlinePlan(plans, q, family)
                    }
                }
                if let found = hit {
                    cachedPlans[kv.Key] = found
                    if let reference = Js.Str(Js.Get(q, "question_ref")) {
                        if snapshot.Questions.TryGetValue(reference, out let registered) {
                            if let identity = registered.ReaderIdentity {
                                questionReaders[kv.Key] = identity
                            }
                        }
                    }
                    found.Question as JsonNode
                } else {
                    let kind = Js.Str(Js.Get(q, "type"))
                    if kind == "PopulationShift" || kind == "SetMembership" {
                        CheckSpaceRows(values.Rows.Length)
                    }
                    let reads = List[bool]()
                    let result = ReadQuestion(q, revision, reads)
                    var reader = if reads.Count > 0 {
                        ActualReaderIdentity()
                    } else {
                        nil
                    }
                    if let handle = Js.Str(Js.Get(q, "question_ref")) {
                        if snapshot.Questions.TryGetValue(handle, out let registered) {
                            reader = registered.ReaderIdentity
                        }
                    }
                    if let identity = reader {
                        questionReaders[kv.Key] = identity
                    }
                    if reads.Count == 0 && eligible && Cacheable(q) && Cacheable(result) {
                        candidates[kv.Key] = q.DeepClone().AsObject()
                    }
                    result
                }
            } else {
                Js.Clone(kv.Value)
            }
        }
        for kv in normalized {
            OperationScope.Check()
            var plan InlinePlan? = nil
            if cachedPlans.TryGetValue(kv.Key, out let cached) {
                if let original = Js.Obj(named[kv.Key]) {
                    if Js.Str(Js.Get(original, "question_ref")) != nil {
                        CheckReferenceOverrides(original, false)
                    }
                }
                plan = cached
            }
            if candidates.TryGetValue(kv.Key, out let input) {
                let (q, kind, threshold, entry, resolved) = PlanQuestion(kv.Value, family, snapshot)
                plan = InlinePlan(input, family, q, kind, threshold, entry, resolved)
            }
            ValidateReaderMatch(named[kv.Key], family, values, index, snapshot)
            let answer = AnswerQuestion(kv.Value, family, values, index, texts, revision, snapshot, events, plan)
            if plan != nil && candidates.ContainsKey(kv.Key) &&
                (plan.Entry == nil || FamilySnapshot.IsBuiltin(plan.Entry)) &&
                Cacheable(plan.Question) {
                PublishInlinePlan(snapshot, plan)
            }
            ApplyTextInformation(answer, values)
            var reader = if values.EmbeddingRows != nil {
                values.ReaderIdentity
            } else {
                index?.ReaderIdentity
            }
            if questionReaders.TryGetValue(kv.Key, out let questionReader) {
                reader = questionReader
            }
            if let identity = reader {
                answer["reader_identity"] = identity.ToJson()
            }
            answers[kv.Key] = answer
        }
        let onDemand = index == nil &&
            (
            Js.Str(state) != nil ||
                (stateObject != nil && (stateObject.ContainsKey("text") || stateObject.ContainsKey("texts")))
        )
        let tag = if let featureTag = values.Tag {
            featureTag
        } else if onDemand {
            TextTag
        } else {
            VectorTag(Profile.Id, Profile.Revision, "untagged", Dimensions)
        }
        let response = JsonObject()
        response["answers"] = answers
        response["vector"] = if onDemand {
            if values.Plural {
                Js.FromMatrix(values.Rows) as JsonNode
            } else {
                Js.FromVector(values.Rows[0]) as JsonNode
            }
        } else {
            nil
        }
        response["vector_tag"] = tag.ToJson()
        response["model"] = Model()
        response["index_ref"] = if let ix = index {
            JsonValue.Create(ix.Handle) as JsonNode
        } else {
            nil
        }
        OperationScope.Check()
        if let pending = events {
            for item in pending {
                Notify(item)
            }
        }
        return response
    }

    private func ApplyTextInformation(answer JsonObject, values StateValue) {
        guard let rows = values.EmbeddingRows else {
            return
        }
        if values.Plural {
            if let resultRows = Js.Arr(answer["rows"]) {
                for i in 0 ... Math.Min(rows.Length, resultRows.Count) {
                    if let row = Js.Obj(resultRows[i]) {
                        ApplyRowInformation(row, rows[i])
                    }
                }
            }
            var any = false
            var known = true
            for row in rows {
                if let info = row.Info, let truncated = info.Truncated {
                    any = any || truncated
                } else {
                    known = false
                }
            }
            if any || known {
                answer["truncated"] = any
            }
        } else if rows.Length == 1 {
            ApplyRowInformation(answer, rows[0])
        }
    }

    private func ApplyRowInformation(answer JsonObject, row EmbeddingRow) {
        if let info = row.Info {
            if let count = info.TokenCount {
                answer["token_count"] = count
            }
            if let truncated = info.Truncated {
                answer["truncated"] = truncated
            }
        }
    }

    private func PlanQuestion(node JsonNode?, requestFamily string?, snapshot DecisionRegistry)(
        JsonObject,
        string,
        float64?,
        IFamily?,
        ResolvedQuestion?
    ) {
        guard let original = Js.Obj(node) else {
            throw ContractError("question_shape", "Each question must be an object")
        }
        var question = original
        if let handle = Js.Str(Js.Get(original, "question_ref")) {
            if !snapshot.Questions.ContainsKey(handle) {
                throw ContractError("question_handle", "Missing or stale question handle", 404)
            }
            CheckReferenceOverrides(original, false)
            question = Merge(snapshot.Questions[handle].Definition, original)
        }
        if !question.ContainsKey("family") {
            if let rf = requestFamily {
                if rf.Length > 0 {
                    question = Merge(question, JsonObject())
                    question["family"] = rf
                }
            }
        }
        RequireReaderMatch(question)
        let kind = Js.Str(Js.Get(question, "type")) ?? "Choice"
        let threshold = Threshold(question)
        let familyName = Js.Str(Js.Get(question, "family")) ?? (requestFamily ?? "")
        var entry IFamily? = nil
        if snapshot.Families.TryGetValue(familyName, out let found) {
            entry = found
        }
        let requireFamily = RequireFamilyScorer(question)
        if entry is PointwiseFamily && kind != "Rank" {
            throw ContractError("family_kind", "A pointwise family answers Rank questions")
        }
        if requireFamily &&
            (
            entry is IRegressionFamily ||
                (kind != "Choice" && kind != "Score" && kind != "Noul" && kind != "IndexApply" && kind != "Rank")
        ) {
            throw ContractError("scorer_requirement", "require_family_scorer applies to option scoring only")
        }
        var resolved ResolvedQuestion? = nil
        if kind == "Choice" || kind == "Score" || kind == "Noul" || kind == "IndexApply" {
            if !(entry is IRegressionFamily) {
                resolved = Resolve(question, kind, snapshot)
            }
        } else if kind != "NearestReference" && kind != "PopulationShift" && kind != "SetMembership" && kind != "Rank" {
            throw ContractError("question_type", "Unsupported question type $kind")
        }
        return (question, kind, threshold, entry, resolved)
    }

    private func RankPointwise(
        question JsonObject,
        family PointwiseFamily,
        values StateValue,
        index IndexEntry?,
        snapshot DecisionRegistry
    ) JsonObject {
        for kv in question {
            if kv.Key != "type" &&
                kv.Key != "family" &&
                kv.Key != "context" &&
                kv.Key != "ids" &&
                kv.Key != "require_family_scorer" &&
                kv.Key != "require_reader_match" {
                throw ContractError("rank_question", "Unsupported Rank field '${kv.Key}'")
            }
        }
        if !values.Plural || values.Rows.Length > 512 || values.InputKind != "vector" {
            throw ContractError("rank_candidates", "Rank needs 1..512 candidate rows")
        }
        let featureTag = if family.Tag.Representation == "features" {
            family.Tag
        } else {
            nil
        }
        let context = VectorForFeatures(question["context"], nil, 1, OperationScope.Token, featureTag)
        CheckFamilyFeatures(family, context.Tag)
        if context.Plural || context.InputKind != "vector" {
            throw ContractError("rank_context", "Rank context must be one numeric vector")
        }
        let ids = [values.Rows.Length]string
        if let ix = index {
            if question.ContainsKey("ids") {
                throw ContractError("rank_candidates", "Index candidates use their registered identities")
            }
            Array.Copy(ix.Ids, ids, ids.Length)
        } else {
            guard let supplied = Js.Arr(question["ids"]) else {
                throw ContractError("rank_candidates", "Inline candidates need one distinct string id per row")
            }
            if supplied.Count != ids.Length {
                throw ContractError("rank_candidates", "Inline candidate ids must match the rows")
            }
            for i in 0 ... ids.Length {
                ids[i] = Js.Str(supplied[i]) ?? throw ContractError("rank_candidates", "Candidate ids must be strings")
            }
        }
        let seen = HashSet[string](StringComparer.Ordinal)
        for i in 0 ... ids.Length {
            OperationScope.Check()
            if ids[i].Length == 0 || ids[i].Length > 256 || !seen.Add(ids[i]) {
                throw ContractError(
                    "rank_candidates",
                    "Candidate ids must be distinct nonempty strings of at most 256 characters"
                )
            }
        }
        let (normContext, contextScore) = family.PrepareContext(context.Rows[0])
        let candidateNormalized = index != nil
        let ranked = List[PointwiseRankItem](ids.Length)
        for i in 0 ... ids.Length {
            OperationScope.Check()
            let probability = family.PreparedProbability(normContext, contextScore, values.Rows[i], candidateNormalized)
            ranked.Add(PointwiseRankItem(ids[i], probability))
        }
        let ordered = ranked
            .OrderByDescending(item -> item.Probability)
            .ThenBy(item -> item.Id, StringComparer.Ordinal)
            .ToArray()
        var total = 0.0
        for item in ordered {
            total += item.Probability
        }
        let snapshotId = SnapshotIdentity(snapshot, family)
        let calibrated = family.RawCalibrated &&
            family.Provenance == "fitted" &&
            family.VerifiedIdentity != nil &&
            family.VerifiedIdentity == snapshotId
        let resultRows = JsonArray()
        for item in ordered {
            OperationScope.Check()
            let row = JsonObject()
            row["id"] = item.Id
            row["probability"] = item.Probability
            row["calibrated"] = calibrated
            row["rank_weight"] = if total > 0 {
                item.Probability / total
            } else {
                1.0 / float64(ordered.Length)
            }
            Js.Add(resultRows, row)
        }
        let result = JsonObject()
        result["rows"] = resultRows
        result["calibrated"] = calibrated
        result["rank_weight_scope"] = "normalized pointwise scores; not a posterior"
        ApplyFamilyIdentity(result, snapshotId, FamilyProvenance(family))
        return result
    }

    private func AnswerQuestion(
        node JsonNode?,
        requestFamily string?,
        values StateValue,
        index IndexEntry?,
        texts[]?string,
        revision string,
        snapshot DecisionRegistry,
        events List[DecisionDiagnostic]?,
        cached InlinePlan? = nil
    ) JsonObject {
        OperationScope.Check()
        let (question, kind, threshold, entry, resolved) = if let plan = cached {
            (plan.Question, plan.Kind, plan.Threshold, plan.Entry, plan.Resolved)
        } else {
            PlanQuestion(node, requestFamily, snapshot)
        }
        if let family = entry {
            CheckFamilyFeatures(family, values.Tag)
        }
        if kind == "Rank" {
            let family = entry as PointwiseFamily ??
                throw ContractError("family_kind", "Rank requires an existing pointwise family")
            return RankPointwise(question, family, values, index, snapshot)
        }
        switch kind {
            case "NearestReference" {
                return NearestReference(question, values, threshold, snapshot)
            }
            case "PopulationShift" {
                CheckSpaceRows(values.Rows.Length)
                return PopulationShift(question, values, revision)
            }
            case "SetMembership" {
                CheckSpaceRows(values.Rows.Length)
                return SetMembership(question, values, threshold)
            }
            default { }
        }
        if let regress = entry as IRegressionFamily {
            if kind != "Score" && kind != "IndexApply" {
                throw ContractError("family_kind", "A regression family answers Score questions")
            }
            if values.Rows.Length > 512 {
                throw ContractError("stream_required", "Use /index-apply for responses above 512 rows", 413)
            }
            let rows = RegressionAnswersSnapshot(regress, values.Rows, texts, snapshot)
            if !values.Plural {
                return rows[0]
            }
            if rows.Length > 512 {
                throw ContractError("stream_required", "Use /index-apply for responses above 512 rows", 413)
            }
            let list = JsonArray()
            for i in 0 ... rows.Length {
                rows[i]["id"] = if let ix = index {
                    JsonValue.Create(ix.Ids[i]) as JsonNode
                } else {
                    JsonValue.Create(i) as JsonNode
                }
                Js.Add(list, rows[i])
            }
            let wrapped = JsonObject()
            wrapped["rows"] = list
            ApplyFamilyIdentity(wrapped, SnapshotIdentity(snapshot, regress), FamilyProvenance(regress))
            return wrapped
        }
        let r = resolved!!
        let choiceFamily = entry as IChoiceFamily
        if kind == "IndexApply" {
            if let cf = choiceFamily {
                if cf.Fields {
                    throw ContractError("family_state", "Multi-vector families cannot consume single-vector index rows")
                }
            }
            if !values.Plural {
                throw ContractError("index_input", "IndexApply requires multiple rows")
            }
            let cap = StreamInt(question, "row_cap", values.Rows.Length, 0, 1000000)
            let batch = StreamInt(question, "batch_size", 65536, 1, 65536)
            if cap > 512 {
                throw ContractError("stream_required", "Use /index-apply for responses above 512 rows", 413)
            }
            let list = JsonArray()
            let count = Math.Min(cap, values.Rows.Length)
            let applicable = ApplicableScoped(r, values.Tag, values.InputKind)
            let normalizedRows = index != nil
            let logitLen = r.Labels.Length + 1
            let logitsBuf = [logitLen]float64
            let probsBuf = [logitLen]float64
            let prepared = if normalizedRows {
                r.Scorer as PreparedQuestion
            } else {
                nil
            }
            for i in 0 ... count {
                let logits = if let pq = prepared {
                    pq.LogitsInto(values.Rows[i], logitsBuf)
                    logitsBuf
                } else {
                    RowLogits(r.Scorer, values.Rows[i], logitLen, normalized: normalizedRows)
                }
                let row = ChoiceAnswerWithScoped(r, logits, applicable, values.InputKind, threshold, probsBuf)
                if i == 0 {
                    Served(events, Js.Str(Js.Get(question, "family")) ?? "", entry, r, row)
                }
                row["id"] = if let ix = index {
                    JsonValue.Create(ix.Ids[i]) as JsonNode
                } else {
                    JsonValue.Create(i) as JsonNode
                }
                Js.Add(list, row)
            }
            let result = JsonObject()
            result["rows"] = list
            result["batches"] = (count + batch - 1) / batch
            ApplyResolvedMetadata(result, r)
            return result
        }
        var fieldScorer IFieldChoiceScorer? = nil
        if values.Plural {
            if let cf = choiceFamily {
                if !cf.Fields {
                    throw ContractError("family_state", "This family was registered with single-vector states")
                }
                if index != nil {
                    throw ContractError("family_state", "Multi-vector families cannot consume single-vector index rows")
                }
                guard let fs = r.Scorer as IFieldChoiceScorer else {
                    throw ContractError("family_scorer", "Multi-vector families require an IFieldChoiceScorer")
                }
                fieldScorer = fs
            } else {
                throw ContractError(
                    "unsupported_input",
                    "$kind answers one item; ask an IndexApply question to answer each row of a plural state, or name a registered field family for one multi-field item"
                )
            }
        } else if let cf = choiceFamily {
            if cf.Fields {
                throw ContractError("family_state", "This family requires multi-vector states")
            }
        }
        let logits = if let fs = fieldScorer {
            let fieldLogits = fs.FieldLogits(CopyRows(values.Rows))
            CheckCustomLogits(fieldLogits, r.Labels.Length + 1)
            fieldLogits
        } else {
            RowLogits(r.Scorer, values.Rows[0], r.Labels.Length + 1)
        }
        OperationScope.Check()
        let k = logits.Length - 1
        var p[]?float64 = nil
        let answer = if kind == "Choice" {
            ChoiceAnswer(r, logits, values.Tag, values.InputKind, threshold)
        } else {
            let probs = OptionProbabilities(kind, r, logits)
            p = probs
            let result = Answer(probs, r.Labels, r.Calibrated, threshold)
            ApplyResolvedMetadata(result, r)
            result
        }
        if kind == "Score" {
            answer["expected_score"] = if let score = ExpectedScore(p!!, Rubric(question, k)) {
                JsonValue.Create(score) as JsonNode
            } else {
                nil
            }
            answer["score_conditioned_on_not_none"] = true
        }
        if kind == "Noul" {
            answer["answer"] = if p!![k] >= (threshold ?? 0.5) {
                "none"
            } else {
                "in_scope"
            }
        }
        Served(events, Js.Str(Js.Get(question, "family")) ?? "", entry, r, answer)
        return answer
    }
}
