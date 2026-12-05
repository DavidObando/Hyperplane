package Hyperplane

import System
import System.Collections.Generic
import System.Linq
import System.Text.Json.Nodes
import System.Threading

// How a translated Decisions API question maps back to client labels; nil for extension types.
public data class DecisionMapping(
    Kind string,
    Labels[]string,
    NativeLabels[]string,
    RegisteredFamily bool,
    Nulls[]string,
    Criteria JsonObject?
)

// Translates Decisions API requests (choice, score, noul) into native questions and back (Venn `venn/decisions.py`).
// Answers carry their metadata under `hyperplane` and, for clients written against Venn, the same block under `venn`.
public shared class DecisionsApi {
    public const Provider string = "Hyperplane"

    // Model aliases accepted for `service`: its profile id, plus Venn's aliases for the venn-1 profile.
    public func Aliases(service DecisionService)[]string {
        if service.Profile.Id == Venn1.ProfileId {
            return []string{Venn1.ProfileId, "venn-latest", "venn-preview"}
        }
        return []string{service.Profile.Id}
    }

    // Native question types for the Venn extensions.
    public func Extension(kind string) string? {
        return switch kind {
            case "nearest_outcome": "nearest_outcome"
            case "nearest_reference": "NearestReference"
            case "set_membership": "SetMembership"
            case "population_shift": "PopulationShift"
            case "index_apply": "IndexApply"
            case "rank": "Rank"
            default: nil
        }
    }

    public func TypedMedia(value JsonNode?) bool {
        if let o = Js.Obj(value) {
            if let kind = Js.Str(Js.Get(o, "type")) {
                if (
                    kind == "image" ||
                        kind == "image_url" ||
                        kind == "audio" ||
                        kind == "input_audio" ||
                        kind == "image_ref"
                ) &&
                    o.ContainsKey(kind) {
                    return true
                }
            }
            for kv in o {
                if TypedMedia(kv.Value) {
                    return true
                }
            }
            return false
        }
        if let a = Js.Arr(value) {
            for item in a {
                if TypedMedia(item) {
                    return true
                }
            }
        }
        return false
    }

    // Strings pass through; objects and arrays become sorted JSON (Python default separators).
    public func Text(value JsonNode?) string {
        if let s = Js.Str(value) {
            if s.Length == 0 {
                throw ContractError("decision_text", "Text must not be empty")
            }
            return s
        }
        if Js.Obj(value) == nil && Js.Arr(value) == nil {
            throw ContractError("decision_text", "Use text or a JSON object or array")
        }
        if TypedMedia(value) {
            throw ContractError("media_parts_unsupported", "Typed media parts cannot be serialized as text", 400)
        }
        return CanonicalJson.Serialize(value, true)
    }

    // Converts one Decisions API question into a native question and its answer mapping (nil for extensions).
    public func TranslateQuestion(node JsonNode?)(JsonObject, DecisionMapping?) {
        guard let question = Js.Obj(node) else {
            throw ContractError("question_shape", "Each question must be an object")
        }
        guard let kind = Js.Str(Js.Get(question, "type")) else {
            throw ContractError("question_type", "Question type must be a string")
        }
        if let native = Extension(kind) {
            let result = Js.Clone(question) as JsonObject ?? JsonObject()
            result["type"] = native
            if result.ContainsKey("store") && kind != "nearest_outcome" {
                let store = result["store"]
                result.Remove("store")
                result["index_ref"] = store
            }
            if result.ContainsKey("set") {
                let members = result["set"]
                result.Remove("set")
                result["members"] = members
            }
            return (result, nil)
        }
        if kind != "choice" && kind != "score" && kind != "noul" {
            throw ContractError("question_type", "Use choice, score, noul or a Venn extension")
        }
        let family = Js.Str(Js.Get(question, "family"))
        let hasFamily = family != nil && family.Length > 0
        let criteriaNode = Js.Get(question, "criteria")
        if kind == "score" && hasFamily && (criteriaNode == nil || Js.IsNull(criteriaNode)) {
            let result = JsonObject()
            result["type"] = "Score"
            result["family"] = family
            if question.ContainsKey("require_family_scorer") {
                result["require_family_scorer"] = Js.Clone(question["require_family_scorer"])
            }
            if question.ContainsKey("require_reader_match") {
                result["require_reader_match"] = Js.Clone(question["require_reader_match"])
            }
            return (result, DecisionMapping("score_family", [0]string, [0]string, true, [0]string, nil))
        }
        if !question.ContainsKey("instructions") {
            throw ContractError("instructions", "Instructions are required")
        }
        let instructions = Text(question["instructions"])
        var criteria = Js.Obj(criteriaNode)
        if kind == "noul" {
            if criteriaNode == nil || Js.IsNull(criteriaNode) {
                let made = JsonObject()
                made["false"] = "No. $instructions"
                made["true"] = "Yes. $instructions"
                criteria = made
            }
            if criteria == nil || criteria.Count != 2 || !criteria.ContainsKey("false") || !criteria.ContainsKey(
                "true"
            ) {
                throw ContractError("criteria", "Noul criteria need true and false")
            }
        } else if kind == "score" {
            let levels = Js.Arr(criteriaNode)
            if levels == nil || levels.Count < 1 || levels.Count > 256 {
                throw ContractError("criteria", "Score criteria need 1..256 ordered levels")
            }
            let made = JsonObject()
            for i in 0 ... levels.Count {
                made["$i"] = Js.Clone(levels[i])
            }
            criteria = made
        }
        guard let named = criteria else {
            throw ContractError("criteria", "Choice criteria need 1..256 named options")
        }
        if named.Count < 1 || named.Count > 256 {
            throw ContractError("criteria", "Choice criteria need 1..256 named options")
        }
        let nulls = List[string]()
        let labels = List[string]()
        for kv in named {
            if kv.Key.Length == 0 {
                throw ContractError("criteria", "Criteria names must be nonempty strings")
            }
            if kv.Value == nil || Js.IsNull(kv.Value) {
                nulls.Add(kv.Key)
            } else {
                labels.Add(kv.Key)
            }
        }
        if nulls.Count > 0 && (kind != "choice" || nulls.Count != 1) {
            throw ContractError("criteria", "Only Choice accepts one null abstention criterion")
        }
        if labels.Count == 0 {
            throw ContractError("criteria", "Provide at least one described option")
        }
        // Internal ids keep arbitrary client labels, including "none", unambiguous.
        let nativeLabels = if hasFamily {
            labels.ToArray()
        } else {
            Enumerable.Range(0, labels.Count).Select(i -> "option-$i").ToArray()
        }
        let options = JsonArray()
        for i in 0 ... labels.Count {
            let option = JsonObject()
            option["label"] = nativeLabels[i]
            option["text"] = Text(named[labels[i]])
            Js.Add(options, option)
        }
        let result = JsonObject()
        result["type"] = "Choice"
        if kind != "choice" {
            result["calibration_purpose"] = kind
        }
        result["instructions"] = instructions
        result["options"] = options
        if kind == "choice" && question.ContainsKey("threshold") {
            result["threshold"] = Js.Clone(question["threshold"])
        }
        if hasFamily {
            result["family"] = family
        }
        if question.ContainsKey("require_family_scorer") {
            result["require_family_scorer"] = Js.Clone(question["require_family_scorer"])
        }
        if question.ContainsKey("require_reader_match") {
            result["require_reader_match"] = Js.Clone(question["require_reader_match"])
        }
        return (
            result,
            DecisionMapping(
                kind,
                labels.ToArray(),
                nativeLabels,
                hasFamily,
                nulls.ToArray(),
                Js.Clone(named) as JsonObject
            )
        )
    }

    // Answers a Decisions API request and returns the response in Decisions format.
    public func Decide(
        service DecisionService,
        request JsonNode?,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        let aliases = Aliases(service)
        guard let body = Js.Obj(request) else {
            throw ContractError("decision_model", "Use ${aliases[0]}", 400)
        }
        let model = Js.Str(Js.Get(body, "model"))
        if model == nil || !aliases.Contains(model) {
            throw ContractError("decision_model", "Use ${aliases[0]}", 400)
        }
        guard let questions = Js.Obj(Js.Get(body, "questions")) else {
            throw ContractError("question_limit", "Provide 1..32 named questions")
        }
        if questions.Count < 1 || questions.Count > 32 {
            throw ContractError("question_limit", "Provide 1..32 named questions")
        }
        for kv in questions {
            if kv.Key.Length == 0 {
                throw ContractError("question_name", "Question names must be nonempty strings")
            }
        }
        if let assets = Js.Get(body, "assets") {
            if Truthy(assets) {
                throw ContractError("assets_unsupported", "Referenced image assets are not supported", 400)
            }
        }
        let state = Js.Get(body, "state")
        let stateObject = Js.Obj(state)
        if TypedMedia(state) ||
            (stateObject != nil && (stateObject.ContainsKey("image") || stateObject.ContainsKey("audio"))) {
            throw ContractError("media_parts_unsupported", "This service embeds text only; send vectors for media", 400)
        }
        var nativeState JsonNode? = nil
        var passthrough = false
        if let so = stateObject {
            for key in[]string{"text", "texts", "vector", "vectors", "index_ref"} {
                if so.ContainsKey(key) {
                    passthrough = true
                }
            }
        }
        if passthrough {
            let so = stateObject!!
            let profile = if so.ContainsKey("profile") {
                Js.Str(so["profile"])
            } else {
                service.Profile.Id
            }
            let revision = if so.ContainsKey("revision") {
                Js.Str(so["revision"])
            } else {
                service.Revision
            }
            if profile != service.Profile.Id || revision != service.Revision {
                throw ContractError("decision_profile", "Re-embed and re-register to migrate profiles", 400)
            }
            nativeState = Js.Clone(so)
        } else {
            nativeState = JsonValue.Create(Text(state))
        }
        let nativeQuestions = JsonObject()
        let mappings = Dictionary[string, DecisionMapping?]()
        let embeddedQuestions = Dictionary[string, ReaderIdentity]()
        let pendingTexts = List[string]()
        let pendingQuestionKeys = List[string]()
        let pendingOptionSlots = List[int32]()
        let translatedByKey = Dictionary[string, JsonObject]()
        for kv in questions {
            let (translated, mapping) = TranslateQuestion(kv.Value)
            translatedByKey[kv.Key] = translated
            mappings[kv.Key] = mapping
            if mapping != nil {
                if let options = Js.Arr(Js.Get(translated, "options")) {
                    for i in 0 ... options.Count {
                        let o = options[i]!!.AsObject()
                        guard let text = Js.Str(o["text"]) else {
                            throw ContractError("options", "Option text must be a string")
                        }
                        pendingTexts.Add(text)
                        pendingQuestionKeys.Add(kv.Key)
                        pendingOptionSlots.Add(i)
                    }
                }
            }
            nativeQuestions[kv.Key] = translated
        }
        if pendingTexts.Count > 0 {
            let vectors = service.Embed(pendingTexts.ToArray(), OperationScope.Token)
            let identity = service.ActualReaderIdentity()
            for idx in 0 ... pendingTexts.Count {
                let qKey = pendingQuestionKeys[idx]
                let translated = translatedByKey[qKey]
                let options = Js.Arr(translated["options"])!!
                let o = options[pendingOptionSlots[idx]]!!.AsObject()
                o["vector"] = Js.FromVector(vectors[idx])
                if let actual = identity {
                    embeddedQuestions[qKey] = actual
                }
            }
        }
        let nativeRequest = JsonObject()
        nativeRequest["state"] = nativeState
        nativeRequest["questions"] = nativeQuestions
        let response = service.Decide(nativeRequest, OperationScope.Token)
        let answers = JsonObject()
        let raws = response["answers"]!!.AsObject()
        for kv in raws {
            let raw = kv.Value.AsObject()
            if embeddedQuestions.TryGetValue(kv.Key, out let identity) {
                raw["reader_identity"] = identity.ToJson()
            }
            let mapping = mappings[kv.Key]
            let originalType = Js.Str(Js.Get(questions[kv.Key]!!.AsObject(), "type"))
            guard let m = mapping else {
                let copy = Js.Clone(raw) as JsonObject ?? JsonObject()
                copy["type"] = originalType
                answers[kv.Key] = copy
                continue
            }
            if m.Kind == "score_family" {
                let result = JsonObject()
                result["type"] = "score"
                if raw.ContainsKey("rows") {
                    result["rows"] = Js.Clone(raw["rows"])
                } else {
                    for key in[]string{"score", "interval", "interval_level", "calibrated", "source"} {
                        result[key] = Js.Clone(raw[key])
                    }
                }
                let metadata = JsonObject()
                for key in[]string{"family_identity", "family_provenance", "scorer_type", "scorer_identity"} {
                    metadata[key] = Js.Clone(raw[key])
                }
                for key in[]string{
                    "calibration_method",
                    "calibration_threshold",
                    "calibration_warning",
                    "token_count",
                    "truncated",
                    "reader_identity"
                } {
                    if raw.ContainsKey(key) {
                        metadata[key] = Js.Clone(raw[key])
                    }
                }
                result["hyperplane"] = metadata
                result["venn"] = Js.Clone(metadata)
                answers[kv.Key] = result
                continue
            }
            let original = questions[kv.Key]!!.AsObject()
            answers[kv.Key] = TranslateAnswer(raw, m, original.ContainsKey("threshold"))
        }
        let id = "hyperplane-" + Guid.NewGuid().ToString("N")
        let usage = JsonObject()
        usage["input_tokens"] = 0
        usage["output_tokens"] = 0
        usage["cost"] = 0
        let result = JsonObject()
        result["id"] = id
        result["model"] = aliases[0]
        result["provider"] = Provider
        result["answers"] = answers
        result["usage"] = usage
        let metadata = JsonObject()
        metadata["profile"] = service.Profile.Id
        metadata["reader"] = Js.Clone(response["model"])
        metadata["vector"] = Js.Clone(response["vector"])
        metadata["experimental_media"] = false
        metadata["vector_tag"] = Js.Clone(response["vector_tag"])
        metadata["usage_note"] = "Local inference; token accounting is not instrumented"
        result["hyperplane"] = metadata
        result["venn"] = Js.Clone(metadata)
        return result
    }

    private func TranslateAnswer(raw JsonObject, m DecisionMapping, explicitThreshold bool) JsonObject {
        let rawProbabilities = raw["probabilities"]!!.AsObject()
        let none = Js.Num(rawProbabilities["none"]) ?? 0.0
        let labels = List[string](m.Labels)
        let probabilities = List[float64]()
        for native in m.NativeLabels {
            probabilities.Add(Js.Num(rawProbabilities[native]) ?? 0.0)
        }
        if m.Nulls.Length > 0 {
            labels.AddRange(m.Nulls)
            probabilities.Add(none)
        }
        var mass = 0.0
        for p in probabilities {
            mass += p
        }
        if !(mass > 0) || !Double.IsFinite(mass) {
            throw ContractError("decision_distribution", "No finite option probability mass", 500)
        }
        let distribution = JsonObject()
        var best = 0
        var expected = 0.0
        for i in 0 ... probabilities.Count {
            probabilities[i] = probabilities[i] / mass
            distribution[labels[i]] = probabilities[i]
            expected += probabilities[i] * float64(i)
            if probabilities[i] > probabilities[best] {
                best = i
            }
        }
        let metadata = JsonObject()
        metadata["calibrated"] = Js.Clone(raw["calibrated"])
        metadata["none_probability"] = none
        metadata["abstained"] = Js.Str(raw["answer"]) == "none"
        metadata["probabilities_conditioned_on_not_none"] = m.Nulls.Length == 0
        for key in[]string{"family_identity", "family_provenance", "scorer_type", "scorer_identity"} {
            metadata[key] = Js.Clone(raw[key])
        }
        for key in[]string{
            "calibration_method",
            "calibration_threshold",
            "calibration_warning",
            "token_count",
            "truncated",
            "reader_identity"
        } {
            if raw.ContainsKey(key) {
                metadata[key] = Js.Clone(raw[key])
            }
        }
        if raw.ContainsKey("calibration_method") && m.Nulls.Length == 0 && none > 0 {
            metadata["calibrated"] = false
        }
        let result = JsonObject()
        result["type"] = m.Kind
        switch m.Kind {
            case "noul" {
                result["noul"] = Js.Clone(distribution["true"])
            }
            case "score" {
                result["score"] = expected
                result["confidence"] = probabilities[best]
                result["probabilities"] = distribution
                result["legend"] = Js.Clone(m.Criteria)
                metadata["experimental"] = !m.RegisteredFamily
            }
            default {
                if Js.Str(raw["answer"]) == "none" && (explicitThreshold || raw.ContainsKey("calibration_method")) {
                    result["choice"] = if m.Nulls.Length > 0 {
                        JsonValue.Create(m.Nulls[0]) as JsonNode
                    } else {
                        nil
                    }
                } else {
                    result["choice"] = labels[best]
                }
                result["confidence"] = probabilities[best]
                result["probabilities"] = distribution
            }
        }
        result["hyperplane"] = metadata
        result["venn"] = Js.Clone(metadata)
        return result
    }

    // Python truthiness for JSON values.
    private func Truthy(node JsonNode?) bool {
        if node == nil || Js.IsNull(node) {
            return false
        }
        if let b = Js.Bool(node) {
            return b
        }
        if let s = Js.Str(node) {
            return s.Length > 0
        }
        if let n = Js.Num(node) {
            return n != 0
        }
        if let a = Js.Arr(node) {
            return a.Count > 0
        }
        if let o = Js.Obj(node) {
            return o.Count > 0
        }
        return true
    }
}
