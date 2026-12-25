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
    // ---- Helpers -------------------------------------------------------------------------------------------

    // Reading can invoke a slow embedder. Only the resulting vectors enter registry critical sections.
    private func ReadQuestion(question JsonObject, revision string, reads List[bool]? = nil) JsonObject {
        let q = question.DeepClone().AsObject()
        if q.ContainsKey("question_ref") {
            return q
        }
        let kind = Js.Str(Js.Get(q, "type")) ?? "Choice"
        let field = if kind == "PopulationShift" {
            "batch_b"
        } else if kind == "SetMembership" {
            "members"
        } else {
            ""
        }
        if field.Length > 0 && q.ContainsKey(field) {
            let value = Vector(q[field], revision)
            if value.InputKind == "text" {
                if let tracked = reads {
                    tracked.Add(true)
                }
            }
            let converted = if value.Plural {
                Js.FromMatrix(value.Rows) as JsonNode
            } else {
                Js.FromVector(value.Rows[0]) as JsonNode
            }
            if let tag = value.Tag {
                let tagged = JsonObject()
                tagged[
                    if value.Plural {
                        "vectors"
                    } else {
                        "vector"
                    }
                ] = converted
                tagged["tag"] = tag.ToJson()
                q[field] = tagged
            } else {
                q[field] = converted
            }
        }
        if kind != "Choice" && kind != "Score" && kind != "Noul" && kind != "IndexApply" {
            return q
        }
        guard let options = Js.Arr(Js.Get(q, "options")) else {
            return q
        }
        if options.Count < 1 || options.Count > 256 {
            throw ContractError("option_limit", "Provide 1..256 options")
        }
        let instruction = if q.ContainsKey("instructions_vec") {
            q["instructions_vec"]
        } else {
            Js.Get(q, "instructions") ?? JsonValue.Create("What is the topic?")
        }
        let semantics = JsonObject()
        var hasText = false
        if let text = InputText(instruction) ?? Js.Str(Js.Get(q, "instructions")) {
            semantics["instructions"] = text
            q["instructions"] = text
            hasText = true
        }
        let optionTexts = JsonArray()
        let pendingTexts = List[string]()
        let pendingSlots = List[int32]()
        var instrVec[]?float32 = nil
        if let directInstr = TryDirectText(instruction) {
            if directInstr.Length < 1 || directInstr.Length > MaximumTextLength {
                throw ContractError("text_length", "Texts must contain 1..32768 UTF-16 code units")
            }
            pendingTexts.Add(directInstr)
            pendingSlots.Add(-1)
        } else {
            instrVec = ReadQuestionOne(instruction, "instructions", "Instructions must be one vector", reads)
        }
        let converted = JsonArray()
        let optionItems = [options.Count]JsonObject
        for i in 0 ... options.Count {
            let option = options[i]
            let o = Js.Obj(option)
            let source = if let item = o {
                if item.ContainsKey("vector") {
                    if !item.ContainsKey("text") {
                        item as JsonNode
                    } else if Js.Arr(item["vector"]) != nil &&
                        (item.Count == 2 || (item.Count == 3 && item.ContainsKey("label"))) {
                        item["vector"]
                    } else {
                        let vectorInput = item.DeepClone().AsObject()
                        vectorInput.Remove("text")
                        vectorInput as JsonNode
                    }
                } else {
                    Js.Get(item, "label")
                }
            } else {
                option
            }
            let explicitText = if let item = o {
                Js.Str(item["text"])
            } else {
                nil
            }
            let optionText = explicitText ?? InputText(source)
            Js.Add(
                optionTexts,
                if let text = optionText {
                    JsonValue.Create(text) as JsonNode
                } else {
                    nil
                }
            )
            hasText = hasText || optionText != nil
            let value = JsonObject()
            value["label"] = if let item = o {
                if item.ContainsKey("label") {
                    IdText(item["label"])
                } else {
                    "$i"
                }
            } else {
                Js.Str(option) ?? "$i"
            }
            if let directOpt = TryDirectText(source) {
                if directOpt.Length < 1 || directOpt.Length > MaximumTextLength {
                    throw ContractError("text_length", "Texts must contain 1..32768 UTF-16 code units")
                }
                pendingTexts.Add(directOpt)
                pendingSlots.Add(i)
            } else {
                value["vector"] = Js.FromVector(
                    ReadQuestionOne(source, "options", "Each option must be one vector", reads)
                )
            }
            if let text = optionText {
                value["text"] = text
            }
            optionItems[i] = value
            Js.Add(converted, value)
        }
        if pendingTexts.Count > 0 {
            let embedded = Embed(pendingTexts.ToArray(), OperationScope.Token)
            if let tracked = reads {
                tracked.Add(true)
            }
            for k in 0 ... pendingSlots.Count {
                let slot = pendingSlots[k]
                if slot < 0 {
                    instrVec = embedded[k]
                } else {
                    optionItems[slot]["vector"] = Js.FromVector(embedded[k])
                }
            }
        }
        q["instructions_vec"] = Js.FromVector(instrVec!!)
        q["options"] = converted
        q.Remove("_calibration_semantics")
        if hasText {
            semantics["options"] = optionTexts
            q["_calibration_semantics"] = semantics
        }
        return q
    }

    private func ReadQuestionOne(value JsonNode?, code string, message string, reads List[bool]?)[]float32 {
        let state = Vector(value)
        if state.Plural {
            throw ContractError(code, message)
        }
        if state.InputKind == "text" {
            if let tracked = reads {
                tracked.Add(true)
            }
        }
        return state.Rows[0]
    }

    private func CheckSpaceRows(count int32) {
        if count > 512 {
            throw ContractError(
                "space_rows",
                "PopulationShift and SetMembership support at most 512 state rows; sample the index first",
                413
            )
        }
    }

    private func CheckRegressionRows(form string, count int32) {
        if form == "kernel_ridge" && count > 512 {
            throw ContractError("family_examples", "kernel_ridge supports at most 512 examples", 413)
        }
    }

    private func BoundedInteger(value JsonObject, key string, fallback int32, minimum int32, maximum int32) int32 {
        if !value.ContainsKey(key) {
            return fallback
        }
        guard let integer = Js.Int(value[key]) else {
            throw ContractError("family_cv", "cv.$key must be an integer in $minimum..$maximum")
        }
        if integer < minimum || integer > maximum {
            throw ContractError("family_cv", "cv.$key must be an integer in $minimum..$maximum")
        }
        return integer
    }

    // Probabilities over `labels` + "none" to an answer; "none" when the best probability is below `threshold`.
    public func Answer(p[]float64, labels[]string, calibrated bool, threshold float64?) JsonObject {
        let best = Prob.ArgMax(p)
        let confidence = p[best]
        var answer = if best < labels.Length {
            labels[best]
        } else {
            "none"
        }
        if let t = threshold {
            if confidence < t {
                answer = "none"
            }
        }
        let probabilities = JsonObject()
        for i in 0 ... labels.Length {
            probabilities[labels[i]] = p[i]
        }
        probabilities["none"] = p[labels.Length]
        let result = JsonObject()
        result["answer"] = answer
        result["probabilities"] = probabilities
        result["confidence"] = confidence
        result["calibrated"] = calibrated
        return result
    }

    private func Threshold(question JsonObject) float64? {
        if !question.ContainsKey("threshold") || Js.IsNull(question["threshold"]) {
            return nil
        }
        let t = Js.Num(question["threshold"])
        if t == nil || !Double.IsFinite(t) || !(t >= 0 && t <= 1) || Js.Bool(question["threshold"]) != nil {
            throw ContractError("threshold", "Threshold must be in [0,1]")
        }
        return t
    }

    private func StreamInt(question JsonObject, key string, fallback int32, low int32, high int32) int32 {
        if !question.ContainsKey(key) {
            return fallback
        }
        let raw = Js.Num(question[key])
        if raw == nil || raw != Math.Floor(raw) || raw < float64(low) || raw > float64(high) || Js.Bool(
            question[key]
        ) != nil {
            throw ContractError("stream_limit", "Invalid row cap or batch size")
        }
        return int32(raw)
    }

    // A shallow merge: `extra` keys override `base` keys.
    private func Merge(base JsonObject, extra JsonObject) JsonObject {
        let merged = Js.Clone(base) as JsonObject ?? JsonObject()
        for kv in extra {
            merged[kv.Key] = Js.Clone(kv.Value)
        }
        return merged
    }

    // Ids and labels as text: strings as is, other JSON values in canonical form.
    public func IdText(node JsonNode?) string {
        if let s = Js.Str(node) {
            return s
        }
        return CanonicalJson.Serialize(node)
    }
}
