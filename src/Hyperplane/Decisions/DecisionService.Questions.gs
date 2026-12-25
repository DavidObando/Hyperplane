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
    // ---- Prepared questions --------------------------------------------------------------------------------

    // Registers a Choice, Score, Noul or IndexApply question; returns its reusable `question_ref` handle.
    public func RegisterQuestion(
        question JsonObject,
        cancellationToken CancellationToken = default(CancellationToken)
    ) string {
        using let operation = OperationScope.Enter(cancellationToken)
        let kind = Js.Str(Js.Get(question, "type")) ?? "Choice"
        if kind != "Choice" && kind != "Score" && kind != "Noul" && kind != "IndexApply" {
            throw ContractError("prewarm_type", "This type has no option prewarm handle")
        }
        RequireReaderMatch(question)
        let reads = List[bool]()
        let normalized = ReadQuestion(question, Revision, reads)
        while true {
            let snapshot = Registry()
            var localCache Dictionary[string, IChoiceScorer]
            lock snapshot.CacheGate {
                localCache = Dictionary[string, IChoiceScorer](snapshot.Cache)
            }
            var source = normalized
            var questionReader = if reads.Count > 0 {
                ActualReaderIdentity()
            } else {
                nil
            }
            if let reference = Js.Str(Js.Get(normalized, "question_ref")) {
                if !snapshot.Questions.ContainsKey(reference) {
                    throw ContractError("question_handle", "Missing or stale question handle", 404)
                }
                CheckReferenceOverrides(normalized, true)
                let overrides = normalized.DeepClone().AsObject()
                // Streaming routes supply IndexApply; keep the referenced definition's actual type.
                overrides.Remove("type")
                source = Merge(snapshot.Questions[reference].Definition, overrides)
                questionReader = snapshot.Questions[reference].ReaderIdentity
            }
            RequireReaderMatch(source)
            let r = Resolve(source, Js.Str(Js.Get(source, "type")) ?? "Choice", snapshot, localCache)
            guard let definition = Js.Clone(source) as JsonObject else {
                throw ContractError("question_shape", "Each question must be an object")
            }
            definition.Remove("question_ref")
            definition.Remove("threshold")
            let handle = if let identity = questionReader {
                let key = JsonArray()
                Js.Add(key, Js.Clone(definition))
                Js.Add(key, identity.ToJson())
                CanonicalJson.Sha256(key)
            } else {
                CanonicalJson.Sha256(definition)
            }
            lock gate {
                OperationScope.Check()
                if !Object.ReferenceEquals(registry, snapshot) {
                    continue
                }
                lock snapshot.CacheGate {
                    for kv in localCache {
                        if !snapshot.Cache.ContainsKey(kv.Key) {
                            if snapshot.Cache.Count >= PreparedCapacity {
                                snapshot.Cache.Remove(snapshot.Cache.Keys.First())
                            }
                            snapshot.Cache[kv.Key] = kv.Value
                        }
                    }
                    prepared = Dictionary[string, IChoiceScorer](snapshot.Cache)
                }
                let registered = RegisteredQuestion(definition, r.Scorer, r.Labels, r.Question)
                registered.ReaderIdentity = questionReader
                questions[handle] = registered
                questionVersion += 1
                PublishRegistry()
                return handle
            }
        }
    }

    public func Question(handle string) RegisteredQuestion? {
        lock gate {
            if questions.TryGetValue(handle, out let q) {
                var scorer = q.Scorer
                let name = Js.Str(Js.Get(q.Definition, "family")) ?? ""
                let registered = families.GetValueOrDefault(name)
                if (
                    scorer is PreparedQuestion && Object.ReferenceEquals(
                        (scorer as PreparedQuestion)!!.Head,
                        inferenceHead
                    )
                ) ||
                    (scorer is ResidualQuestion && registered != nil && FamilySnapshot.IsBuiltin(registered)) {
                    scorer = RegistryScorerView(scorer)
                }
                let result = RegisteredQuestion(
                    (Js.Clone(q.Definition) as JsonObject)!!,
                    scorer,
                    q.Labels.ToArray(),
                    q.Question.ToArray()
                )
                result.ReaderIdentity = q.ReaderIdentity
                return result
            }
            return nil
        }
    }

    // Resolves against the captured generation, or under the gate for writer-side operations.
    private func Resolve(
        question JsonObject,
        kind string,
        snapshot DecisionRegistry? = nil,
        cache Dictionary[string, IChoiceScorer]? = nil
    ) ResolvedQuestion {
        let name = Js.Str(Js.Get(question, "family")) ?? ""
        var entry IFamily? = nil
        let entries = if let s = snapshot {
            s.Families
        } else {
            families
        }
        if entries.TryGetValue(name, out let f) {
            entry = f
        }
        var knownIdentity string? = nil
        if let s = snapshot, let e = entry {
            if s.Identities.TryGetValue(e, out let identity) {
                knownIdentity = identity
            }
        }
        let r = Prepare(question, kind, entry, cache, knownIdentity, true, snapshot)
        let calibrationKind = if kind == "IndexApply" {
            "Choice"
        } else {
            kind
        }
        let legacy = if let s = snapshot {
            SnapshotCalibration(s, name, calibrationKind)
        } else {
            Calibration(name, calibrationKind)
        }
        if AllowUnboundCalibration && r.Scorer is PreparedQuestion && legacy != nil {
            r.LegacyUnbound = true
        }
        if r.Calibrated {
            r.BaselineAllowed = BaselineCalibrationMatches(question, r, entry, snapshot)
            if let cf = entry as IChoiceFamily {
                r.BaselineInputKind = Js.Str(cf.Report["calibration_input_kind"]) ?? ""
            }
        }
        if question.ContainsKey("calibration_purpose") {
            r.BaselineAllowed = false
        }
        if (kind == "Choice" || kind == "IndexApply") && !question.ContainsKey("calibration_purpose") {
            let records = if let s = snapshot {
                s.Scoped
            } else {
                scopedCalibrations
            }
            if records.TryGetValue(ScopedKey(name), out let record) &&
                record.Binding == CurrentBinding(name, snapshot) &&
                record.Scope == CalibrationScope(question, r, snapshot) {
                r.Scoped = record
            }
        }
        return r
    }

    private func BaselineCalibrationMatches(
        question JsonObject,
        r ResolvedQuestion,
        family IFamily?,
        snapshot DecisionRegistry? = nil
    ) bool {
        guard let cf = family as IChoiceFamily else {
            return false
        }
        if !FamilySnapshot.IsBuiltin(cf) ||
            FamilyProvenance(family) != "fitted" ||
            r.Scorer is PreparedQuestion ||
            r.Labels.Length != cf.Labels.Length {
            return false
        }
        let report = cf.Report
        let minimumRows = Js.Int(report["calibration_minimum_report_rows"]) ?? 500
        let errorBar = Js.Num(report["calibration_error_bar"]) ?? 0.05
        let splits = Js.Arr(report["split_counts"])
        let interval = Js.Vector64(report["report_ece_ci95"])
        if minimumRows < 1 || !Double.IsFinite(errorBar) || errorBar < 0 || errorBar > 1 || Js.Bool(
            report["calibrated"]
        ) != true ||
            splits == nil ||
            splits.Count != 3 ||
            (Js.Int(splits[2]) ?? -1) < minimumRows ||
            interval == nil ||
            interval.Length != 2 ||
            !VectorMath.IsFinite64(interval) || interval[0] < 0 || interval[1] < interval[0] || interval[1] > errorBar {
            return false
        }
        var definition = question
        if let handle = Js.Str(Js.Get(question, "question_ref")) {
            let entries = if let s = snapshot {
                s.Questions
            } else {
                questions
            }
            definition = entries[handle].Definition
        }
        let options = Js.Arr(definition["options"])
        if options == nil || options.Count != cf.Labels.Length {
            return false
        }
        for i in 0 ... r.Labels.Length {
            if r.Labels[i] != cf.Labels[i] {
                return false
            }
            let option = Js.Obj(options[i])
            if option == nil {
                return false
            }
            let vector = Js.Vector(option["vector"])
            if vector == nil || !vector.SequenceEqual(cf.OptionVectors[i]) {
                return false
            }
        }
        if let residual = cf as ResidualChoiceFamily {
            if !r.Question.SequenceEqual(residual.Question) {
                return false
            }
        }
        return true
    }

    private func FamilyProvenance(family IFamily?) string {
        guard let entry = family else {
            return "generic"
        }
        if let linear = entry as LinearChoiceFamily {
            return linear.Provenance
        }
        if let residual = entry as ResidualChoiceFamily {
            return residual.Provenance
        }
        if let regression = entry as RegressionFamily {
            return regression.Provenance
        }
        if let pointwise = entry as PointwiseFamily {
            return pointwise.Provenance
        }
        return "custom"
    }

    private func ApplyFamilyMetadata(row JsonObject, family IFamily) {
        ApplyFamilyIdentity(row, IdentityOf(family), FamilyProvenance(family))
    }

    private func IdentityOf(family IFamily?) string? {
        guard let entry = family else {
            return nil
        }
        lock gate {
            if familyIdentities.TryGetValue(entry, out let identity) {
                return identity
            }
        }
        return entry.Identity
    }

    private func SnapshotIdentity(snapshot DecisionRegistry, family IFamily) string? {
        if snapshot.Identities.TryGetValue(family, out let identity) {
            return identity
        }
        return family.Identity
    }

    private func ApplyFamilyIdentity(row JsonObject, identity string?, provenance string) {
        row["family_identity"] = identity
        row["family_provenance"] = provenance
        row["scorer_type"] = "family"
        row["scorer_identity"] = identity
    }

    private func ApplyResolvedMetadata(row JsonObject, resolved ResolvedQuestion) {
        row["family_identity"] = resolved.FamilyIdentity
        row["family_provenance"] = resolved.FamilyProvenance
        row["scorer_type"] = resolved.ScorerType
        row["scorer_identity"] = resolved.ScorerIdentity
        if resolved.LegacyUnbound {
            row["calibration_warning"] = "unbound legacy temperature"
        }
    }

    private func RequireFamilyScorer(question JsonObject) bool {
        if !question.ContainsKey("require_family_scorer") {
            return false
        }
        guard let required = Js.Bool(question["require_family_scorer"]) else {
            throw ContractError("scorer_requirement", "require_family_scorer must be a boolean")
        }
        return required
    }

    private func RequireReaderMatch(question JsonObject) bool {
        if !question.ContainsKey("require_reader_match") {
            return false
        }
        guard let required = Js.Bool(question["require_reader_match"]) else {
            throw ContractError("reader_match", "require_reader_match must be a boolean")
        }
        return required
    }

    private func CheckReferenceOverrides(question JsonObject, streaming bool) {
        for key in question.Select(kv -> kv.Key) {
            if key != "question_ref" &&
                key != "threshold" &&
                key != "row_cap" &&
                key != "batch_size" &&
                key != "require_family_scorer" &&
                key != "require_reader_match" &&
                !(streaming && key == "type" && Js.Str(question["type"]) == "IndexApply") {
                throw ContractError("prewarm_override", "Re-register changed options or instructions")
            }
        }
    }

    private func ValidateReaderMatch(
        node JsonNode?,
        requestFamily string?,
        values StateValue,
        index IndexEntry?,
        snapshot DecisionRegistry,
        streaming bool = false
    ) {
        guard let original = Js.Obj(node) else {
            return
        }
        if !original.ContainsKey("require_reader_match") {
            if let reference = Js.Str(Js.Get(original, "question_ref")) {
                if snapshot.Questions.TryGetValue(reference, out let registered) {
                    if !registered.Definition.ContainsKey("require_reader_match") {
                        return
                    }
                }
            } else {
                return
            }
        }
        var question = original
        if let reference = Js.Str(Js.Get(original, "question_ref")) {
            if !snapshot.Questions.TryGetValue(reference, out let registered) {
                throw ContractError("question_handle", "Missing or stale question handle", 404)
            }
            CheckReferenceOverrides(original, streaming)
            question = Merge(registered.Definition, original)
        }
        if Js.Str(Js.Get(question, "family")) == nil {
            if let family = requestFamily {
                if family.Length > 0 {
                    question = Merge(question, JsonObject())
                    question["family"] = family
                }
            }
        }
        if !RequireReaderMatch(question) {
            return
        }
        if values.InputKind != "text" {
            return
        }
        let familyName = Js.Str(Js.Get(question, "family")) ?? ""
        if familyName.Length == 0 || !snapshot.Families.TryGetValue(familyName, out let family) {
            throw ContractError(
                "reader_identity_missing",
                "require_reader_match needs a registered family reader identity"
            )
        }
        let stateReader = if let sourceIndex = index {
            sourceIndex.ReaderIdentity
        } else {
            values.ReaderIdentity
        }
        guard let actual = stateReader else {
            throw ContractError("reader_identity_missing", "Text state reader identity is unavailable")
        }
        if Js.IsNull(family.Report["reader_identity"]) {
            throw ContractError("reader_identity_missing", "Family reader identity is unavailable")
        }
        if !actual.Complete || FamilyIdentity.HasIncompleteReaderIdentity(family.Report) {
            throw ContractError(
                "reader_identity_incomplete",
                "require_reader_match needs complete family and text-state reader identities"
            )
        }
        if CanonicalJson.Serialize(family.Report["reader_identity"]) !=
        CanonicalJson.Serialize(actual.ToJson()) {
            throw ContractError("reader_identity_mismatch", "Text state was read by a different reader than the family")
        }
    }

    private func Resolved(
        scorer IChoiceScorer,
        labels[]string,
        question[]float32,
        temperature float64,
        calibrated bool,
        entry IFamily?,
        kind string,
        knownIdentity string?
    ) ResolvedQuestion {
        let identity = knownIdentity ?? IdentityOf(entry)
        let generic = scorer is PreparedQuestion
        let scorerIdentity = if generic {
            let content = JsonObject()
            content["format"] = "hyperplane-generic-scorer-v1"
            let head = (scorer as PreparedQuestion)!!.Head
            content["configuration"] = if Object.ReferenceEquals(head, inferenceHead) {
                genericConfiguration
            } else {
                CalculateGenericConfiguration(head)
            }
            content["temperature"] = temperature
            Hashing.Sha256Hex(CanonicalJson.Serialize(content))
        } else if kind == "Noul" && identity != nil {
            let content = JsonObject()
            content["format"] = "hyperplane-family-noul-scorer-v1"
            content["family_identity"] = identity
            content["temperature"] = temperature
            content["choice_temperature"] = GenericTemperature
            Hashing.Sha256Hex(CanonicalJson.Serialize(content))
        } else {
            identity
        }
        return ResolvedQuestion(
            scorer,
            labels,
            question,
            temperature,
            calibrated,
            identity,
            FamilyProvenance(entry),
            scorerIdentity,
            if generic {
                "generic"
            } else {
                "family"
            }
        )
    }

    private func Prepare(
        question JsonObject,
        kind string,
        entry IFamily?,
        cache Dictionary[string, IChoiceScorer]?,
        knownIdentity string? = nil,
        enforceRequirement bool = true,
        snapshot DecisionRegistry? = nil
    ) ResolvedQuestion {
        if entry is PointwiseFamily {
            throw ContractError("family_kind", "A pointwise family answers Rank questions")
        }
        let name = Js.Str(Js.Get(question, "family")) ?? ""
        let requireFamily = RequireFamilyScorer(question) && enforceRequirement
        let target = if let c = cache {
            c
        } else if let s = snapshot {
            s.Cache
        } else {
            prepared
        }
        let calibrationKind = if kind == "IndexApply" {
            "Choice"
        } else {
            kind
        }
        let choiceFamily = entry as IChoiceFamily
        let familyCalibrated = if let cf = choiceFamily {
            cf.Calibrated && (kind == "Choice" || kind == "IndexApply")
        } else {
            false
        }
        if let handle = Js.Str(Js.Get(question, "question_ref")) {
            let entries = if let s = snapshot {
                s.Questions
            } else {
                questions
            }
            if !entries.ContainsKey(handle) {
                throw ContractError("question_handle", "Missing or stale question handle", 404)
            }
            let registered = entries[handle]
            if requireFamily && registered.Scorer is PreparedQuestion {
                throw ContractError(
                    "scorer_unavailable",
                    "A family scorer is required but this question uses the generic scorer"
                )
            }
            if let cf = choiceFamily {
                if !(registered.Scorer is PreparedQuestion) {
                    return Resolved(
                        registered.Scorer,
                        registered.Labels,
                        registered.Question,
                        cf.Temperature,
                        familyCalibrated,
                        entry,
                        kind,
                        knownIdentity
                    )
                }
            }
            return Resolved(
                registered.Scorer,
                registered.Labels,
                registered.Question,
                TemperatureFor(name, calibrationKind, snapshot),
                false,
                entry,
                kind,
                knownIdentity
            )
        }
        let options = Js.Arr(Js.Get(question, "options")) ?? JsonArray()
        if options.Count < 1 || options.Count > 256 {
            throw ContractError("option_limit", "Provide 1..256 options")
        }
        let instruction = if question.ContainsKey("instructions_vec") {
            question["instructions_vec"]
        } else if question.ContainsKey("instructions") {
            question["instructions"]
        } else {
            JsonValue.Create("What is the topic?")
        }
        let q = One(instruction, "instructions", "Instructions must be one vector")
        let vectors = [options.Count][]float32
        let labels = [options.Count]string
        for i in 0 ... options.Count {
            let option = options[i]
            if let o = Js.Obj(option) {
                let source = if o.ContainsKey("vector") {
                    o["vector"]
                } else {
                    Js.Get(o, "label")
                }
                vectors[i] = One(source, "options", "Each option must be one vector")
                labels[i] = if o.ContainsKey("label") {
                    IdText(o["label"])
                } else {
                    "$i"
                }
            } else {
                vectors[i] = One(option, "options", "Each option must be one vector")
                labels[i] = Js.Str(option) ?? "$i"
            }
        }
        if HashSet[string](labels).Count != labels.Length || labels.Contains("none") {
            throw ContractError("option_labels", "Option labels must be distinct and cannot be none")
        }
        if let e = entry {
            guard let cf = choiceFamily else {
                throw ContractError("family_kind", "A regression family answers Score questions")
            }
            for i in 0 ... labels.Length {
                let at = Array.IndexOf(cf.Labels, labels[i])
                if at < 0 {
                    throw ContractError("family_options", "Options must belong to the named family")
                }
                let registered = cf.OptionVectors[at]
                for j in 0 ... Dimensions {
                    if Math.Abs(float64(vectors[i][j]) - float64(registered[j])) > 1e-6 + 1e-5 * Math.Abs(
                        float64(registered[j])
                    ) {
                        throw ContractError("family_options", "Re-register changed family option vectors")
                    }
                }
            }
        }
        let keyBytes = List[byte](Encoding.UTF8.GetBytes(name))
        keyBytes.AddRange(Encoding.UTF8.GetBytes(CanonicalJson.Serialize(Js.FromStrings(labels))))
        keyBytes.AddRange(Hashing.Float32Bytes([][]float32{q}))
        keyBytes.AddRange(Hashing.Float32Bytes(vectors))
        let key = Hashing.Sha256Hex(keyBytes.ToArray())
        var existing IChoiceScorer? = nil
        if let s = snapshot {
            lock s.CacheGate {
                if target.TryGetValue(key, out let found) {
                    existing = found
                }
            }
        } else if target.TryGetValue(key, out let found) {
            existing = found
        }
        if existing == nil {
            var scorer IChoiceScorer? = nil
            if let cf = choiceFamily {
                if labels.Length != 2 || !cf.K2Fallback {
                    if FamilySnapshot.IsBuiltin(cf) {
                        scorer = cf.Bind(q, labels, vectors)
                    } else {
                        let optionCopies = [vectors.Length][]float32
                        for i in 0 ... vectors.Length {
                            optionCopies[i] = vectors[i].ToArray()
                        }
                        using let adapterLock = OperationScope.Acquire(cf)
                        scorer = cf.Bind(q.ToArray(), labels.ToArray(), optionCopies)
                    }
                }
            }
            if requireFamily && (scorer == nil || scorer is PreparedQuestion) {
                throw ContractError(
                    "scorer_unavailable",
                    "A family scorer is required but this question uses the generic scorer"
                )
            }
            OperationScope.Check()
            let built = scorer ?? PreparedQuestion(inferenceHead, q, vectors)
            if let s = snapshot {
                lock s.CacheGate {
                    OperationScope.Check()
                    if target.TryGetValue(key, out let found) {
                        existing = found
                    } else {
                        if target.Count >= PreparedCapacity {
                            target.Remove(target.Keys.First())
                        }
                        target[key] = built
                        existing = built
                        Interlocked.Increment(&PrewarmCount)
                    }
                }
            } else {
                if target.Count >= PreparedCapacity {
                    target.Remove(target.Keys.First())
                }
                target[key] = built
                existing = built
                Interlocked.Increment(&PrewarmCount)
            }
        }
        let result = existing!!
        if requireFamily && result is PreparedQuestion {
            throw ContractError(
                "scorer_unavailable",
                "A family scorer is required but this question uses the generic scorer"
            )
        }
        if let cf = choiceFamily {
            if !(result is PreparedQuestion) {
                return Resolved(result, labels, q, cf.Temperature, familyCalibrated, entry, kind, knownIdentity)
            }
        }
        return Resolved(
            result,
            labels,
            q,
            TemperatureFor(name, calibrationKind, snapshot),
            false,
            entry,
            kind,
            knownIdentity
        )
    }
}
