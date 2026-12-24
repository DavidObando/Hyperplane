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
    // ---- Calibrations --------------------------------------------------------------------------------------

    // Fits and stores a temperature for `family`/`kind` from 200..10000 labeled logit rows.
    public func RegisterCalibration(
        family string,
        logits JsonNode?,
        targets JsonNode?,
        kind string = "Choice",
        cancellationToken CancellationToken = default(CancellationToken)
    ) float64 {
        using let operation = OperationScope.Enter(cancellationToken)
        var binding = ""
        lock gate {
            binding = CurrentBinding(family)
        }
        let rows = Js.Arr(logits)
        let labels = Js.Arr(targets)
        if rows == nil || labels == nil || rows.Count < 200 || rows.Count > 10000 || labels.Count != rows.Count {
            throw ContractError("calibration_size", "Register 200..10000 labeled logits")
        }
        let n = rows.Count
        let values = [n][]float64
        let y = [n]int32
        for i in 0 ... n {
            let row = Js.Vector64(rows[i])
            let t = Js.Num(labels[i])
            if row == nil || t == nil || !VectorMath.IsFinite64(row) ||
                row.Length == 0 ||
                (i > 0 && row.Length != values[0].Length) {
                throw ContractError("calibration_labels", "Invalid calibration labels or logits")
            }
            let label = t
            if label != Math.Floor(label) || label < 0 || label >= float64(row.Length) {
                throw ContractError("calibration_labels", "Invalid calibration labels or logits")
            }
            values[i] = row
            y[i] = int32(label)
        }
        let temperature = TemperatureCalibration.Fit(values, y)
        ChangeCalibration(family, kind, temperature, binding)
        return temperature
    }

    // Fits on actual states through a snapshot of the scorer. Optional report states must be held out by the caller.
    public func RegisterScopedCalibration(
        family string,
        body JsonObject,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        let allowedFields = HashSet[string](
            []string{
                "question",
                "method",
                "calibration_minimum_report_rows",
                "calibration_error_bar",
                "target_accuracy",
                "states",
                "targets",
                "report_states",
                "report_targets"
            }
        )
        for field in body {
            if !allowedFields.Contains(field.Key) {
                throw ContractError("calibration_field", "Unknown scoped calibration field '${field.Key}'")
            }
        }
        guard let inputQuestion = Js.Obj(body["question"]) else {
            throw ContractError("calibration_question", "Provide a Choice question")
        }
        var q = ReadQuestion(inputQuestion, Revision)
        let initial = Registry()
        if let handle = Js.Str(Js.Get(q, "question_ref")) {
            if q.Count != 1 || !initial.Questions.ContainsKey(handle) {
                throw ContractError("calibration_question", "Use an existing question_ref without overrides")
            }
            q = initial.Questions[handle].Definition.DeepClone().AsObject()
        }
        let declaredFamily = Js.Str(Js.Get(q, "family"))
        if q.ContainsKey("family") && declaredFamily == nil {
            throw ContractError("calibration_question", "Question family must be a string")
        }
        if declaredFamily != nil && declaredFamily != family {
            throw ContractError("calibration_question", "Question family must match calibration family")
        }
        q["family"] = family
        let kind = if q.ContainsKey("type") {
            Js.Str(q["type"]) ?? ""
        } else {
            "Choice"
        }
        if kind != "Choice" && kind != "IndexApply" {
            throw ContractError("calibration_question", "Scoped calibration supports Choice and IndexApply")
        }
        if q.ContainsKey("calibration_purpose") {
            throw ContractError("calibration_question", "Scoped calibration requires Choice semantics")
        }
        q["type"] = "Choice"
        let method = if body.ContainsKey("method") {
            Js.Str(body["method"]) ?? ""
        } else {
            "temperature"
        }
        if method != "temperature" && method != "platt" && method != "none" {
            throw ContractError("calibration_method", "Use temperature, platt or none")
        }
        let minimumRows = if body.ContainsKey("calibration_minimum_report_rows") {
            Js.Int(body["calibration_minimum_report_rows"]) ?? -1
        } else {
            500
        }
        let errorBar = if body.ContainsKey("calibration_error_bar") {
            Js.Num(body["calibration_error_bar"]) ?? Double.NaN
        } else {
            0.05
        }
        FamilyMath.CheckCalibrationCriteria(minimumRows, errorBar)
        var targetAccuracy float64? = nil
        if body.ContainsKey("target_accuracy") {
            targetAccuracy = Js.Num(body["target_accuracy"])
            if targetAccuracy == nil || !Double.IsFinite(targetAccuracy) || targetAccuracy < 0 || targetAccuracy > 1 {
                throw ContractError("calibration_target", "target_accuracy must be finite and in [0,1]")
            }
        }
        var familySnapshot IFamily? = nil
        if initial.Families.TryGetValue(family, out let f) {
            familySnapshot = f
            if !FamilySnapshot.IsBuiltin(f) {
                throw ContractError("calibration_family", "Custom family scorers cannot be safely bound")
            }
            if let cf = f as IChoiceFamily {
                if cf.Fields {
                    throw ContractError("calibration_family", "Field scorers are not supported")
                }
            } else {
                throw ContractError("calibration_family", "A choice scorer is required")
            }
        }
        let r = Resolve(q, "Choice", initial)
        let fingerprint = CalibrationScope(q, r, initial)
        let binding = CurrentBinding(family, initial)
        if method == "platt" && r.Labels.Length != 2 {
            throw ContractError("calibration_method", "Platt scaling requires exactly two ordered options")
        }
        let states = Vector(body["states"], maxRows: 10000, cancellationToken: OperationScope.Token)
        if !states.Plural || states.Rows.Length < 200 {
            throw ContractError("calibration_size", "Provide 200..10000 calibration states")
        }
        let distinctStates = HashSet[string]()
        for state in states.Rows {
            OperationScope.Check()
            distinctStates.Add(CanonicalCalibrationState(state))
        }
        if distinctStates.Count < 200 {
            throw ContractError(
                "calibration_size",
                "Provide at least 200 distinct calibration states after normalization"
            )
        }
        if let f = familySnapshot {
            CheckFamilyFeatures(f, states.Tag)
        }
        let targets = CalibrationTargets(body["targets"], states.Rows.Length, r.Labels.Length + 1)
        let logits = CalibrationLogits(r, states.Rows)
        var temperature = r.Temperature
        var slope = 0.0
        var intercept = 0.0
        var plattCenter float64? = nil
        var plattCenteredIntercept float64? = nil
        if method == "temperature" {
            let classes = HashSet[int32](targets)
            var informative = false
            for row in logits {
                OperationScope.Check()
                for i in 1 ... row.Length {
                    informative = informative || row[i] != row[0]
                }
            }
            if classes.Count < 2 || !informative {
                throw ContractError(
                    "calibration_labels",
                    "Temperature fitting requires multiple targets and informative logits"
                )
            }
            temperature = TemperatureCalibration.Fit(logits, targets, OperationScope.Token)
        } else if method == "platt" {
            let scores = List[float64]()
            let binary = List[int32]()
            for i in 0 ... targets.Length {
                OperationScope.Check()
                if targets[i] != 2 {
                    scores.Add(logits[i][1] - logits[i][0])
                    binary.Add(targets[i])
                }
            }
            try {
                let fit = PlattCalibration.Fit(scores.ToArray(), binary.ToArray(), OperationScope.Token)
                slope = fit.Slope
                intercept = fit.Intercept
                plattCenter = fit.Center
                plattCenteredIntercept = fit.CenteredIntercept
            } catch (e ArgumentException) {
                throw ContractError("calibration_labels", e.Message)
            }
        }
        let tag = StateTagKey(states.Tag, states.InputKind)
        let report = JsonObject()
        report["method"] = method
        report["fit_rows"] = states.Rows.Length
        report["distinct_fit_states"] = distinctStates.Count
        report["calibration_minimum_report_rows"] = minimumRows
        report["calibration_error_bar"] = errorBar
        report["family"] = family
        report["labels"] = Js.FromStrings(r.Labels)
        report["scope"] = fingerprint
        report["family_identity"] = r.FamilyIdentity
        report["scorer_identity"] = r.ScorerIdentity
        report["input_kind"] = states.InputKind
        report["input_tag"] = if let t = states.Tag {
            t.ToJson() as JsonNode
        } else {
            nil
        }
        report["temperature"] = temperature
        report["slope"] = if method == "platt" {
            JsonValue.Create(slope) as JsonNode
        } else {
            nil
        }
        report["intercept"] = if method == "platt" {
            JsonValue.Create(intercept) as JsonNode
        } else {
            nil
        }
        let provisional = ScopedCalibration(
            family,
            fingerprint,
            binding,
            tag,
            method,
            temperature,
            slope,
            intercept,
            nil,
            false,
            report,
            plattCenter,
            plattCenteredIntercept
        )
        var selected float64? = nil
        if let target = targetAccuracy {
            let p = CalibrationProbabilities(logits, r, provisional)
            let found = ThresholdCalibration.Search(p, targets, target, OperationScope.Token)
            selected = found.Threshold
            report["target_accuracy"] = target
            report["threshold"] = found.Threshold
            report["coverage"] = found.Coverage
            report["answered_accuracy"] = found.Accuracy
            report["answered"] = found.Answered
            report["attainable"] = found.Threshold != nil
            if found.Threshold == nil {
                report["installed"] = false
                report["calibrated"] = false
                return report
            }
        }
        var calibrated = false
        report["report_rows"] = 0
        report["report_ece"] = nil
        report["report_ece_ci95"] = nil
        if body.ContainsKey("report_states") || body.ContainsKey("report_targets") {
            let heldout = Vector(body["report_states"], maxRows: 10000, cancellationToken: OperationScope.Token)
            if !heldout.Plural || heldout.Rows.Length < 2 || StateTagKey(heldout.Tag, heldout.InputKind) != tag {
                throw ContractError(
                    "calibration_report",
                    "Report states require at least two rows and the same state tag"
                )
            }
            if let f = familySnapshot {
                CheckFamilyFeatures(f, heldout.Tag)
            }
            for row in heldout.Rows {
                OperationScope.Check()
                if distinctStates.Contains(CanonicalCalibrationState(row)) {
                    throw ContractError("calibration_report", "Report states must be distinct from fitting states")
                }
            }
            let actual = CalibrationTargets(body["report_targets"], heldout.Rows.Length, r.Labels.Length + 1)
            let p = CalibrationProbabilities(CalibrationLogits(r, heldout.Rows), r, provisional)
            let (ece, ci) = FamilyMath.EceInterval(p, actual)
            report["report_rows"] = heldout.Rows.Length
            report["report_ece"] = ece
            report["report_ece_ci95"] = Js.FromVector64(ci)
            calibrated = heldout.Rows.Length >= minimumRows && ci[1] <= errorBar
        }
        report["calibrated"] = calibrated
        report["additional_report_items_needed"] = Math.Max(0, minimumRows - (Js.Int(report["report_rows"]) ?? 0))
        report["installed"] = true
        let record = ScopedCalibration(
            family,
            fingerprint,
            binding,
            tag,
            method,
            temperature,
            slope,
            intercept,
            selected,
            calibrated,
            report,
            plattCenter,
            plattCenteredIntercept
        )
        using let familyLock = OperationScope.Acquire(familyWriter)
        using let writer = OperationScope.Acquire(calibrationWriter)
        let latest = Registry()
        let current = Resolve(q, "Choice", latest)
        if binding != CurrentBinding(family, latest) || fingerprint != CalibrationScope(q, current, latest) {
            throw ContractError("calibration_family_changed", "Scorer changed while fitting calibration")
        }
        let next = Dictionary[string, CalibrationRecord](latest.Calibrations)
        let nextScoped = Dictionary[string, ScopedCalibration](latest.Scoped)
        nextScoped[ScopedKey(family)] = record
        SaveCalibrations(next, nextScoped)
        writer.Dispose()
        familyLock.Dispose()
        if diagnostics != nil {
            Notify(
                DecisionDiagnostic(
                    "calibration_change",
                    "installed",
                    Hashing.Sha256Hex(family),
                    r.FamilyIdentity,
                    r.ScorerIdentity
                )
            )
        }
        return report.DeepClone().AsObject()
    }

    private func CanonicalCalibrationState(state[]float32) string {
        let normalized = VectorMath.Normalize(state)
        for i in 0 ... normalized.Length {
            if normalized[i] == 0.0F {
                normalized[i] = 0.0F
            }
        }
        return FamilyIdentity.Float32Sha(normalized)
    }

    private func CalibrationTargets(node JsonNode?, count int32, width int32)[]int32 {
        let values = Js.Arr(node) ?? throw ContractError("calibration_labels", "Provide one target index per state")
        if values.Count != count {
            throw ContractError("calibration_labels", "Provide one target index per state")
        }
        let targets = [count]int32
        for i in 0 ... count {
            OperationScope.Check()
            let value = Js.Int(values[i])
            if value == nil || value < 0 || value >= width {
                throw ContractError("calibration_labels", "Target indices must name an option or none")
            }
            targets[i] = value
        }
        return targets
    }

    private func CalibrationLogits(r ResolvedQuestion, states[][]float32)[][]float64 {
        let result = [states.Length][]float64
        for i in 0 ... states.Length {
            OperationScope.Check()
            result[i] = RowLogits(r.Scorer, states[i])
            if result[i].Length != r.Labels.Length + 1 || !VectorMath.IsFinite64(result[i]) {
                throw ContractError("calibration_labels", "Scorer returned invalid logits")
            }
        }
        return result
    }

    private func CalibrationProbabilities(logits[][]float64, r ResolvedQuestion, record ScopedCalibration)[][]float64 {
        let result = [logits.Length][]float64
        for i in 0 ... logits.Length {
            OperationScope.Check()
            result[i] = ScopedProbabilities(logits[i], r, record)
        }
        return result
    }

    // Stores a known temperature for `family`/`kind` (for example one fitted elsewhere).
    public func SetCalibration(
        family string,
        kind string,
        temperature float64,
        cancellationToken CancellationToken = default(CancellationToken)
    ) {
        using let operation = OperationScope.Enter(cancellationToken)
        if !Double.IsFinite(temperature) || temperature <= 0 {
            throw ContractError("calibration_labels", "Calibration temperature must be positive and finite")
        }
        ChangeCalibration(family, kind, temperature)
    }

    public func DeleteCalibration(
        family string,
        kind string = "Choice",
        cancellationToken CancellationToken = default(CancellationToken)
    ) {
        using let operation = OperationScope.Enter(cancellationToken)
        ChangeCalibration(family, kind, nil)
    }

    public func Calibration(family string, kind string = "Choice") float64? {
        lock gate {
            if calibrations.TryGetValue(family + "/" + kind, out let t) {
                let expected = CurrentBinding(family)
                if t.Binding == expected || (t.Binding == nil && !families.ContainsKey(family)) {
                    return t.Temperature
                }
            }

            return nil
        }
    }

    // A report identifies the saved scope; applicability still depends on the served question and input tag.
    public func ScopedCalibrationReport(
        family string,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject? {
        using let operation = OperationScope.Enter(cancellationToken)
        lock gate {
            OperationScope.Check()
            if scopedCalibrations.TryGetValue(ScopedKey(family), out let record) &&
                record.Binding == CurrentBinding(family) {
                let report = record.Report.DeepClone().AsObject()
                report["applicability"] = "requires matching question, scorer and input tag"
                return report
            }
            return nil
        }
    }

    private func BindingForFamily(family IFamily, identity string?) string {
        if FamilySnapshot.IsBuiltin(family) {
            if let id = identity {
                return "family:" + id + ":generic:" + genericConfiguration
            }
        }
        return "runtime:" + Guid.NewGuid().ToString("N")
    }

    // Bindings describe the private model snapshots, not caller-owned arrays.
    private func CurrentBinding(family string, snapshot DecisionRegistry? = nil) string {
        let bindings = if let s = snapshot {
            s.Bindings
        } else {
            familyBindings
        }
        if bindings.TryGetValue(family, out let binding) {
            return binding
        }
        return genericBinding
    }

    private func CalculateGenericConfiguration(head CosineAbstentionHead) string {
        let content = JsonObject()
        content["format"] = "hyperplane-generic-configuration-v2"
        content["head"] = FamilyIdentity.GenericHead(head)
        content["choice_temperature"] = GenericTemperature
        content["embedding_profile"] = FamilyIdentity.EmbeddingProfile(Profile)
        if let identity = ActualReaderIdentity() {
            content["reader_identity"] = identity.ToJson()
            if !identity.Complete {
                content["incomplete_reader_namespace"] = incompleteReaderNamespace
            }
        }
        return Hashing.Sha256Hex(CanonicalJson.Serialize(content))
    }

    private func ChangeCalibration(family string, kind string, value float64?, expectedBinding string? = nil) {
        using let familyLock = OperationScope.Acquire(familyWriter)
        using let writer = OperationScope.Acquire(calibrationWriter)
        let key = family + "/" + kind
        var next = Dictionary[string, CalibrationRecord]()
        var binding = ""
        lock gate {
            next = Dictionary[string, CalibrationRecord](calibrations)
            binding = CurrentBinding(family)
            if let expected = expectedBinding {
                if expected != binding {
                    throw ContractError("calibration_family_changed", "Family changed while fitting calibration")
                }
            }
        }
        if let t = value {
            next[key] = CalibrationRecord(t, binding)
        } else {
            next.Remove(key)
        }
        var nextScoped Dictionary[string, ScopedCalibration]
        lock gate {
            nextScoped = Dictionary[string, ScopedCalibration](scopedCalibrations)
        }
        if value == nil && (kind == "Choice" || kind == "IndexApply") {
            nextScoped.Remove(ScopedKey(family))
        }
        SaveCalibrations(next, nextScoped)
        writer.Dispose()
        familyLock.Dispose()
        if diagnostics != nil {
            Notify(
                DecisionDiagnostic(
                    "calibration_change",
                    if value == nil {
                        "deleted"
                    } else {
                        "installed"
                    },
                    Hashing.Sha256Hex(family)
                )
            )
        }
    }

    private func SaveCalibrations(
        next Dictionary[string, CalibrationRecord],
        nextScoped Dictionary[string, ScopedCalibration]
    ) {
        if let path = calibrationPath {
            let o = JsonObject()
            let records = JsonObject()
            o["version"] = 2
            o["records"] = records
            let scoped = JsonObject()
            o["scoped"] = scoped
            for kv in next {
                OperationScope.Check()
                if let binding = kv.Value.Binding {
                    let record = JsonObject()
                    record["temperature"] = kv.Value.Temperature
                    record["binding"] = binding
                    records[kv.Key] = record
                } else {
                    records[kv.Key] = kv.Value.Temperature
                }
            }
            for kv in nextScoped {
                OperationScope.Check()
                scoped[kv.Key] = WriteScopedCalibration(kv.Value)
            }
            let pending = path + "." + Guid.NewGuid().ToString("N") + ".pending"
            try {
                File.WriteAllText(pending, Js.Write(o, false, true) + "\n")
                lock gate {
                    OperationScope.Check()
                    File.Move(pending, path, true)
                    calibrations = next
                    scopedCalibrations = nextScoped
                    PublishRegistry()
                }
            } finally {
                File.Delete(pending)
            }
        } else {
            lock gate {
                OperationScope.Check()
                calibrations = next
                scopedCalibrations = nextScoped
                PublishRegistry()
            }
        }
    }

    private func ScopedKey(family string) string {
        return CanonicalJson.Sha256(Js.FromStrings([]string{family, "Choice"}))
    }

    private func WriteScopedCalibration(record ScopedCalibration) JsonObject {
        let o = JsonObject()
        o["family"] = record.Family
        o["scope"] = record.Scope
        o["binding"] = record.Binding
        o["state_tag"] = record.StateTag
        o["method"] = record.Method
        o["temperature"] = record.Temperature
        o["slope"] = record.Slope
        o["intercept"] = record.Intercept
        if record.Method == "platt" {
            if let c = record.Center, let ci = record.CenteredIntercept {
                o["center"] = c
                o["centered_intercept"] = ci
            }
        }
        o["threshold"] = record.Threshold
        o["calibrated"] = record.Calibrated
        o["report"] = Js.Clone(record.Report)
        return o
    }

    private func ReadScopedCalibration(node JsonNode?) ScopedCalibration {
        let o = Js.Obj(node) ?? throw InvalidDataException("Invalid scoped calibration")
        let family = Js.Str(o["family"]) ?? throw InvalidDataException("Invalid calibration family")
        let fingerprint = Js.Str(o["scope"]) ?? throw InvalidDataException("Invalid calibration scope")
        let binding = Js.Str(o["binding"]) ?? throw InvalidDataException("Invalid calibration binding")
        let stateTag = Js.Str(o["state_tag"]) ?? throw InvalidDataException("Invalid calibration state tag")
        let method = Js.Str(o["method"]) ?? throw InvalidDataException("Invalid calibration method")
        let temperature = Js.Num(o["temperature"]) ?? throw InvalidDataException("Invalid calibration temperature")
        let slope = Js.Num(o["slope"]) ?? throw InvalidDataException("Invalid Platt slope")
        let intercept = Js.Num(o["intercept"]) ?? throw InvalidDataException("Invalid Platt intercept")
        let threshold = Js.Num(o["threshold"])
        let calibrated = Js.Bool(o["calibrated"]) ?? throw InvalidDataException("Invalid calibration flag")
        let report = Js.Obj(o["report"]) ?? throw InvalidDataException("Invalid calibration report")
        if !FamilyIdentity.IsSha256(fingerprint) ||
            binding.Length == 0 ||
            (method != "platt" && method != "temperature" && method != "none") ||
            !Double.IsFinite(temperature) || temperature <= 0 || !Double.IsFinite(slope) || !Double.IsFinite(
            intercept
        ) ||
            (
            !Js.IsNull(o["threshold"]) &&
                (threshold == nil || !Double.IsFinite(threshold) || threshold < 0 || threshold > 1)
        ) {
            throw InvalidDataException("Invalid scoped calibration parameters")
        }
        let minimumRows = Js.Int(report["calibration_minimum_report_rows"]) ?? -1
        let errorBar = Js.Num(report["calibration_error_bar"]) ?? Double.NaN
        let reportRows = Js.Int(report["report_rows"]) ?? -1
        let inputKind = Js.Str(report["input_kind"]) ?? ""
        let inputIdentity = JsonObject()
        inputIdentity["kind"] = inputKind
        inputIdentity["tag"] = Js.Clone(report["input_tag"])
        if minimumRows < 1 || minimumRows > 1000000 || !Double.IsFinite(errorBar) ||
            errorBar < 0 ||
            errorBar > 1 ||
            reportRows < 0 ||
            Js.Str(report["scope"]) != fingerprint || Js.Str(report["family"]) != family || Js.Str(
            report["method"]
        ) != method ||
            Js.Bool(report["calibrated"]) != calibrated || Js.Bool(report["installed"]) != true || Js.Num(
            report["temperature"]
        ) != temperature ||
            (inputKind != "text" && inputKind != "vector") ||
            CanonicalJson.Serialize(inputIdentity) != stateTag {
            throw InvalidDataException("Invalid scoped calibration report")
        }
        if method == "platt" && (Js.Num(report["slope"]) != slope || Js.Num(report["intercept"]) != intercept) {
            throw InvalidDataException("Invalid Platt report")
        }
        var center float64? = nil
        var centeredIntercept float64? = nil
        if o.ContainsKey("center") || o.ContainsKey("centered_intercept") {
            if method != "platt" {
                throw InvalidDataException("Invalid Platt centering parameters")
            }
            guard let c = Js.Num(Js.Get(o, "center")), let ci = Js.Num(Js.Get(o, "centered_intercept")) else {
                throw InvalidDataException("Invalid Platt centering parameters")
            }
            if !Double.IsFinite(c) || !Double.IsFinite(ci) {
                throw InvalidDataException("Invalid Platt centering parameters")
            }
            let expectedIntercept = if slope == 0.0 {
                ci
            } else {
                ci - slope * c
            }
            if !Double.IsFinite(expectedIntercept) || expectedIntercept != intercept {
                throw InvalidDataException("Invalid Platt centering parameters")
            }
            center = c
            centeredIntercept = ci
        }
        if threshold != nil && Js.Num(report["threshold"]) != threshold {
            throw InvalidDataException("Invalid threshold report")
        }
        if calibrated {
            let ci = Js.Vector64(report["report_ece_ci95"])
            if reportRows < minimumRows || ci == nil || ci.Length != 2 || !VectorMath.IsFinite64(ci) ||
                ci[0] < 0 ||
                ci[1] < ci[0] ||
                ci[1] > errorBar {
                throw InvalidDataException("Invalid calibrated flag")
            }
        }
        return ScopedCalibration(
            family,
            fingerprint,
            binding,
            stateTag,
            method,
            temperature,
            slope,
            intercept,
            threshold,
            calibrated,
            report.DeepClone().AsObject(),
            center,
            centeredIntercept
        )
    }

    private func StateTagKey(tag VectorTag?, inputKind string) string {
        let identity = JsonObject()
        identity["kind"] = inputKind
        identity["tag"] = if let t = tag {
            t.ToJson() as JsonNode
        } else {
            nil
        }
        return CanonicalJson.Serialize(identity)
    }

    // The fingerprint describes the actual selected scorer, not merely the requested family.
    private func CalibrationScope(
        question JsonObject,
        resolved ResolvedQuestion,
        snapshot DecisionRegistry? = nil
    ) string {
        var definition = question
        if let handle = Js.Str(Js.Get(question, "question_ref")) {
            let entries = if let s = snapshot {
                s.Questions
            } else {
                questions
            }
            definition = entries[handle].Definition
        }
        let content = JsonObject()
        content["format"] = "hyperplane-choice-calibration-scope-v1"
        content["binding"] = CurrentBinding(Js.Str(Js.Get(question, "family")) ?? "", snapshot)
        content["scorer_type"] = resolved.ScorerType
        content["scorer_identity"] = resolved.ScorerIdentity
        content["temperature"] = resolved.Temperature
        content["labels"] = Js.FromStrings(resolved.Labels)
        content["question"] = Js.FromVector(resolved.Question)
        content["options"] = Js.Clone(definition["options"])
        content["input_semantics"] = Js.Clone(definition["_calibration_semantics"])
        return CanonicalJson.Sha256(content)
    }

    private func SnapshotCalibration(snapshot DecisionRegistry, family string, kind string) float64? {
        if snapshot.Calibrations.TryGetValue(family + "/" + kind, out let record) {
            if record.Binding == CurrentBinding(family, snapshot) ||
                (record.Binding == nil && !snapshot.Families.ContainsKey(family)) {
                return record.Temperature
            }
        }
        return nil
    }

    private func TemperatureFor(family string, kind string, snapshot DecisionRegistry? = nil) float64 {
        if AllowUnboundCalibration {
            if let s = snapshot {
                return SnapshotCalibration(s, family, kind) ?? GenericTemperature
            }
            return Calibration(family, kind) ?? GenericTemperature
        }
        return GenericTemperature
    }
}
