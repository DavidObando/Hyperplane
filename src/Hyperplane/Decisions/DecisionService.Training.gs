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
    private func RegisterPointwise(
        name string,
        body JsonObject,
        seed int64,
        tag VectorTag?,
        minimumRows int32,
        errorBar float64
    ) JsonObject {
        for kv in body {
            if kv.Key != "objective" &&
                kv.Key != "form" &&
                kv.Key != "examples" &&
                kv.Key != "seed" &&
                kv.Key != "tag" &&
                kv.Key != "calibration_minimum_report_rows" &&
                kv.Key != "calibration_error_bar" {
                throw ContractError("family_fields", "Unsupported pointwise field '${kv.Key}'")
            }
        }
        if body.ContainsKey("form") && Js.Str(body["form"]) != "linear" {
            throw ContractError("family_form", "Pointwise families use form linear")
        }
        guard let examples = Js.Arr(body["examples"]) else {
            throw ContractError("family_examples", "Provide pointwise examples")
        }
        if examples.Count < 6 || examples.Count > 10000 || int64(examples.Count) * int64(Dimensions) > 4000000L {
            throw ContractError(
                "family_examples",
                "Provide 6..10000 pointwise rows with at most 4000000 total dimensions"
            )
        }
        let contexts = [examples.Count][]float32
        let candidates = [examples.Count][]float32
        let labels = [examples.Count]int32
        let groups = [examples.Count]string
        for i in 0 ... examples.Count {
            OperationScope.Check()
            guard let row = Js.Obj(examples[i]), let group = Js.Str(row["group_id"]) else {
                throw ContractError(
                    "family_examples",
                    "Every pointwise example needs context, candidate, outcome and group_id"
                )
            }
            for kv in row {
                if kv.Key != "context" && kv.Key != "candidate" && kv.Key != "outcome" && kv.Key != "group_id" {
                    throw ContractError("family_examples", "Unknown pointwise example field '${kv.Key}'")
                }
            }
            let context = VectorForFeatures(row["context"], nil, 1, OperationScope.Token, tag)
            let candidate = VectorForFeatures(row["candidate"], nil, 1, OperationScope.Token, tag)
            CheckFeatureTags(tag, context.Tag)
            CheckFeatureTags(tag, candidate.Tag)
            if context.Plural || candidate.Plural || context.InputKind != "vector" || candidate.InputKind != "vector" {
                throw ContractError("family_examples", "Pointwise examples require single numeric vectors")
            }
            contexts[i] = context.Rows[0]
            candidates[i] = candidate.Rows[0]
            let outcome = Js.Int(row["outcome"])
            if outcome == nil || (outcome != 0 && outcome != 1) || Js.Bool(row["outcome"]) != nil {
                throw ContractError("family_examples", "Pointwise outcome must be integer 0 or 1")
            }
            labels[i] = outcome
            groups[i] = group
        }
        let result = PointwiseFamily.Fit(
            name,
            tag ?? TextTag,
            contexts,
            candidates,
            labels,
            groups,
            seed,
            minimumRows,
            errorBar
        )
        result.Report["embedding_profile"] = FamilyIdentity.EmbeddingProfile(Profile)
        result.MarkFitted()
        CommitFamily(result)
        let report = PublicReport(result.Report)
        report["identity"] = result.Identity
        return report
    }

    // Trains and commits a family from a `PUT /families/{name}` body; returns the fitting report.
    // Choice bodies: `examples` ([{state, label, group_id?, weight?}]), `options` ([{label, vector}]), `instructions_vec`,
    // optional `form` (residual|linear), `seed`, `split`, `cv`, `class_weight`. Regression bodies:
    // `objective: "regress"`, `examples` + `target` or `from_store` (index or outcome-store handle) + `target`,
    // optional `form` (ridge|kernel_ridge), `seed`, `split`, `cv`, `alphas`, `prompt`, `inputs`.
    // Pointwise bodies: `objective: "pointwise"`, `examples` ([{context, candidate, outcome, group_id}]).
    public func RegisterFamily(
        name string,
        body JsonObject,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        var fitOptions FitOptions? = nil
        if body.ContainsKey("max_degree_of_parallelism") {
            let degree = Js.Int(body["max_degree_of_parallelism"])
            if degree == nil || degree == 0 || degree < -1 || Js.Bool(body["max_degree_of_parallelism"]) != nil {
                throw ContractError("family_cv", "max_degree_of_parallelism must be -1 or a positive integer")
            }
            fitOptions = FitOptions(degree)
        }
        if name.Length < 1 || name.Length > 128 {
            throw ContractError("family_name", "Family name must contain 1..128 characters")
        }
        var seed = 0L
        if body.ContainsKey("seed") {
            guard let value = Js.Int64(body["seed"]) else {
                throw ContractError("family_seed", "seed must be a finite int64 integer")
            }
            seed = value
        }
        let objective = Js.Str(Js.Get(body, "objective")) ?? "choice"
        if body.ContainsKey("reader_identity") && objective != "choice" {
            throw ContractError("reader_identity", "reader_identity is supported only for choice families")
        }
        var assertedReader ReaderIdentity? = nil
        if body.ContainsKey("reader_identity") {
            guard let identity = Js.Obj(body["reader_identity"]) else {
                throw ContractError("reader_identity", "reader_identity must be a complete ReaderIdentity object")
            }
            let expectedKeys = HashSet[string](
                []string{
                    "model_digest",
                    "pooling",
                    "dimensions",
                    "backend",
                    "device",
                    "context",
                    "batch_size",
                    "truncation",
                    "prompt_prefix",
                    "add_special_tokens",
                    "complete",
                    "backend_configuration"
                }
            )
            for key in[]string{
                "model_digest",
                "pooling",
                "dimensions",
                "backend",
                "device",
                "context",
                "batch_size",
                "truncation",
                "prompt_prefix",
                "add_special_tokens",
                "complete"
            } {
                if !identity.ContainsKey(key) {
                    throw ContractError("reader_identity", "reader_identity is missing '$key'")
                }
            }
            for kv in identity {
                if !expectedKeys.Contains(kv.Key) {
                    throw ContractError("reader_identity", "Unknown reader_identity field '${kv.Key}'")
                }
            }
            if Js.Str(identity["model_digest"]) == nil || Js.Str(identity["pooling"]) == nil || Js.Int(
                identity["dimensions"]
            ) == nil ||
                Js.Str(identity["backend"]) == nil || Js.Str(identity["device"]) == nil || Js.Int(
                identity["context"]
            ) == nil ||
                Js.Int(identity["batch_size"]) == nil || Js.Str(identity["truncation"]) == nil || Js.Str(
                identity["prompt_prefix"]
            ) == nil ||
                Js.Bool(identity["add_special_tokens"]) == nil || Js.Bool(identity["complete"]) != true {
                throw ContractError("reader_identity", "reader_identity must be a complete ReaderIdentity object")
            }
            if identity.ContainsKey("backend_configuration") && Js.Str(identity["backend_configuration"]) == nil &&
                !Js.IsNull(identity["backend_configuration"]) {
                throw ContractError("reader_identity", "backend_configuration must be a string or null")
            }
            let parsed = ReaderIdentity(
                Js.Str(identity["model_digest"])!!,
                Js.Str(identity["pooling"])!!,
                Js.Int(identity["dimensions"])!!,
                Js.Str(identity["backend"]),
                Js.Str(identity["device"]),
                Js.Int(identity["context"]),
                Js.Int(identity["batch_size"]),
                Js.Str(identity["truncation"])!!,
                Js.Str(identity["prompt_prefix"])!!,
                Js.Bool(identity["add_special_tokens"])!!,
                Js.Str(identity["backend_configuration"])
            )
            if !parsed.Complete || parsed.Dimensions != Dimensions {
                throw ContractError(
                    "reader_identity",
                    "reader_identity must be complete and match the service dimensions"
                )
            }
            assertedReader = parsed
        }
        let minimumReportRows = if body.ContainsKey("calibration_minimum_report_rows") {
            Js.Int(body["calibration_minimum_report_rows"]) ?? -1
        } else {
            500
        }
        let calibrationErrorBar = if body.ContainsKey("calibration_error_bar") {
            Js.Num(body["calibration_error_bar"]) ?? Double.NaN
        } else {
            0.05
        }
        FamilyMath.CheckCalibrationCriteria(minimumReportRows, calibrationErrorBar)
        let featureTag = if body.ContainsKey("tag") {
            FeatureTag(body["tag"]) ?? throw ContractError("vector_tag", "Invalid features tag")
        } else {
            nil
        }
        if objective == "regress" {
            return RegisterRegression(name, body, seed, featureTag, minimumReportRows, calibrationErrorBar)
        }
        if objective == "pointwise" {
            return RegisterPointwise(name, body, seed, featureTag, minimumReportRows, calibrationErrorBar)
        }
        if objective != "choice" {
            throw ContractError("family_objective", "Use objective choice, pointwise or regress")
        }
        if !body.ContainsKey("examples") || !body.ContainsKey("options") || !body.ContainsKey("instructions_vec") {
            throw ContractError("family_fields", "Provide examples, options and instructions_vec")
        }
        let form = Js.Str(Js.Get(body, "form")) ?? "residual"
        if form != "residual" && form != "linear" {
            throw ContractError("family_form", "Choice families use form residual or linear")
        }
        guard let examples = Js.Arr(body["examples"]) else {
            throw ContractError("family_examples", "Register 10..100000 labeled examples")
        }
        if examples.Count < 10 || examples.Count > 100000 {
            throw ContractError("family_examples", "Register 10..100000 labeled examples")
        }
        guard let options = Js.Arr(body["options"]) else {
            throw ContractError("family_options", "Provide 2..256 labeled option vectors")
        }
        if options.Count < 2 || options.Count > 256 {
            throw ContractError("family_options", "Provide 2..256 labeled option vectors")
        }
        let labels = [options.Count]string
        let optionVectors = [options.Count][]float32
        let optionTexts = [options.Count]string
        var anyOptionText = false
        var embeddedReader ReaderIdentity? = nil
        var allTextReadersKnown = true
        let lookup = Dictionary[string, int32]()
        for i in 0 ... options.Count {
            guard let option = Js.Obj(options[i]) else {
                throw ContractError("family_examples", "Each option needs a label and a vector")
            }
            if !option.ContainsKey("label") || !option.ContainsKey("vector") {
                throw ContractError("family_examples", "Each option needs a label and a vector")
            }
            labels[i] = IdText(option["label"])
            let optionState = Vector(option["vector"])
            TrackReaderIdentity(optionState, assertedReader, ref embeddedReader, ref allTextReadersKnown)
            optionVectors[i] = Single(optionState)
            optionTexts[i] = InputText(option["vector"]) ?? ""
            anyOptionText = anyOptionText || optionTexts[i].Length > 0
            lookup[labels[i]] = i
        }
        FamilyMath.CheckLabels(labels, "family_examples")
        let rows = [examples.Count][]float64
        let originalTexts = [examples.Count]string
        var trainingInputKind = ""
        let target = [examples.Count]int32
        let exampleWeights = [examples.Count]float64
        var totalWeight = 0.0
        var grouped = false
        for e in examples {
            if let o = Js.Obj(e) {
                if o.ContainsKey("group_id") {
                    grouped = true
                }
            }
        }
        let groups = if grouped {
            [examples.Count]string
        } else {
            nil
        }
        let pendingTextIndices = List[int32]()
        let pendingTexts = List[string]()
        for i in 0 ... examples.Count {
            guard let example = Js.Obj(examples[i]) else {
                throw ContractError("family_examples", "Each example needs a state and a label")
            }
            if !example.ContainsKey("state") || !example.ContainsKey("label") {
                throw ContractError("family_examples", "Each example needs a state and a label")
            }
            for kv in example {
                if kv.Key != "state" && kv.Key != "label" && kv.Key != "group_id" && kv.Key != "weight" {
                    throw ContractError("family_examples", "Unknown choice example field '${kv.Key}'")
                }
            }
            let weight = if example.ContainsKey("weight") {
                Js.Num(example["weight"]) ?? Double.NaN
            } else {
                1.0
            }
            if !Double.IsFinite(weight) || weight <= 0.0 {
                throw ContractError("family_examples", "Example weight must be a positive finite number")
            }
            exampleWeights[i] = weight
            totalWeight += weight
            if !Double.IsFinite(totalWeight) || totalWeight > 100000000.0 {
                throw ContractError("family_examples", "Total example weight must not exceed 100000000")
            }
            let label = IdText(example["label"])
            if !lookup.ContainsKey(label) {
                throw ContractError("family_examples", "Example label '$label' is not an option label")
            }
            target[i] = lookup[label]
            let stateNode = example["state"]
            let directText = if featureTag == nil {
                TryDirectText(stateNode)
            } else {
                nil
            }
            if let text = directText {
                if text.Length < 1 || text.Length > MaximumTextLength {
                    throw ContractError("text_length", "Texts must contain 1..32768 UTF-16 code units")
                }
                pendingTextIndices.Add(i)
                pendingTexts.Add(text)
                originalTexts[i] = text
                if trainingInputKind.Length == 0 {
                    trainingInputKind = "text"
                }
                if trainingInputKind != "text" {
                    trainingInputKind = "mixed"
                }
            } else {
                let state = VectorForFeatures(stateNode, nil, 512, OperationScope.Token, featureTag)
                TrackReaderIdentity(state, assertedReader, ref embeddedReader, ref allTextReadersKnown)
                CheckFeatureTags(featureTag, state.Tag)
                let original = Single(state)
                originalTexts[i] = InputText(stateNode) ?? ""
                let rowKind = if InputText(stateNode) != nil {
                    "text"
                } else {
                    "vector"
                }
                if trainingInputKind.Length == 0 {
                    trainingInputKind = rowKind
                }
                if trainingInputKind != rowKind {
                    trainingInputKind = "mixed"
                }
                rows[i] = ToDouble(original)
            }
            if let g = groups {
                guard let id = Js.Str(Js.Get(example, "group_id")) else {
                    throw ContractError("family_examples", "Provide a string group_id for every grouped example")
                }
                g[i] = id
            }
        }
        if pendingTexts.Count > 0 {
            let batch = ReadEmbeddingBatch(pendingTexts.ToArray(), false, OperationScope.Token)
            let batchState = StateValue(EmbeddingInformation.Vectors(batch.Rows), true)
            batchState.InputKind = "text"
            batchState.ReaderIdentity = batch.Reader
            TrackReaderIdentity(batchState, assertedReader, ref embeddedReader, ref allTextReadersKnown)
            for k in 0 ... pendingTextIndices.Count {
                rows[pendingTextIndices[k]] = ToDouble(batch.Rows[k].Vector)
            }
        }
        let questionState = Vector(body["instructions_vec"])
        TrackReaderIdentity(questionState, assertedReader, ref embeddedReader, ref allTextReadersKnown)
        let question = Single(questionState)
        let split = SplitOf(Js.Get(body, "split"), examples.Count, true)
        var folds = 5
        var maxEpochs = 24
        if let cvNode = Js.Get(body, "cv") {
            if !Js.IsNull(cvNode) {
                guard let cv = Js.Obj(cvNode) else {
                    throw ContractError("family_cv", "cv must be {\"folds\": 2..20, \"max_epochs\": 1..100}")
                }
                for kv in cv {
                    if kv.Key != "folds" && kv.Key != "max_epochs" {
                        throw ContractError("family_cv", "cv must be {\"folds\": 2..20, \"max_epochs\": 1..100}")
                    }
                }
                folds = Js.Int(Js.Get(cv, "folds")) ??
                    (
                    if cv.ContainsKey("folds") {
                        -1
                    } else {
                        5
                    }
                )
                maxEpochs = Js.Int(Js.Get(cv, "max_epochs")) ??
                    (
                    if cv.ContainsKey("max_epochs") {
                        -1
                    } else {
                        24
                    }
                )
                if folds < 2 || folds > 20 || maxEpochs < 1 || maxEpochs > 100 {
                    throw ContractError("family_cv", "cv must be {\"folds\": 2..20, \"max_epochs\": 1..100}")
                }
            }
        }
        let normalized = [rows.Length][]float64
        for i in 0 ... rows.Length {
            OperationScope.Check()
            normalized[i] = Unit64Of(rows[i])
        }
        let observations = ChoiceExamples(
            rows,
            normalized,
            target,
            exampleWeights,
            originalTexts,
            groups,
            split,
            form == "residual"
        )
        let weights = observations.Weights
        var weightReport JsonNode? = nil
        if let cw = Js.Get(body, "class_weight") {
            if Js.Str(cw) == "balanced" {
                let totals = [labels.Length]float64
                var sum = 0.0
                for i in 0 ... weights.Length {
                    totals[observations.Labels[i]] += weights[i]
                    sum += weights[i]
                }
                var classCount = 0
                for total in totals {
                    if total > 0.0 {
                        classCount += 1
                    }
                }
                for i in 0 ... weights.Length {
                    let classTotal = totals[observations.Labels[i]]
                    let multiplier = sum / (float64(classCount) * classTotal)
                    weights[i] = if Double.IsFinite(multiplier) {
                        weights[i] * multiplier
                    } else {
                        (weights[i] / classTotal) * (sum / float64(classCount))
                    }
                }
                weightReport = JsonValue.Create("balanced")
            } else if let weightMap = Js.Obj(cw) {
                let byClass = Dictionary[int32, float64]()
                for kv in weightMap {
                    let w = Js.Num(kv.Value)
                    if !lookup.ContainsKey(kv.Key) || w == nil || !(w > 0) || !Double.IsFinite(w) {
                        throw ContractError(
                            "family_class_weight",
                            "class_weight must be \"balanced\" or {label: positive weight}"
                        )
                    }
                    byClass[lookup[kv.Key]] = w
                }
                for i in 0 ... weights.Length {
                    weights[i] *= byClass.GetValueOrDefault(observations.Labels[i], 1.0)
                }
                weightReport = Js.Clone(weightMap)
            } else if !Js.IsNull(cw) {
                throw ContractError(
                    "family_class_weight",
                    "class_weight must be \"balanced\" or {label: positive weight}"
                )
            }
        }
        var effectiveTotal = 0.0
        for weight in weights {
            effectiveTotal += weight
            if !Double.IsFinite(weight) || weight <= 0.0 || !Double.IsFinite(effectiveTotal) ||
                effectiveTotal > 100000000.0 {
                throw ContractError("family_examples", "Effective weights must be positive and total at most 100000000")
            }
        }
        let trainingDigest = FamilyIdentity.ChoiceTraining(
            observations.Raw,
            observations.Labels,
            weights,
            observations.Groups,
            observations.Texts,
            if anyOptionText {
                optionTexts
            } else {
                nil
            },
            InputText(body["instructions_vec"])
        )
        let family IChoiceFamily = if form == "linear" {
            LinearChoiceFamily.Fit(
                name,
                featureTag ?? TextTag,
                observations.Vectors,
                observations.Labels,
                labels,
                optionVectors,
                seed,
                observations.Split,
                observations.FitGroups,
                folds,
                weights,
                weightReport,
                minimumReportRows: minimumReportRows,
                calibrationErrorBar: calibrationErrorBar,
                fitOptions: fitOptions
            )
        } else {
            FitResidual(
                name,
                featureTag ?? TextTag,
                observations.Vectors,
                observations.Labels,
                labels,
                optionVectors,
                question,
                seed,
                observations.Split,
                observations.FitGroups,
                folds,
                maxEpochs,
                weights,
                weightReport,
                minimumReportRows,
                calibrationErrorBar,
                fitOptions
            )
        }
        family.Report["training_sha256"] = trainingDigest
        if observations.StateGrouped {
            let settings = family.Report["settings"]!!.AsObject()
            let chosen = Js.Str(settings["chosen_by"])!!
            let grouping = if observations.Groups != nil {
                " grouped by normalized state and group_id"
            } else {
                " grouped by normalized state"
            }
            settings["chosen_by"] = chosen.Replace(" grouped by group_id", grouping)
        }
        family.Report["calibration_input_kind"] = trainingInputKind
        family.Report["embedding_profile"] = FamilyIdentity.EmbeddingProfile(Profile)
        if let asserted = assertedReader {
            family.Report["reader_identity"] = asserted.ToJson()
            family.Report["reader_identity_source"] = "caller_asserted"
        }
        if trainingInputKind != "vector" || anyOptionText || InputText(body["instructions_vec"]) != nil {
            if assertedReader == nil {
                if allTextReadersKnown {
                    if let identity = embeddedReader {
                        family.Report["reader_identity"] = identity.ToJson()
                    }
                }
            }
        }
        if let linear = family as LinearChoiceFamily {
            linear.MarkFitted()
        }
        if let residual = family as ResidualChoiceFamily {
            residual.MarkFitted()
        }
        CommitFamily(family)
        let report = PublicReport(family.Report)
        report["identity"] = family.Identity
        return report
    }

    private func RegisterRegression(
        name string,
        body JsonObject,
        seed int64,
        featureTag VectorTag?,
        minimumReportRows int32,
        calibrationErrorBar float64
    ) JsonObject {
        let form = Js.Str(Js.Get(body, "form")) ?? "ridge"
        if form != "ridge" && form != "kernel_ridge" {
            throw ContractError("family_form", "Regression families support form ridge or kernel_ridge")
        }
        var folds = 5
        var repeats = 3
        if let cv = Js.Obj(Js.Get(body, "cv")) {
            folds = BoundedInteger(cv, "folds", 5, 2, 20)
            repeats = BoundedInteger(cv, "repeats", 3, 1, 10)
        } else if body.ContainsKey("cv") {
            throw ContractError("family_cv", "cv must be an object")
        }
        let alphas = RegressionGrid(body, "alphas")
        let gammas = RegressionGrid(body, "gammas")
        let scales = RegressionGrid(body, "scales")
        if let prompt = Js.Str(Js.Get(body, "prompt")) {
            if prompt != Profile.Prompt {
                throw ContractError("embed_prompt", "This reader embeds with the ${Profile.Prompt} prompt only")
            }
        }
        var inputs[]string = [0]string
        if let names = Js.Arr(Js.Get(body, "inputs")) {
            let list = List[string]()
            for n in names {
                guard let text = Js.Str(n) else {
                    throw ContractError("family_inputs", "inputs must be distinct names from log_words, log_chars")
                }
                list.Add(text)
            }
            inputs = list.ToArray()
        }
        let textOnly = inputs.Length > 0
        if textOnly && featureTag != nil {
            throw ContractError("family_inputs", "Text inputs cannot be used with features")
        }
        let fromStore = Js.Str(Js.Get(body, "from_store"))
        let examplesNode = Js.Get(body, "examples")
        let hasExamples = examplesNode != nil && !Js.IsNull(examplesNode)
        if textOnly && fromStore != nil {
            throw ContractError("family_inputs", "prompt and inputs need text states; register from examples")
        }
        if hasExamples == (fromStore != nil) {
            throw ContractError("family_examples", "Provide either examples or from_store")
        }
        let targetName = Js.Str(Js.Get(body, "target"))
        var values[][]float64 = [0][]float64
        var y[]float64 = [0]float64
        var texts[]?string = nil
        var anyReaderText = false
        var indexReaderIdentity ReaderIdentity? = nil
        var fromTextIndex = false
        let source = JsonObject()
        if hasExamples {
            guard let field = targetName else {
                throw ContractError("family_target", "Name the numeric target field")
            }
            guard let examples = Js.Arr(examplesNode) else {
                throw ContractError("family_examples", "Register 10..1000000 examples")
            }
            if examples.Count < 10 || examples.Count > 1000000 {
                throw ContractError("family_examples", "Register 10..1000000 examples")
            }
            CheckRegressionRows(form, examples.Count)
            values = [examples.Count][]float64
            y = [examples.Count]float64
            let collected = [examples.Count]string
            let pendingRegIndices = List[int32]()
            let pendingRegTexts = List[string]()
            for i in 0 ... examples.Count {
                guard let example = Js.Obj(examples[i]) else {
                    throw ContractError("family_examples", "Each example needs a state and a numeric '$field'")
                }
                for kv in example {
                    if kv.Key != "state" && kv.Key != field {
                        throw ContractError("family_examples", "Unknown regression example field '${kv.Key}'")
                    }
                }
                guard let value = Js.Num(Js.Get(example, field)) else {
                    throw ContractError("family_examples", "Each example needs a state and a numeric '$field'")
                }
                y[i] = value
                let stateNode = Js.Get(example, "state")
                collected[i] = InputText(stateNode) ?? ""
                anyReaderText = anyReaderText || InputText(stateNode) != nil
                if textOnly {
                    let text = Js.Str(stateNode) ?? Js.Str(Js.Get(Js.Obj(stateNode) ?? JsonObject(), "text"))
                    guard let t = text else {
                        throw ContractError(
                            "family_state",
                            "This family answers from text; send the text so it can be embedded with the family's prompt"
                        )
                    }
                    collected[i] = t
                } else if featureTag == nil && TryDirectText(stateNode) != nil {
                    let t = TryDirectText(stateNode)!!
                    if t.Length < 1 || t.Length > MaximumTextLength {
                        throw ContractError("text_length", "Texts must contain 1..32768 UTF-16 code units")
                    }
                    pendingRegIndices.Add(i)
                    pendingRegTexts.Add(t)
                } else {
                    let state = VectorForFeatures(stateNode, nil, 1, OperationScope.Token, featureTag)
                    CheckFeatureTags(featureTag, state.Tag)
                    values[i] = ToDouble(Single(state))
                }
            }
            if textOnly {
                let embedded = Embed(collected)
                for i in 0 ... embedded.Length {
                    values[i] = ToDouble(embedded[i])
                }
            } else if pendingRegTexts.Count > 0 {
                let embedded = Embed(pendingRegTexts.ToArray())
                for k in 0 ... pendingRegIndices.Count {
                    values[pendingRegIndices[k]] = ToDouble(embedded[k])
                }
            }
            texts = collected
            source["kind"] = "examples"
            source["rows"] = y.Length
            source["target"] = field
        } else {
            let handle = fromStore!!
            var entry IndexEntry? = nil
            lock gate {
                if indexes.TryGetValue(handle, out let found) {
                    entry = found
                }
            }
            if let index = entry {
                fromTextIndex = index.InputKind == "text"
                indexReaderIdentity = index.ReaderIdentity
                CheckFeatureTags(featureTag, index.Tag)
                CheckRegressionRows(form, index.Vectors.Length)
                guard let outcomes = index.Outcomes else {
                    throw ContractError("family_store", "The index has no outcomes")
                }
                y = [outcomes.Count]float64
                for i in 0 ... outcomes.Count {
                    guard let v = Js.Num(outcomes[i]) else {
                        throw ContractError("family_store", "Index outcomes must be numeric for a regression family")
                    }
                    y[i] = v
                }
                values = [index.Vectors.Length][]float64
                for i in 0 ... values.Length {
                    values[i] = ToDouble(index.Vectors[i])
                }
                source["kind"] = "index"
                source["handle"] = handle
                source["rows"] = y.Length
                source["target"] = "outcome"
            } else if let store = Outcomes.FindStore(handle) {
                let tag = store.Tag
                if featureTag != nil || tag.Representation == "features" {
                    CheckFeatureTags(
                        featureTag,
                        if tag.Representation == "features" {
                            tag
                        } else {
                            nil
                        }
                    )
                }
                if tag.Profile != Profile.Id || tag.Revision != Profile.Revision || tag.Dimensions != Dimensions {
                    throw ContractError(
                        "embedder_revision",
                        "The store's vectors are not from this service's profile; re-embed them"
                    )
                }
                guard let field = targetName else {
                    throw ContractError("family_target", "Name the store partition to learn")
                }
                let exported = store.ExportWithCancellation(OperationScope.Token)
                if !exported.ContainsKey(field) {
                    throw ContractError("family_target", "The store has no partition '$field'")
                }
                let part = exported[field]
                CheckRegressionRows(form, part.Vectors.Length)
                values = [part.Vectors.Length][]float64
                for i in 0 ... values.Length {
                    OperationScope.Check()
                    let norm = VectorMath.Norm(part.Vectors[i])
                    if featureTag != nil && norm > 0 && norm <= 1e-12 {
                        throw ContractError("invalid_vector", "Nonzero feature vectors must have norm above 1e-12")
                    }
                    values[i] = ToDouble(part.Vectors[i])
                }
                y = part.Outcomes
                source["kind"] = "outcome_store"
                source["handle"] = handle
                source["rows"] = y.Length
                source["target"] = field
                source["tag"] = tag.ToJson()
            } else {
                throw ContractError("family_store", "Unknown index or outcome-store handle", 404)
            }
        }
        let split = SplitOf(Js.Get(body, "split"), y.Length, false)
        let extra = if let t = texts {
            if inputs.Length > 0 {
                RegressionFamily.InputFeatures(t, inputs)
            } else {
                nil
            }
        } else {
            nil
        }
        let trainingDigest = FamilyIdentity.RegressionTraining(values, y, extra, texts)
        for i in 0 ... values.Length {
            OperationScope.Check()
            values[i] = Unit64Of(values[i])
        }
        let names = if inputs.Length > 0 {
            inputs
        } else {
            nil
        }
        let family = RegressionFamily.Fit(
            name,
            featureTag ?? TextTag,
            values,
            y,
            form,
            seed,
            split,
            folds,
            repeats,
            alphas,
            extra,
            names,
            gammas,
            scales,
            minimumReportRows: minimumReportRows,
            calibrationErrorBar: calibrationErrorBar
        )
        family.Report["training_sha256"] = trainingDigest
        family.Report["embedding_profile"] = FamilyIdentity.EmbeddingProfile(Profile)
        if fromTextIndex {
            if let identity = indexReaderIdentity {
                family.Report["reader_identity"] = identity.ToJson()
            }
        } else if anyReaderText {
            if let identity = ActualReaderIdentity() {
                family.Report["reader_identity"] = identity.ToJson()
            }
        }
        family.MarkFitted()
        family.Report["source"] = source
        CommitFamily(family)
        let report = PublicReport(family.Report)
        report["identity"] = family.Identity
        return report
    }

    // The residual Choice family over the generic head.
    private func RegressionGrid(body JsonObject, key string)[]?float64 {
        if !body.ContainsKey(key) {
            return nil
        }
        guard let values = Js.Vector64(body[key]) else {
            throw ContractError("family_grid", "$key must contain 1..32 finite positive values")
        }
        if values.Length < 1 || values.Length > 32 {
            throw ContractError("family_grid", "$key must contain 1..32 finite positive values")
        }
        for value in values {
            if !Double.IsFinite(value) || value <= 0 {
                throw ContractError("family_grid", "$key must contain 1..32 finite positive values")
            }
        }
        return values
    }

    private func FitResidual(
        name string,
        tag VectorTag,
        rows[][]float64,
        target[]int32,
        labels[]string,
        optionVectors[][]float32,
        question[]float32,
        seed int64,
        split FamilySplit?,
        groups[]?string,
        folds int32,
        maxEpochs int32,
        weights[]?float64,
        weightReport JsonNode?,
        minimumReportRows int32,
        calibrationErrorBar float64,
        fitOptions FitOptions?
    ) IChoiceFamily {
        let states = [rows.Length][]float32
        for i in 0 ... rows.Length {
            let r = [rows[i].Length]float32
            for j in 0 ... r.Length {
                r[j] = float32(rows[i][j])
            }
            states[i] = r
        }
        let balanced = Js.Str(weightReport) == "balanced"
        var classWeights Dictionary[int32, float64]? = nil
        if let weightMap = Js.Obj(weightReport) {
            let byClass = Dictionary[int32, float64]()
            for kv in weightMap {
                byClass[int32(Array.IndexOf(labels, kv.Key))] = Js.Num(kv.Value)!!
            }
            classWeights = byClass
        }
        return ResidualChoiceFamily.FitWeighted(
            name,
            tag,
            inferenceHead,
            question,
            states,
            target,
            labels,
            optionVectors,
            seed,
            split,
            groups,
            folds,
            maxEpochs,
            balanced,
            classWeights,
            4,
            OperationScope.Token,
            minimumReportRows,
            calibrationErrorBar,
            fitOptions,
            weights
        )
    }

    private func PublicReport(report JsonObject) JsonObject {
        return Js.Clone(report)!!.AsObject()
    }

    private func Single(v StateValue)[]float32 {
        if v.Plural || v.Rows.Length != 1 {
            throw ContractError("family_examples", "Use single-vector states")
        }
        return v.Rows[0]
    }

    // Returns the text when `node` is a plain string or a single-key `{"text": "..."}` object
    // with no sibling vector/tag/media keys, so it can be safely batched into one Embed call.
    private func TryDirectText(node JsonNode?) string? {
        if let text = Js.Str(node) {
            return text
        }
        if let obj = Js.Obj(node) {
            if obj.Count == 1 && obj.ContainsKey("text") {
                return Js.Str(obj["text"])
            }
        }
        return nil
    }

    private func InputText(node JsonNode?) string? {
        if let text = Js.Str(node) {
            return text
        }
        if let obj = Js.Obj(node) {
            return Js.Str(Js.Get(obj, "text"))
        }
        return nil
    }

    private func ToDouble(v[]float32)[]float64 {
        let r = [v.Length]float64
        for i in 0 ... v.Length {
            r[i] = float64(v[i])
        }
        return r
    }

    private func Unit64Of(v[]float64)[]float64 {
        var sum = 0.0
        for x in v {
            sum += x * x
        }
        let n = Math.Max(Math.Sqrt(sum), 1e-12)
        let r = [v.Length]float64
        for i in 0 ... v.Length {
            r[i] = v[i] / n
        }
        return r
    }

    // Parses a caller `{train, selection, report}` split of row indices; nil when absent.
    private func SplitOf(node JsonNode?, count int32, strict bool) FamilySplit? {
        if node == nil || Js.IsNull(node) {
            return nil
        }
        guard let o = Js.Obj(node) else {
            throw ContractError("family_split", "Split must map train/selection/report to row indices")
        }
        for kv in o {
            if strict && kv.Key != "train" && kv.Key != "selection" && kv.Key != "report" {
                throw ContractError("family_split", "Split must map train/selection/report to row indices")
            }
        }
        let parts = [3][]int32
        let keys = []string{"train", "selection", "report"}
        for k in 0 ... 3 {
            let list = List[int32]()
            if let items = Js.Arr(Js.Get(o, keys[k])) {
                for item in items {
                    let v = Js.Num(item)
                    if v == nil || v != Math.Floor(v) {
                        throw ContractError("family_split", "Split must map train/selection/report to row indices")
                    }
                    if v < 0 || v >= float64(count) {
                        throw ContractError("family_split", "Split indices are out of range")
                    }
                    list.Add(int32(v))
                }
            } else if o.ContainsKey(keys[k]) {
                throw ContractError("family_split", "Split must map train/selection/report to row indices")
            }
            parts[k] = list.ToArray()
        }
        return FamilySplit(parts[0], parts[1], parts[2])
    }
}
