package Hyperplane

import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks

// Scores a unit-normalized state against an ordered subset of a linear family's labels: W·state + b per label,
// then a "none" logit that never wins.
public class LinearChoiceScorer : IChoiceScorer {
    private let w[][]float32
    private let b[]float32

    public init(w[][]float32, b[]float32) {
        this.w = w
        this.b = b
    }

    public func Logits(state[]float32)[]float64 {
        if w.Length > 0 && state.Length != w[0].Length {
            throw ContractError("family_state", "Linear families take single-vector states of the family's dimensions")
        }
        let unit = VectorMath.Normalize(state)
        let r = [w.Length + 1]float64
        for k in 0 ... w.Length {
            let row = w[k]
            var acc = 0.0f
            for j in 0 ... row.Length {
                acc += row[j] * unit[j]
            }
            r[k] = float64(acc + b[k])
        }
        r[w.Length] = LinearChoiceFamily.NoneLogit
        return r
    }
}

// A linear choice family: multinomial logistic regression from unit state vectors to the registered labels (Venn
// `form=linear`). The penalty C is chosen by K-fold cross-validated log loss inside the train rows.
public class LinearChoiceFamily : IChoiceFamily {
    private let name string
    private let tag VectorTag
    private let labels[]string
    private let optionVectors[][]float32
    private let temperature float64
    private let calibrated bool
    private let report JsonObject
    private var provenance string = "caller"
    private var verifiedIdentity string? = nil

    // Row-major [classes][dimensions] float64 weights and the per-class intercept.
    public let W[][]float64
    public let B[]float64

    public init(
        name string,
        tag VectorTag,
        labels[]string,
        optionVectors[][]float32,
        w[][]float64,
        b[]float64,
        temperature float64,
        calibrated bool,
        report JsonObject
    ) {
        this.name = name
        this.tag = tag
        this.labels = labels
        this.optionVectors = optionVectors
        this.W = w
        this.B = b
        this.temperature = temperature
        this.calibrated = calibrated
        this.report = FamilyIdentity.UnverifiedReport(report)
    }

    public prop Name string -> name
    public prop Objective string -> "choice"
    public prop Form string -> "linear"
    public prop Tag VectorTag -> tag
    public prop Report JsonObject -> report
    internal prop Provenance string -> provenance
    internal prop VerifiedIdentity string? -> verifiedIdentity

    internal func MarkFitted() {
        provenance = "fitted"
        verifiedIdentity = Identity
    }

    internal func MarkLoaded() {
        provenance = if FamilyIdentity.HasProvenance(report) {
            "fitted"
        } else {
            "legacy"
        }
        verifiedIdentity = Identity
    }
    public prop Identity string? -> FamilyIdentity.FromManifest(Manifest(nil), report)
    public prop Labels[]string -> labels
    public prop OptionVectors[][]float32 -> optionVectors
    public prop Temperature float64 -> temperature
    public prop Calibrated bool -> calibrated
    public prop K2Fallback bool -> false
    public prop Fields bool -> false

    // Binds by label: each requested label selects its registered weight row, whatever the option vectors.
    public func Bind(question[]float32, labels[]string, options[][]float32) IChoiceScorer {
        if labels.Length != options.Length || labels.Length == 0 {
            throw ContractError("family_options", "Provide one option vector per label")
        }
        let rows = [labels.Length][]float32
        let bias = [labels.Length]float32
        for i in 0 ... labels.Length {
            let index = Array.IndexOf(this.labels, labels[i])
            if index < 0 {
                throw ContractError("family_options", "Options must belong to the named family")
            }
            rows[i] = VectorMath.ToFloat32(W[index])
            bias[i] = float32(B[index])
        }
        return LinearChoiceScorer(rows, bias)
    }

    // Writes `<basePath>.linear.f64` (W row-major then b, little-endian float64) and returns the manifest fields.
    public func Save(basePath string) JsonObject {
        FamilyIdentity.RequireVerifiedProvenance(this, verifiedIdentity)
        let manifest = Manifest(basePath)
        FamilyIdentity.AddProvenance(manifest, this)
        return manifest
    }

    private func Manifest(basePath string?) JsonObject {
        let classes = W.Length
        let dims = W[0].Length
        let flat = [classes * dims + classes]float64
        for k in 0 ... classes {
            Array.Copy(W[k], 0, flat, k * dims, dims)
        }
        Array.Copy(B, 0, flat, classes * dims, classes)
        var sha = FamilyIdentity.Float64Sha(flat)
        let weights = JsonObject()
        if let base = basePath {
            let file = base + WeightsSuffix
            sha = FamilyArrays.WriteFloat64(file, flat)
            weights["file"] = Path.GetFileName(file)
        }
        weights["dtype"] = "float64-le"
        weights["classes"] = classes
        weights["dimensions"] = dims
        weights["sha256"] = sha
        let o = JsonObject()
        o["format_version"] = 1
        o["name"] = name
        o["objective"] = Objective
        o["form"] = Form
        o["tag"] = tag.ToJson()
        o["labels"] = Js.FromStrings(labels)
        o["options"] = Js.FromMatrix(optionVectors)
        o["temperature"] = temperature
        o["calibrated"] = calibrated
        o["k2_fallback"] = false
        o["fields"] = false
        o["weights"] = weights
        o["report"] = report.DeepClone()
        return o
    }

    shared {
        public const NoneLogit float64 = -1e4
        public const WeightsSuffix string = ".linear.f64"

        public prop DefaultCs[]float64 -> []float64{0.01, 0.1, 1.0, 10.0, 100.0}

        public func Load(manifest JsonObject, basePath string) LinearChoiceFamily {
            if Js.Str(manifest["objective"]) != "choice" || Js.Str(manifest["form"]) != "linear" {
                throw InvalidDataException("Not a linear choice family manifest")
            }
            guard let weights = Js.Obj(manifest["weights"]), let classes = Js.Int(weights["classes"]),
            let dims = Js.Int(weights["dimensions"]), let options = Js.Matrix(manifest["options"]),
            let temperature = Js.Num(manifest["temperature"]), let calibrated = Js.Bool(manifest["calibrated"]),
            let report = Js.Obj(manifest["report"]), let name = Js.Str(manifest["name"]) else {
                throw InvalidDataException("Incomplete linear family manifest")
            }
            let tag = FamilyFormats.StoredTag(manifest["tag"])
            let labels = FamilyArrays.Strings(manifest["labels"])
            if labels.Length != classes ||
                options.Length != classes ||
                classes < 2 ||
                dims < 1 ||
                dims != tag.Dimensions {
                throw InvalidDataException("Linear family manifest shapes disagree")
            }
            if !Double.IsFinite(temperature) || temperature <= 0.0 {
                throw InvalidDataException("Linear family temperature must be positive and finite")
            }
            let seenLabels = HashSet[string](StringComparer.Ordinal)
            for label in labels {
                if label.Length == 0 || label == "none" || !seenLabels.Add(label) {
                    throw InvalidDataException("Linear family labels must be distinct and nonempty")
                }
            }
            for option in options {
                if option.Length != dims {
                    throw InvalidDataException("Linear family option vector dimensions disagree")
                }
            }
            let totalCount = int64(classes) * int64(dims) + int64(classes)
            if totalCount > int64(Int32.MaxValue) {
                throw InvalidDataException("Linear family weights exceed supported size")
            }
            let flat = FamilyArrays.ReadFloat64(basePath + WeightsSuffix, int32(totalCount), Js.Str(weights["sha256"]))
            for value in flat {
                if !Double.IsFinite(value) || !Single.IsFinite(float32(value)) {
                    throw InvalidDataException("Linear family weights must be finite in float32")
                }
            }
            let w = [classes][]float64
            for k in 0 ... classes {
                w[k] = [dims]float64
                Array.Copy(flat, k * dims, w[k], 0, dims)
            }
            let b = [classes]float64
            Array.Copy(flat, classes * dims, b, 0, classes)
            let family = LinearChoiceFamily(
                name,
                tag,
                labels,
                options,
                w,
                b,
                temperature,
                calibrated,
                report.DeepClone().AsObject()
            )
            FamilyIdentity.Verify(manifest, family)
            family.MarkLoaded()
            return family
        }

        // Logits x·W' + b.
        public func LinearLogits(x[][]float64, w[][]float64, b[]float64)[][]float64 {
            let r = [x.Length][]float64
            for i in 0 ... x.Length {
                OperationScope.Check()
                r[i] = [w.Length]float64
                for k in 0 ... w.Length {
                    r[i][k] = VectorMath.Dot64(x[i], w[k]) + b[k]
                }
            }
            return r
        }

        // (W, b) minimising 0.5‖W‖² + C·Σ wᵢ CE(xᵢW' + b, yᵢ) with an unpenalised intercept (float64, L-BFGS).
        public func FitMultinomial(
            x[][]float64,
            y[]int32,
            classes int32,
            c float64,
            weights[]?float64 = nil,
            maxIterations int32 = 500,
            cancellationToken CancellationToken = default(CancellationToken)
        )([][]float64, []float64) {
            using let operation = OperationScope.Enter(cancellationToken)
            let n = x.Length
            let d = x[0].Length
            let w = weights ?? Ones(n)
            let theta = [classes * d + classes]float64
            let opt = Lbfgs()
            opt.MaxIterations = maxIterations
            opt.History = 20
            opt.ToleranceGrad = 1e-9
            opt.ToleranceChange = 1e-12
            opt.Minimize(theta, (p, g) -> MultinomialLoss(p, g, x, y, w, classes, d, c))
            let wOut = [classes][]float64
            for k in 0 ... classes {
                wOut[k] = [d]float64
                Array.Copy(theta, k * d, wOut[k], 0, d)
            }
            let b = [classes]float64
            Array.Copy(theta, classes * d, b, 0, classes)
            return (wOut, b)
        }

        private func Ones(n int32)[]float64 {
            let r = [n]float64
            Array.Fill(r, 1.0)
            return r
        }

        private func MultinomialLoss(
            p[]float64,
            g[]float64,
            x[][]float64,
            y[]int32,
            w[]float64,
            classes int32,
            d int32,
            c float64
        ) float64 {
            let cd = classes * d
            var loss = 0.0
            for i in 0 ... cd {
                loss += 0.5 * p[i] * p[i]
                g[i] = p[i]
            }
            for k in 0 ... classes {
                g[cd + k] = 0.0
            }
            let z = [classes]float64
            for i in 0 ... x.Length {
                if i == 1 {
                    OperationProbe.Reach("linear")
                }
                OperationScope.Check()
                let row = x[i]
                for k in 0 ... classes {
                    var acc = p[cd + k]
                    let off = k * d
                    for j in 0 ... d {
                        acc += p[off + j] * row[j]
                    }
                    z[k] = acc
                }
                let (mx, logSum) = Prob.LogNormalizer(z, classes)
                let scale = c * w[i]
                loss += scale * ((mx - z[y[i]]) + logSum)
                for k in 0 ... classes {
                    var dz = Math.Exp((z[k] - mx) - logSum)
                    if k == y[i] {
                        dz -= 1.0
                    }
                    dz *= scale
                    g[cd + k] += dz
                    let off = k * d
                    for j in 0 ... d {
                        g[off + j] += dz * row[j]
                    }
                }
            }
            return loss
        }

        private func Float32Logits(logits[][]float64)[][]float64 {
            let r = [logits.Length][]float64
            for i in 0 ... logits.Length {
                r[i] = [logits[i].Length]float64
                for k in 0 ... logits[i].Length {
                    r[i][k] = float64(float32(logits[i][k]))
                }
            }
            return r
        }

        private func Accuracy(p[][]float64, targets[]int32) float64 {
            var hits = 0
            for i in 0 ... p.Length {
                if Prob.ArgMax(p[i]) == targets[i] {
                    hits += 1
                }
            }
            return float64(hits) / float64(p.Length)
        }

        // Fits a linear choice family (Venn `fit_linear_family` plus the registration checks of `_register_choice`).
        // `vectors` are unit-normalized states; `labels` index `labelNames`/`optionVectors`. `rowWeights` are per-row
        // loss weights over all rows (see FamilyMath.RowWeights); `classWeightReport` is echoed as `class_weight`.
        public func Fit(
            name string,
            tag VectorTag,
            vectors[][]float64,
            labels[]int32,
            labelNames[]string,
            optionVectors[][]float32,
            seed int64 = 0,
            split FamilySplit? = nil,
            groups[]?string = nil,
            folds int32 = 5,
            rowWeights[]?float64 = nil,
            classWeightReport JsonNode? = nil,
            cs[]?float64 = nil,
            cancellationToken CancellationToken = default(CancellationToken),
            minimumReportRows int32 = 500,
            calibrationErrorBar float64 = 0.05,
            fitOptions FitOptions? = nil
        ) LinearChoiceFamily {
            using let operation = OperationScope.Enter(cancellationToken)
            FamilyMath.CheckCalibrationCriteria(minimumReportRows, calibrationErrorBar)
            let started = Stopwatch.StartNew()
            if name.Length < 1 || name.Length > 128 {
                throw ContractError("family_name", "Family name must contain 1..128 characters")
            }
            if vectors.Length < 10 || vectors.Length > 100000 {
                throw ContractError("family_examples", "Register 10..100000 distinct labeled examples")
            }
            if optionVectors.Length < 2 || optionVectors.Length > 256 {
                throw ContractError("family_options", "Provide 2..256 labeled option vectors")
            }
            if labelNames.Length != optionVectors.Length {
                throw ContractError("family_examples", "Provide one label per option vector")
            }
            FamilyMath.CheckLabels(labelNames, "family_examples")
            let classes = optionVectors.Length
            let dims = tag.Dimensions
            for o in optionVectors {
                if o.Length != dims || !VectorMath.IsFinite(o) {
                    throw ContractError(
                        "family_examples",
                        "Option vectors must be finite single vectors of the tag's dimensions"
                    )
                }
            }
            if labels.Length != vectors.Length {
                throw ContractError("family_examples", "Provide one label per example")
            }
            if !FamilyArrays.FiniteRows(vectors, dims) {
                throw ContractError(
                    "family_examples",
                    "Linear families take finite single-vector states of the tag's dimensions"
                )
            }
            if let g = groups && g.Length != vectors.Length {
                throw ContractError("family_examples", "Provide a string group_id for every grouped example")
            }
            let counts = [classes]int32
            let stateComparer = ChoiceStateComparer(vectors, false)
            let distinct = HashSet[int32](ChoiceLabeledStateComparer(stateComparer, labels))
            let stateOwners = Dictionary[int32, int32](stateComparer)
            for i in 0 ... labels.Length {
                OperationScope.Check()
                let l = labels[i]
                if l < 0 || l >= classes {
                    throw ContractError("family_examples", "Example labels must name a registered option")
                }
                if distinct.Add(i) {
                    counts[l] += 1
                }
                if stateOwners.TryGetValue(i, out let owner) {
                    if groups == nil || groups[i] != groups[owner] {
                        throw ContractError("family_examples", "Identical states must share a cross-validation group")
                    }
                } else {
                    stateOwners[i] = i
                }
            }
            for c in counts {
                if c < 5 {
                    throw ContractError("family_examples", "Each option label needs at least five distinct examples")
                }
            }
            if folds < 2 || folds > 20 {
                throw ContractError("family_cv", "cv must be {\"folds\": 2..20, \"max_epochs\": 1..100}")
            }
            let parts = split ?? FamilySplit(FamilyArrays.Range(vectors.Length), []int32{}, []int32{})
            if let s = split {
                FamilyArrays.CheckSplit(s, vectors.Length)
                if let g = groups {
                    let owner = Dictionary[string, int32]()
                    let slices = []([]int32){s.Train, s.Selection, s.Report}
                    for p in 0 ... 3 {
                        for i in slices[p] {
                            if owner.TryGetValue(g[i], out let previous) && previous != p {
                                throw ContractError("family_split", "A group may not span split slices")
                            }
                            owner[g[i]] = p
                        }
                    }
                }
            }
            let weights = rowWeights ?? Ones(vectors.Length)
            if weights.Length != vectors.Length {
                throw ContractError("family_examples", "Provide one weight per example")
            }
            for weight in weights {
                if !Double.IsFinite(weight) || weight <= 0.0 {
                    throw ContractError("family_examples", "Example weights must be positive finite numbers")
                }
            }
            let penalties = cs ?? DefaultCs
            if penalties.Length < 1 {
                throw ContractError("family_grid", "Provide at least one positive finite C penalty")
            }
            for c in penalties {
                if !Double.IsFinite(c) || c <= 0.0 {
                    throw ContractError("family_grid", "C penalties must be positive finite numbers")
                }
            }
            let train = parts.Train
            let selection = parts.Selection
            let reportRows = parts.Report
            let trainCounts = [classes]int32
            for i in train {
                trainCounts[labels[i]] += 1
            }
            for c in trainCounts {
                if c < 2 {
                    throw ContractError("family_examples", "Every label needs at least two train rows")
                }
            }
            var trainGroups[]?string = nil
            var k = Math.Min(folds, train.Length)
            if let g = groups {
                let tg = FamilyArrays.PickStrings(g, train)
                trainGroups = tg
                k = Math.Min(k, HashSet[string](tg).Count)
            }
            if k < 2 {
                throw ContractError("family_examples", "Cross-validation needs at least two folds")
            }
            let trainLabels = FamilyArrays.Pick(labels, train)
            let positions = FamilyMath.CvFolds(trainLabels, k, seed, trainGroups)
            let foldRows = [k][]int32
            for f in 0 ... k {
                foldRows[f] = FamilyArrays.Pick(train, positions[f])
            }
            // oof[c][row] = out-of-fold logits for every row (rows outside train stay zero).
            let oof = [penalties.Length][][]float64
            for c in 0 ... penalties.Length {
                oof[c] = [vectors.Length][]float64
            }
            let cancellationOptions = ParallelOptions()
            cancellationOptions.CancellationToken = OperationScope.Token
            cancellationOptions.MaxDegreeOfParallelism = if let options = fitOptions {
                options.MaxDegreeOfParallelism
            } else {
                -1
            }
            Parallel.For(
                0,
                k * penalties.Length,
                cancellationOptions,
                (job int32) -> {
                    OperationScope.Check()
                    let f = job / penalties.Length
                    let c = job % penalties.Length
                    let rows = foldRows[f]
                    let fitRows = FamilyArrays.SetDiff(train, rows)
                    let (w, b) = FitMultinomial(
                        FamilyArrays.Rows(vectors, fitRows),
                        FamilyArrays.Pick(labels, fitRows),
                        classes,
                        penalties[c],
                        FamilyArrays.Pick64(weights, fitRows)
                    )
                    let predicted = LinearLogits(FamilyArrays.Rows(vectors, rows), w, b)
                    let target = oof[c]
                    for i in 0 ... rows.Length {
                        OperationScope.Check()
                        target[rows[i]] = predicted[i]
                    }
                }
            )
            let table = [penalties.Length]float64
            var bestIndex = 0
            for c in 0 ... penalties.Length {
                var total = 0.0
                var weightSum = 0.0
                for i in train {
                    total += Prob.CrossEntropy(oof[c][i], labels[i]) * weights[i]
                    weightSum += weights[i]
                }
                table[c] = total / weightSum
                if table[c] < table[bestIndex] ||
                    (table[c] == table[bestIndex] && penalties[c] < penalties[bestIndex]) {
                    bestIndex = c
                }
            }
            let best = penalties[bestIndex]
            let (w, b) = FitMultinomial(
                FamilyArrays.Rows(vectors, train),
                trainLabels,
                classes,
                best,
                FamilyArrays.Pick64(weights, train)
            )
            let trainOof = Float32Logits(FamilyArrays.Rows(oof[bestIndex], train))
            var t = 1.0
            var temperatureSource = ""
            if selection.Length > 0 {
                t = TemperatureCalibration.Fit(
                    Float32Logits(LinearLogits(FamilyArrays.Rows(vectors, selection), w, b)),
                    FamilyArrays.Pick(labels, selection)
                )
                temperatureSource = "selection slice"
            } else {
                t = TemperatureCalibration.Fit(trainOof, trainLabels)
                temperatureSource = "out-of-fold logits"
            }
            let cvP = FamilyMath.Probabilities(trainOof, t)
            let (cvEce, cvInterval) = FamilyMath.EceInterval(cvP, trainLabels, seed, 500, trainGroups)
            let info = JsonObject()
            info["calibration_input_kind"] = "vector"
            info["calibration_minimum_report_rows"] = minimumReportRows
            info["calibration_error_bar"] = calibrationErrorBar
            info["examples"] = vectors.Length
            info["split_counts"] = FamilyArrays.Ints([]int32{train.Length, selection.Length, reportRows.Length})
            info["form"] = "linear"
            info["temperature"] = t
            info["temperature_source"] = temperatureSource
            let settings = JsonObject()
            settings["C"] = best
            settings["chosen_by"] = "$k-fold cross-validation log loss" + if groups != nil {
                " grouped by group_id"
            } else {
                ""
            }
            info["settings"] = settings
            let byC = JsonObject()
            for c in 0 ... penalties.Length {
                byC[CanonicalJson.PythonFloat(penalties[c])] = table[c]
            }
            info["cv_log_loss_by_C"] = byC
            info["cv_accuracy"] = Accuracy(cvP, trainLabels)
            info["cv_ece"] = cvEce
            info["cv_ece_ci95"] = Js.FromVector64(cvInterval)
            info["class_weight"] = Js.Clone(classWeightReport)
            info["scorer"] = "linear_multinomial"
            info["k2_fallback"] = false
            info["epochs"] = nil
            info["early_stopped"] = false
            info["seed"] = seed
            info["training_sha256"] = FamilyIdentity.ChoiceTraining(vectors, labels, weights, groups)
            info["split_hashes"] = FamilyIdentity.SplitHashes(parts)
            var isCalibrated = false
            if reportRows.Length > 0 {
                let reportLabels = FamilyArrays.Pick(labels, reportRows)
                let p = FamilyMath.Probabilities(
                    Float32Logits(LinearLogits(FamilyArrays.Rows(vectors, reportRows), w, b)),
                    t
                )
                var reportGroups[]?string = nil
                if let g = groups {
                    reportGroups = FamilyArrays.PickStrings(g, reportRows)
                }
                let (ece, interval) = FamilyMath.EceInterval(p, reportLabels, seed, 500, reportGroups)
                let required = Math.Max(0, minimumReportRows - reportRows.Length)
                isCalibrated = required == 0 && interval[1] <= calibrationErrorBar
                info["report_accuracy"] = Accuracy(p, reportLabels)
                info["report_ece"] = ece
                info["report_ece_ci95"] = Js.FromVector64(interval)
                info["calibrated"] = isCalibrated
                info["additional_report_items_needed"] = required
            } else {
                info["report_accuracy"] = nil
                info["report_ece"] = nil
                info["report_ece_ci95"] = nil
                info["calibrated"] = false
                info["additional_report_items_needed"] = minimumReportRows
            }
            info["wall_seconds"] = started.Elapsed.TotalSeconds
            let family = LinearChoiceFamily(name, tag, labelNames, optionVectors, w, b, t, isCalibrated, info)
            FamilyIdentity.CopyProvenance(info, family.Report)
            family.MarkFitted()
            return family
        }
    }
}
