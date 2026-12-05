package Hyperplane

import System
import System.Collections.Generic
import System.IO
import System.Text.Json.Nodes
import System.Threading

// Binary logistic regression on context, candidate and their coordinatewise interaction.
public class PointwiseFamily : IFamily {
    private let name string
    private let tag VectorTag
    private let weights[]float64
    private let intercept float64
    private let temperature float64
    private let calibrated bool
    private let report JsonObject
    private var provenance string = "caller"
    private var verifiedIdentity string? = nil

    public init(
        name string,
        tag VectorTag,
        weights[]float64,
        intercept float64,
        temperature float64,
        calibrated bool,
        report JsonObject
    ) {
        if weights.Length != tag.Dimensions * 3 || !VectorMath.IsFinite64(weights) || !Double.IsFinite(intercept) ||
            !Double.IsFinite(temperature) || temperature <= 0 {
            throw ArgumentException("Invalid pointwise parameters")
        }
        this.name = name
        this.tag = tag
        this.weights = weights
        this.intercept = intercept
        this.temperature = temperature
        this.calibrated = calibrated
        this.report = FamilyIdentity.UnverifiedReport(report)
    }

    public prop Name string -> name
    public prop Tag VectorTag -> tag
    public prop Objective string -> "pointwise"
    public prop Form string -> "linear"
    public prop Report JsonObject -> report
    public prop Calibrated bool -> calibrated &&
        provenance == "fitted" &&
        verifiedIdentity != nil &&
        verifiedIdentity == Identity
    public prop Temperature float64 -> temperature
    public prop Identity string? -> FamilyIdentity.FromManifest(Manifest(nil), report)
    internal prop RawCalibrated bool -> calibrated
    internal prop Provenance string -> provenance
    internal prop VerifiedIdentity string? -> verifiedIdentity
    internal prop Weights[]float64 -> weights
    internal prop Intercept float64 -> intercept

    internal func MarkFitted() {
        MarkFitted(Identity)
    }

    internal func MarkFitted(identity string?) {
        provenance = "fitted"
        verifiedIdentity = identity
    }

    internal func MarkLoaded() {
        MarkLoaded(Identity)
    }

    internal func MarkLoaded(identity string?) {
        provenance = if FamilyIdentity.HasProvenance(report) {
            "fitted"
        } else {
            "legacy"
        }
        verifiedIdentity = identity
    }

    public func Probability(context[]float32, candidate[]float32) float64 {
        CheckVectors(tag, context, candidate)
        let normCtx = VectorMath.Normalize(context)
        let normCand = VectorMath.Normalize(candidate)
        return ScoreNormalized(normCtx, ContextScore(normCtx), normCand)
    }

    internal func IndexProbability(context[]float32, candidate[]float32) float64 {
        CheckVectors(tag, context, candidate)
        let normCtx = VectorMath.Normalize(context)
        return ScoreNormalized(normCtx, ContextScore(normCtx), candidate)
    }

    internal func PrepareContext(context[]float32)([]float32, float64) {
        CheckVector(tag, context)
        let normCtx = VectorMath.Normalize(context)
        return (normCtx, ContextScore(normCtx))
    }

    internal func PreparedProbability(
        normalizedContext[]float32,
        contextScore float64,
        candidate[]float32,
        candidateNormalized bool
    ) float64 {
        CheckVector(tag, candidate)
        let normCand = if candidateNormalized {
            candidate
        } else {
            VectorMath.Normalize(candidate)
        }
        return ScoreNormalized(normalizedContext, contextScore, normCand)
    }

    private func ContextScore(normalizedContext[]float32) float64 {
        let d = tag.Dimensions
        var score = intercept
        for i in 0 ... d {
            score += weights[i] * float64(normalizedContext[i])
        }
        return score
    }

    private func ScoreNormalized(
        normalizedContext[]float32,
        contextScore float64,
        normalizedCandidate[]float32
    ) float64 {
        let d = tag.Dimensions
        var score = contextScore
        for i in 0 ... d {
            score += weights[d + i] * float64(normalizedCandidate[i])
        }
        let d2 = 2 * d
        for i in 0 ... d {
            score += weights[d2 + i] * (float64(normalizedContext[i]) * float64(normalizedCandidate[i]))
        }
        if !Double.IsFinite(score) {
            throw ContractError("pointwise_score", "Pointwise model produced a non-finite score")
        }
        return Prob.Sigmoid(score / temperature)
    }

    public func Save(basePath string) JsonObject {
        if calibrated && !Calibrated {
            throw InvalidOperationException("Unverified pointwise calibration cannot be persisted")
        }
        FamilyIdentity.RequireVerifiedProvenance(this, verifiedIdentity)
        let manifest = Manifest(basePath)
        FamilyIdentity.AddProvenance(manifest, this)
        return manifest
    }

    private func Manifest(basePath string?) JsonObject {
        let flat = [weights.Length + 1]float64
        Array.Copy(weights, flat, weights.Length)
        flat[weights.Length] = intercept
        var sha = FamilyIdentity.Float64Sha(flat)
        let metadata = JsonObject()
        if let path = basePath {
            let file = path + ".pointwise.f64"
            sha = FamilyArrays.WriteFloat64(file, flat)
            metadata["file"] = Path.GetFileName(file)
        }
        metadata["sha256"] = sha
        metadata["dtype"] = "float64-le"
        metadata["dimensions"] = tag.Dimensions
        let result = JsonObject()
        result["format_version"] = 1
        result["name"] = name
        result["objective"] = Objective
        result["form"] = Form
        result["tag"] = tag.ToJson()
        result["temperature"] = temperature
        result["calibrated"] = calibrated
        let evidence = JsonObject()
        for key in[]string{
            "regularization_c",
            "cv_folds",
            "cv_log_loss",
            "temperature_fitted",
            "calibration_class_groups",
            "calibration_minimum_report_rows",
            "calibration_error_bar",
            "split_counts",
            "report_independent_groups",
            "report_class_groups",
            "report_ece",
            "report_ece_ci95",
            "calibrated"
        } {
            evidence[key] = Js.Clone(report[key])
        }
        result["fit_evidence"] = evidence
        result["weights"] = metadata
        result["report"] = report.DeepClone()
        return result
    }

    shared {
        public func Features(context[]float32, candidate[]float32, dimensions int32)[]float64 {
            if dimensions < 1 || context.Length != dimensions || candidate.Length != dimensions || !VectorMath.IsFinite(
                context
            ) ||
                !VectorMath.IsFinite(candidate) {
                throw ContractError(
                    "pointwise_vector",
                    "Context and candidate must be finite vectors matching the family dimensions"
                )
            }
            let normalizedContext = VectorMath.Normalize(context)
            let normalizedCandidate = VectorMath.Normalize(candidate)
            return Assemble(normalizedContext, normalizedCandidate, dimensions)
        }

        private func Assemble(normalizedContext[]float32, normalizedCandidate[]float32, dimensions int32)[]float64 {
            let result = [3 * dimensions]float64
            for i in 0 ... dimensions {
                let a = float64(normalizedContext[i])
                let b = float64(normalizedCandidate[i])
                result[i] = a
                result[dimensions + i] = b
                result[2 * dimensions + i] = a * b
            }
            return result
        }

        private func CheckVector(tag VectorTag, row[]float32) {
            if row.Length != tag.Dimensions || !VectorMath.IsFinite(row) {
                throw ContractError("pointwise_vector", "Context and candidate must match the family tag")
            }
            let norm = VectorMath.Norm(row)
            if (tag.Representation != "features" && norm <= 1e-12) ||
                (tag.Representation == "features" && norm > 0 && norm <= 1e-12) {
                throw ContractError("pointwise_vector", "Invalid context or candidate vector norm")
            }
        }

        private func CheckVectors(tag VectorTag, context[]float32, candidate[]float32) {
            CheckVector(tag, context)
            CheckVector(tag, candidate)
        }

        public func Load(manifest JsonObject, basePath string) PointwiseFamily {
            if Js.Str(manifest["objective"]) != "pointwise" || Js.Str(manifest["form"]) != "linear" {
                throw InvalidDataException("Not a pointwise family")
            }
            guard let metadata = Js.Obj(manifest["weights"]), let dims = Js.Int(metadata["dimensions"]),
            let name = Js.Str(manifest["name"]), let t = Js.Num(manifest["temperature"]), let calibrated = Js.Bool(
                manifest["calibrated"]
            ),
            let report = Js.Obj(manifest["report"]) else {
                throw InvalidDataException("Incomplete pointwise family")
            }
            let tag = FamilyFormats.StoredTag(manifest["tag"])
            if dims != tag.Dimensions {
                throw InvalidDataException("Pointwise dimensions disagree")
            }
            let flat = FamilyArrays.ReadFloat64(basePath + ".pointwise.f64", 3 * dims + 1, Js.Str(metadata["sha256"]))
            if !Double.IsFinite(t) || t <= 0 || !VectorMath.IsFinite64(flat) {
                throw InvalidDataException("Invalid stored pointwise parameters")
            }
            let w = [3 * dims]float64
            Array.Copy(flat, w, w.Length)
            let family = PointwiseFamily(name, tag, w, flat[w.Length], t, calibrated, report)
            if CanonicalJson.Serialize(manifest["fit_evidence"]) != CanonicalJson.Serialize(
                family.Manifest(nil)["fit_evidence"]
            ) {
                throw InvalidDataException("Pointwise fit evidence mismatch")
            }
            FamilyIdentity.Verify(manifest, family)
            family.MarkLoaded()
            return family
        }

        public func Fit(
            name string,
            tag VectorTag,
            contexts[][]float32,
            candidates[][]float32,
            labels[]int32,
            groups[]string,
            seed int64 = 0,
            minimumReportRows int32 = 500,
            errorBar float64 = 0.05,
            cancellationToken CancellationToken = default(CancellationToken)
        ) PointwiseFamily {
            using let operation = OperationScope.Enter(cancellationToken)
            FamilyMath.CheckCalibrationCriteria(minimumReportRows, errorBar)
            if contexts.Length != labels.Length ||
                candidates.Length != labels.Length ||
                groups.Length != labels.Length {
                throw ContractError("pointwise_split", "Provide one context, candidate and group per outcome")
            }
            for i in 0 ... labels.Length {
                OperationScope.Check()
                CheckVectors(tag, contexts[i], candidates[i])
            }
            let (split, componentIds) = PointwiseSplit.CreateWithComponents(contexts, candidates, labels, groups, seed)
            let features = [labels.Length][]float64
            for i in 0 ... labels.Length {
                OperationScope.Check()
                features[i] = Features(contexts[i], candidates[i], tag.Dimensions)
            }
            let folds = PointwiseSplit.Folds(componentIds, labels, split.Train, seed)
            let penalties = []float64{0.1, 1.0, 10.0}
            let losses = [penalties.Length]float64
            var chosen = 1.0
            if folds.Length > 0 {
                var best = 0
                for c in 0 ... penalties.Length {
                    for fold in folds {
                        OperationScope.Check()
                        let trainRows = FamilyArrays.SetDiff(split.Train, fold)
                        let (fw, fb) = LinearChoiceFamily.FitMultinomial(
                            FamilyArrays.Rows(features, trainRows),
                            FamilyArrays.Pick(labels, trainRows),
                            2,
                            penalties[c]
                        )
                        let logits = LinearChoiceFamily.LinearLogits(FamilyArrays.Rows(features, fold), fw, fb)
                        for i in 0 ... fold.Length {
                            losses[c] += Prob.CrossEntropy(logits[i], labels[fold[i]])
                        }
                    }
                    losses[c] /= float64(split.Train.Length)
                    if losses[c] < losses[best] {
                        best = c
                    }
                }
                chosen = penalties[best]
            }
            let (weights, bias) = LinearChoiceFamily.FitMultinomial(
                FamilyArrays.Rows(features, split.Train),
                FamilyArrays.Pick(labels, split.Train),
                2,
                chosen
            )
            let w = [3 * tag.Dimensions]float64
            for i in 0 ... w.Length {
                w[i] = weights[1][i] - weights[0][i]
            }
            let intercept = bias[1] - bias[0]
            var temp = 1.0
            var fittedCalibration = false
            let selectionLabels = FamilyArrays.Pick(labels, split.Selection)
            let selectionGroups = []HashSet[int32]{HashSet[int32](), HashSet[int32]()}
            var ones = 0
            for i in split.Selection {
                ones += labels[i]
                selectionGroups[labels[i]].Add(componentIds[i])
            }
            if selectionLabels.Length >= 10 &&
                ones >= 5 &&
                selectionLabels.Length - ones >= 5 &&
                selectionGroups[0].Count >= 5 &&
                selectionGroups[1].Count >= 5 {
                let logits = LinearChoiceFamily.LinearLogits(
                    FamilyArrays.Rows(features, split.Selection),
                    weights,
                    bias
                )
                let first = logits[0][1] - logits[0][0]
                var informative = false
                for row in logits {
                    if row[1] - row[0] != first {
                        informative = true
                    }
                }
                if informative {
                    temp = TemperatureCalibration.Fit(logits, selectionLabels)
                    fittedCalibration = true
                }
            }
            let report = JsonObject()
            report["seed"] = seed
            report["form"] = "linear"
            report["temperature"] = temp
            report["temperature_fitted"] = fittedCalibration
            report["calibration_class_groups"] = FamilyArrays.Ints(
                []int32{selectionGroups[0].Count, selectionGroups[1].Count}
            )
            report["regularization_c"] = chosen
            report["cv_folds"] = folds.Length
            if folds.Length > 0 {
                report["cv_log_loss"] = Js.FromVector64(losses)
            }
            report["split_counts"] = FamilyArrays.Ints(
                []int32{split.Train.Length, split.Selection.Length, split.Report.Length}
            )
            report["split_hashes"] = FamilyIdentity.SplitHashes(split)
            report["calibration_minimum_report_rows"] = minimumReportRows
            report["calibration_error_bar"] = errorBar
            using let digest = FamilyTrainingDigest()
            for i in 0 ... labels.Length {
                digest.Add(Js.FromVector(contexts[i]))
                digest.Add(Js.FromVector(candidates[i]))
                digest.Add(JsonValue.Create(labels[i]))
                digest.Add(JsonValue.Create(groups[i]))
            }
            report["training_sha256"] = digest.Finish()
            let reportLabels = FamilyArrays.Pick(labels, split.Report)
            let reportGroups = [split.Report.Length]string
            let reportClassGroups = []HashSet[int32]{HashSet[int32](), HashSet[int32]()}
            let probabilities = [split.Report.Length]float64
            ones = 0
            for i in 0 ... split.Report.Length {
                let row = split.Report[i]
                reportGroups[i] = componentIds[row].ToString()
                reportClassGroups[labels[row]].Add(componentIds[row])
                var score = intercept
                for j in 0 ... w.Length {
                    score += w[j] * features[row][j]
                }
                probabilities[i] = Prob.Sigmoid(score / temp)
                ones += reportLabels[i]
            }
            let positions = FamilyMath.GroupPositions(reportGroups)
            var isCalibrated = false
            if fittedCalibration &&
                reportLabels.Length >= minimumReportRows &&
                ones >= 5 &&
                reportLabels.Length - ones >= 5 &&
                reportClassGroups[0].Count >= 5 &&
                reportClassGroups[1].Count >= 5 &&
                positions.Count >= 20 {
                let rng = Rng(seed)
                let draws = [500]float64
                for r in 0 ... draws.Length {
                    OperationScope.Check()
                    let sampled = List[int32]()
                    for _ in 0 ... positions.Count {
                        sampled.AddRange(positions[rng.NextInt(positions.Count)])
                    }
                    draws[r] = PositiveEce(probabilities, reportLabels, sampled.ToArray())
                }
                let ece = PositiveEce(probabilities, reportLabels, FamilyArrays.Range(reportLabels.Length))
                let ci = []float64{Prob.Quantile(draws, 0.025), Prob.Quantile(draws, 0.975)}
                report["report_ece"] = ece
                report["report_ece_ci95"] = Js.FromVector64(ci)
                isCalibrated = ci[1] <= errorBar
            }
            report["report_independent_groups"] = positions.Count
            report["report_class_groups"] = FamilyArrays.Ints(
                []int32{reportClassGroups[0].Count, reportClassGroups[1].Count}
            )
            report["calibrated"] = isCalibrated
            let result = PointwiseFamily(name, tag, w, intercept, temp, isCalibrated, report)
            FamilyIdentity.CopyProvenance(report, result.Report)
            result.MarkFitted()
            return result
        }

        private func PositiveEce(p[]float64, labels[]int32, rows[]int32) float64 {
            let counts = [15]int32
            let sumP = [15]float64
            let sumY = [15]float64
            for i in rows {
                let bin = Math.Min(int32(p[i] * 15.0), 14)
                counts[bin] += 1
                sumP[bin] += p[i]
                sumY[bin] += float64(labels[i])
            }
            var ece = 0.0
            for bin in 0 ... 15 {
                let count = counts[bin]
                if count > 0 {
                    let frequency = sumY[bin] / float64(count)
                    let gap = frequency - sumP[bin] / float64(count)
                    ece += float64(count) / float64(rows.Length) * Math.Abs(gap)
                }
            }
            return ece
        }
    }
}
