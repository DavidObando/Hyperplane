package Hyperplane

import System
import System.Collections.Generic
import System.Text.Json.Nodes
import System.Threading

public enum VectorQuestionKind {
    Choice,
    Score,
    Noul
}

public data class VectorOption(Label string, Vector[]float32)

// Probabilities are in label order followed by the abstention probability. Each call owns its row.
public data class VectorDecision(
    Answer string,
    Confidence float64,
    Calibrated bool,
    Labels IReadOnlyList[string],
    Probabilities IReadOnlyList[float64],
    ExpectedScore float64?,
    ScorerType string,
    ScorerIdentity string?,
    FamilyIdentity string?,
    FamilyProvenance string,
    CalibrationMethod string?,
    Threshold float64?,
    LegacyUnbound bool
) {
    public prop Abstained bool -> Answer == "none"
    public prop NoneProbability float64 -> Probabilities[Labels.Count]
}

internal data class VectorPlan(
    Kind string,
    Name string,
    Entry IFamily?,
    Resolved ResolvedQuestion,
    Scoped ScopedCalibration?,
    Labels IReadOnlyList[string],
    Scores[]?float64
)

public partial class DecisionService {
    // Translate once at registration. The same handle works on the typed and JSON paths.
    public func RegisterVectorQuestion(
        instructions[]float32,
        options[]VectorOption,
        kind VectorQuestionKind = VectorQuestionKind.Choice,
        family string? = nil,
        requireFamilyScorer bool = false,
        scores[]?float64 = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) string {
        using let operation = OperationScope.Enter(cancellationToken)
        let question = JsonObject()
        question["type"] = switch kind {
            case VectorQuestionKind.Choice: "Choice"
            case VectorQuestionKind.Score: "Score"
            case VectorQuestionKind.Noul: "Noul"
            default: throw ArgumentOutOfRangeException("kind")
        }
        if options.Length < 1 || options.Length > 256 {
            throw ContractError("option_limit", "Provide 1..256 options")
        }
        CheckVectorInput(instructions)
        question["instructions_vec"] = Js.FromVector(instructions)
        let items = JsonArray()
        for option in options {
            OperationScope.Check()
            CheckVectorInput(option.Vector)
            let o = JsonObject()
            o["label"] = option.Label
            o["vector"] = Js.FromVector(option.Vector)
            Js.Add(items, o)
        }
        question["options"] = items
        if let name = family {
            question["family"] = name
        }
        if requireFamilyScorer {
            question["require_family_scorer"] = true
        }
        if let rubric = scores {
            if kind != VectorQuestionKind.Score || rubric.Length != options.Length || !VectorMath.IsFinite64(rubric) {
                throw ContractError("rubric", "Finite scores must match the ordered Score options")
            }
            question["scores"] = Js.FromVector64(rubric)
        }
        return RegisterQuestion(question, OperationScope.Token)
    }

    private func CheckVectorInput(vector[]float32) {
        if vector.Length != Dimensions || !VectorMath.IsFinite(vector) {
            throw ContractError("invalid_vector", "Expected finite $Dimensions-dimensional vectors")
        }
        if VectorMath.Norm(vector) <= 1e-12 {
            throw ContractError("zero_vector", "Zero vectors are not valid embeddings")
        }
    }

    private func ResolveVectorPlan(handle string, snapshot DecisionRegistry) VectorPlan {
        lock snapshot.CacheGate {
            if snapshot.VectorPlans.TryGetValue(handle, out let plan) {
                return plan
            }
        }
        let reference = JsonObject()
        reference["question_ref"] = handle
        let (q, kind, _, entry, resolved) = PlanQuestion(reference, nil, snapshot)
        guard let r = resolved && kind != "IndexApply" else {
            throw ContractError("question_type", "Expected a single-vector Choice, Score or Noul question")
        }
        if let f = entry {
            CheckFamilyFeatures(f, nil)
            if f is IChoiceFamily cf && cf.Fields {
                throw ContractError("family_state", "This family requires multi-vector states")
            }
        }
        let plan = VectorPlan(
            kind,
            Js.Str(q["family"]) ?? "",
            entry,
            r,
            ApplicableScoped(r, nil, "vector"),
            Array.AsReadOnly(r.Labels),
            if kind == "Score" {
                Rubric(q, r.Labels.Length)
            } else {
                nil
            }
        )
        // Only registry-owned scorers are stable for the lifetime of this generation.
        if entry == nil || FamilySnapshot.IsBuiltin(entry) {
            lock snapshot.CacheGate {
                snapshot.VectorPlans[handle] = plan
            }
        }
        return plan
    }

    public func DecideVector(
        state[]float32,
        questionRef string,
        threshold float64? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) VectorDecision {
        using let operation = OperationScope.Enter(cancellationToken)
        CheckVectorInput(state)
        if let t = threshold && (!Double.IsFinite(t) || t < 0 || t > 1) {
            throw ContractError("threshold", "Threshold must be in [0,1]")
        }
        let plan = ResolveVectorPlan(questionRef, Registry())
        let r = plan.Resolved
        let logits = RowLogits(r.Scorer, state, r.Labels.Length + 1)
        OperationScope.Check()
        let p = if let record = plan.Scoped {
            ScopedProbabilities(logits, r, record)
        } else {
            OptionProbabilities(plan.Kind, r, logits)
        }
        let best = Prob.ArgMax(p)
        let cut = threshold ?? plan.Scoped?.Threshold
        let answer = if plan.Kind == "Noul" {
            if p[^1] >= (cut ?? 0.5) {
                "none"
            } else {
                "in_scope"
            }
        } else if best == r.Labels.Length || p[best] < (cut ?? 0.0) {
            "none"
        } else {
            r.Labels[best]
        }
        let calibrated = plan.Scoped?.Calibrated ??
            (r.Calibrated && r.BaselineAllowed && r.BaselineInputKind == "vector")
        let scorer = plan.Scoped?.ScorerIdentity ?? r.ScorerIdentity
        if diagnostics != nil {
            let events = List[DecisionDiagnostic]()
            let metadata = JsonObject()
            metadata["calibrated"] = calibrated
            metadata["scorer_identity"] = scorer
            Served(events, plan.Name, plan.Entry, r, metadata)
            for item in events {
                Notify(item)
            }
        }
        return VectorDecision(
            answer,
            p[best],
            calibrated,
            plan.Labels,
            Array.AsReadOnly(p),
            if let scores = plan.Scores {
                ExpectedScore(p, scores)
            } else {
                nil
            },
            r.ScorerType,
            scorer,
            r.FamilyIdentity,
            r.FamilyProvenance,
            plan.Scoped?.Method,
            cut,
            plan.Scoped == nil && r.LegacyUnbound
        )
    }
}
