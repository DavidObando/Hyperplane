package Hyperplane

import System
import System.Text.Json.Nodes
import System.Threading

// Both probabilities are for the action actually taken, conditional on the original decision context.
public data class LoggedOutcome(Action string, ActionProbability float64, Outcome float64, TargetProbability float64) {
    shared {
        public func FromAnswer(
            answer JsonObject,
            outcome float64,
            targetProbability Func[string, float64]
        ) LoggedOutcome {
            guard let action = Js.Str(answer["action"]), let probability = Js.Num(answer["action_probability"]) else {
                throw ArgumentException("Expected a logged outcome action and action_probability")
            }
            return LoggedOutcome(action, probability, outcome, targetProbability(action))
        }
    }
}

public data class OffPolicyEstimate(
    Count int32,
    PositiveWeightCount int32,
    Ips float64,
    Snips float64,
    EffectiveSampleSize float64,
    MaxWeight float64
)

public shared class OffPolicy {
    // The caller must ensure policy overlap for unobserved actions too; sampled propensities cannot prove it.
    public func Estimate(
        rows[]LoggedOutcome,
        cancellationToken CancellationToken = default(CancellationToken)
    ) OffPolicyEstimate {
        using let operation = OperationScope.Enter(cancellationToken)
        var maxWeight = 0.0
        var sum = 0.0
        var squares = 0.0
        var weighted = 0.0
        var positive = 0
        for row in rows {
            OperationScope.Check()
            let p = row.ActionProbability
            let q = row.TargetProbability
            if String.IsNullOrEmpty(row.Action) || row.Action == "none" || !Double.IsFinite(row.Outcome) ||
                !Double.IsFinite(p) || p <= 0.0 || p > 1.0 || !Double.IsFinite(q) || q < 0.0 || q > 1.0 {
                throw ArgumentException(
                    "Expected a logged action, finite outcome, propensity in (0,1] and target in [0,1]"
                )
            }
            if p == 1.0 && q != 1.0 {
                throw ArgumentException("A deterministic logger cannot support other actions")
            }
            if q == 0.0 {
                continue
            }
            let weight = q / p
            if !Double.IsFinite(weight) {
                throw ArgumentException("Nonfinite importance weight")
            }
            // Scale by the running maximum before squaring, including for extremely small propensities.
            if weight > maxWeight {
                let factor = maxWeight / weight
                sum *= factor
                squares *= factor * factor
                weighted *= factor
                maxWeight = weight
            }
            let scaled = weight / maxWeight
            sum += scaled
            squares += scaled * scaled
            weighted += scaled * row.Outcome
            positive += 1
        }
        if positive == 0 {
            throw ArgumentException("No observed overlap between the logging and target policies")
        }
        let ips = weighted / float64(rows.Length) * maxWeight
        let snips = weighted / sum
        if !Double.IsFinite(ips) || !Double.IsFinite(snips) {
            throw ArgumentException("Nonfinite off-policy estimate")
        }
        return OffPolicyEstimate(rows.Length, positive, ips, snips, sum * sum / squares, maxWeight)
    }
}
