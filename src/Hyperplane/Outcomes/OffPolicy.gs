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
        var peak = Int32.MinValue
        var hasPositive = false
        var hasNegative = false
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
                maxWeight = weight
            }
            let scaled = weight / maxWeight
            sum += scaled
            squares += scaled * scaled
            if row.Outcome != 0.0 {
                peak = Math.Max(peak, Math.ILogB(weight) + Math.ILogB(row.Outcome))
                hasPositive = hasPositive || row.Outcome > 0.0
                hasNegative = hasNegative || row.Outcome < 0.0
            }
            positive += 1
        }
        if positive == 0 {
            throw ArgumentException("No observed overlap between the logging and target policies")
        }
        let weighted = ScaledRewardSum(rows, peak, hasPositive && hasNegative)
        let ips = RewardMean(weighted, peak, float64(rows.Length))
        let weightPower = Math.ILogB(maxWeight)
        let snips = RewardMean(weighted, peak, Math.ScaleB(maxWeight, -weightPower) * sum, weightPower)
        return OffPolicyEstimate(rows.Length, positive, ips, snips, sum * sum / squares, maxWeight)
    }

    // Scale products, not just weights: neither w*r nor w/maxWeight need fit in a double.
    private func ScaledRewardSum(rows[]LoggedOutcome, peak int32, mixedSigns bool) float64 {
        if peak == Int32.MinValue {
            return 0.0
        }
        var total = 0.0
        var correction = 0.0
        for row in rows {
            OperationScope.Check()
            if row.TargetProbability == 0.0 || row.Outcome == 0.0 {
                continue
            }
            let weight = row.TargetProbability / row.ActionProbability
            let w = Math.ILogB(weight)
            let r = Math.ILogB(row.Outcome)
            let product = Math.ScaleB(weight, -w) * Math.ScaleB(row.Outcome, -r)
            let term = Math.ScaleB(product, w + r - peak)
            if term == 0.0 && mixedSigns {
                throw ArgumentException("Weighted reward range is too large for signed cancellation")
            }
            // Neumaier compensation retains small terms when large opposite rewards cancel.
            let next = total + term
            correction += if Math.Abs(total) >= Math.Abs(term) {
                (total - next) + term
            } else {
                (term - next) + total
            }
            total = next
        }
        return total + correction
    }

    private func RewardMean(total float64, peak int32, divisor float64, divisorPower int32 = 0) float64 {
        if total == 0.0 {
            return 0.0
        }
        let power = Math.ILogB(total)
        let value = Math.ScaleB(Math.ScaleB(total, -power) / divisor, peak + power - divisorPower)
        if !Double.IsFinite(value) || value == 0.0 {
            throw ArgumentException("Off-policy estimate cannot be represented as a finite float64")
        }
        return value
    }
}
