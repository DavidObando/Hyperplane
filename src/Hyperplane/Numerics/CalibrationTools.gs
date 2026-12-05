package Hyperplane

import System
import System.Collections.Generic
import System.Threading

// Binary probabilities use sigmoid(Slope * (score - center) + centeredIntercept), where
// Intercept = centeredIntercept - Slope * center; target 1 is the positive class.
public data class PlattModel(Slope float64, Intercept float64) {
    private var center float64 = 0.0
    private var centeredIntercept float64 = 0.0
    private var hasCenter bool = false

    internal prop Center float64 -> center
    internal prop CenteredIntercept float64 -> if hasCenter {
        centeredIntercept
    } else {
        Intercept
    }

    shared {
        internal func Centered(slope float64, intercept float64, center float64, centeredIntercept float64) PlattModel {
            let model = PlattModel(slope, intercept)
            model.center = center
            model.centeredIntercept = centeredIntercept
            model.hasCenter = true
            return model
        }
    }

    public func Probability(score float64) float64 {
        if !Double.IsFinite(score) {
            throw ArgumentException("Score must be finite")
        }
        if hasCenter {
            if Slope == 0.0 {
                return Prob.Sigmoid(centeredIntercept)
            }
            let delta = score - center
            let linear = if Double.IsFinite(delta) {
                Slope * delta + centeredIntercept
            } else {
                (Slope * score - Slope * center) + centeredIntercept
            }
            return Prob.Sigmoid(linear)
        }
        return Prob.Sigmoid(Slope * score + Intercept)
    }
}

public shared class PlattCalibration {
    public func Fit(
        scores[]float64,
        targets[]int32,
        cancellationToken CancellationToken = default(CancellationToken)
    ) PlattModel {
        using let operation = OperationScope.Enter(cancellationToken)
        if scores.Length < 2 || scores.Length != targets.Length {
            throw ArgumentException("Platt fitting needs one binary target per score")
        }
        var positives = 0
        var different = false
        var minNegative = Double.PositiveInfinity
        var maxNegative = Double.NegativeInfinity
        var minPositive = Double.PositiveInfinity
        var maxPositive = Double.NegativeInfinity
        for i in 0 ... scores.Length {
            OperationScope.Check()
            if !Double.IsFinite(scores[i]) || (targets[i] != 0 && targets[i] != 1) {
                throw ArgumentException("Scores must be finite and targets binary")
            }
            positives += targets[i]
            different = different || scores[i] != scores[0]
            if targets[i] == 0 {
                minNegative = Math.Min(minNegative, scores[i])
                maxNegative = Math.Max(maxNegative, scores[i])
            } else {
                minPositive = Math.Min(minPositive, scores[i])
                maxPositive = Math.Max(maxPositive, scores[i])
            }
        }
        if !different || positives == 0 || positives == scores.Length {
            throw ArgumentException("Platt fitting requires varying scores and both target classes")
        }
        if maxNegative <= minPositive || maxPositive <= minNegative {
            throw ArgumentException("Platt fitting requires overlapping score distributions")
        }
        let minScore = Math.Min(minNegative, minPositive)
        let maxScore = Math.Max(maxNegative, maxPositive)
        let directSpan = maxScore - minScore
        let mid = if Double.IsFinite(directSpan) {
            minScore + 0.5 * directSpan
        } else {
            0.5 * minScore + 0.5 * maxScore
        }
        let span = if Double.IsFinite(directSpan) {
            directSpan
        } else {
            0.5 * maxScore - 0.5 * minScore
        }
        if !(span > 0.0) || !Double.IsFinite(span) || !Double.IsFinite(mid) {
            throw ArgumentException("Platt fitting requires varying finite scores")
        }
        let scaled = [scores.Length]float64
        for i in 0 ... scores.Length {
            scaled[i] = (scores[i] - mid) / span
        }
        let uMean = Prob.Mean(scaled)
        let uStd = Prob.Std(scaled)
        if !(uStd > 0.0) || !Double.IsFinite(uStd) {
            throw ArgumentException("Platt fitting requires varying scores and both target classes")
        }
        let xs = [scores.Length]float64
        for i in 0 ... scores.Length {
            xs[i] = (scaled[i] - uMean) / uStd
        }
        let parameters = []float64{0.0, 0.0}
        let optimizer = Lbfgs()
        optimizer.MaxIterations = 200
        optimizer.Minimize(
            parameters,
            (p, g) -> {
                var loss = 0.0
                var slopeGradient = 0.0
                var interceptGradient = 0.0
                for i in 0 ... xs.Length {
                    OperationScope.Check()
                    let x = xs[i]
                    let z = p[0] * x + p[1]
                    let error = Prob.Sigmoid(z) - float64(targets[i])
                    loss += Math.Max(z, 0.0) - float64(targets[i]) * z + Math.Log(1.0 + Math.Exp(-Math.Abs(z)))
                    slopeGradient += error * x
                    interceptGradient += error
                }
                let n = float64(xs.Length)
                g[0] = slopeGradient / n
                g[1] = interceptGradient / n
                return loss / n
            }
        )
        let slope = if parameters[0] == 0.0 {
            0.0
        } else {
            (parameters[0] / uStd) / span
        }
        let center = mid
        let centeredIntercept = parameters[1] - (parameters[0] / uStd) * uMean
        let intercept = if slope == 0.0 {
            centeredIntercept
        } else {
            centeredIntercept - slope * center
        }
        if !Double.IsFinite(slope) || !Double.IsFinite(intercept) || !Double.IsFinite(center) || !Double.IsFinite(
            centeredIntercept
        ) {
            throw ArgumentException("Platt coefficients are not finite")
        }
        return PlattModel.Centered(slope, intercept, center, centeredIntercept)
    }
}

// A nil threshold means no representable threshold with nonzero coverage reaches the target.
public data class SelectiveThreshold(Threshold float64?, Coverage float64, Accuracy float64?, Answered int32)

internal data class ThresholdRow(Confidence float64, Correct bool)

public shared class ThresholdCalibration {
    // The last probability is none. ArgMax ties favor the first index, as DecisionService.Answer does.
    public func Search(
        probabilities[][]float64,
        targets[]int32,
        targetAccuracy float64,
        cancellationToken CancellationToken = default(CancellationToken)
    ) SelectiveThreshold {
        using let operation = OperationScope.Enter(cancellationToken)
        if probabilities.Length == 0 || probabilities.Length != targets.Length || !Double.IsFinite(targetAccuracy) ||
            targetAccuracy < 0 ||
            targetAccuracy > 1 {
            throw ArgumentException("Invalid threshold search data or target accuracy")
        }
        let rows = List[ThresholdRow]()
        var width = 0
        for i in 0 ... probabilities.Length {
            OperationScope.Check()
            let p = probabilities[i]
            if i == 0 {
                width = p.Length
            }
            if width < 2 || p.Length != width || targets[i] < 0 || targets[i] >= width {
                throw ArgumentException("Invalid probability row or target")
            }
            var sum = 0.0
            for value in p {
                if !Double.IsFinite(value) || value < 0 || value > 1 {
                    throw ArgumentException("Probabilities must be finite and in [0,1]")
                }
                sum += value
            }
            if Math.Abs(sum - 1.0) > 1e-8 {
                throw ArgumentException("Probabilities must sum to one")
            }
            let best = Prob.ArgMax(p)
            if best != width - 1 {
                rows.Add(ThresholdRow(p[best], best == targets[i]))
            }
        }
        rows.Sort((a, b) -> b.Confidence.CompareTo(a.Confidence))
        var answered = 0
        var correct = 0
        var bestCount = 0
        var bestCorrect = 0
        var threshold float64? = nil
        while answered < rows.Count {
            OperationScope.Check()
            let confidence = rows[answered].Confidence
            while answered < rows.Count && rows[answered].Confidence == confidence {
                if rows[answered].Correct {
                    correct += 1
                }
                answered += 1
            }
            if float64(correct) / float64(answered) >= targetAccuracy {
                bestCount = answered
                bestCorrect = correct
                threshold = confidence
            }
        }
        if bestCount == 0 {
            return SelectiveThreshold(nil, 0.0, nil, 0)
        }
        return SelectiveThreshold(
            threshold,
            float64(bestCount) / float64(probabilities.Length),
            float64(bestCorrect) / float64(bestCount),
            bestCount
        )
    }
}
