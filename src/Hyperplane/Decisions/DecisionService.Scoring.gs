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
    private func OptionProbabilities(kind string, r ResolvedQuestion, logits[]float64)[]float64 {
        if kind != "Noul" {
            return Prob.Softmax(logits, r.Temperature)
        }
        let k = logits.Length - 1
        let opts = logits[.. k]
        let (mx, logSum) = Prob.LogNormalizer(opts, k)
        let gap = logits[k] - mx
        let logOdds = if Double.IsInfinity(gap) && r.Temperature > 1.0 {
            Prob.ScaledGap(logits[k], mx, r.Temperature) - logSum / r.Temperature
        } else {
            (gap - logSum) / r.Temperature
        }
        let mass = Prob.Sigmoid(-logOdds)
        let inScope = Prob.Softmax(opts, GenericTemperature)
        let p = [k + 1]float64
        for i in 0 ... k {
            p[i] = inScope[i] * mass
        }
        p[k] = Prob.Sigmoid(logOdds)
        return p
    }

    private func Rubric(question JsonObject, k int32)[]float64 {
        if question.ContainsKey("scores") {
            let given = Js.Vector64(question["scores"])
            if given == nil || given.Length != k || !VectorMath.IsFinite64(given) {
                throw ContractError("rubric", "Finite scores must match ordered rubric")
            }
            return given
        }
        let scores = [k]float64
        for i in 0 ... k {
            scores[i] = float64(i)
        }
        return scores
    }

    private func ExpectedScore(p[]float64, scores[]float64) float64? {
        var mass = 0.0
        var total = 0.0
        for i in 0 ... scores.Length {
            mass += p[i]
            total += p[i] * scores[i]
        }
        return if mass == 0.0 {
            nil
        } else {
            total / mass
        }
    }

    // The generic head expects unit-norm rows; family scorers handle their own input semantics.
    private func RowLogits(
        scorer IChoiceScorer,
        row[]float32,
        expectedLength int32 = -1,
        normalized bool = false
    )[]float64 {
        if scorer is PreparedQuestion {
            return scorer.Logits(
                if normalized {
                    row
                } else {
                    VectorMath.Normalize(row)
                }
            )
        }
        if scorer is LinearChoiceScorer || scorer is ResidualQuestion {
            return scorer.Logits(row)
        }
        let logits = scorer.Logits(row.ToArray())
        if expectedLength > 0 {
            CheckCustomLogits(logits, expectedLength)
        }
        return logits
    }

    private func CheckCustomLogits(logits[]float64, expectedLength int32) {
        if logits.Length != expectedLength || !VectorMath.IsFinite64(logits) {
            throw ContractError("family_scorer", "Custom scorer returned invalid logits")
        }
    }

    private func CopyRows(rows[][]float32)[][]float32 {
        let copy = [rows.Length][]float32
        for i in 0 ... rows.Length {
            OperationScope.Check()
            copy[i] = rows[i].ToArray()
        }
        return copy
    }

    private func ScopedProbabilities(logits[]float64, r ResolvedQuestion, record ScopedCalibration)[]float64 {
        let p = Prob.Softmax(
            logits,
            if record.Method == "temperature" {
                record.Temperature
            } else {
                r.Temperature
            }
        )
        if record.Method == "platt" {
            let score = logits[1] - logits[0]
            let model = if let c = record.Center, let ci = record.CenteredIntercept {
                PlattModel.Centered(record.Slope, record.Intercept, c, ci)
            } else {
                PlattModel(record.Slope, record.Intercept)
            }
            let positive = model.Probability(score)
            let mass = 1.0 - p[2]
            p[0] = mass * (1.0 - positive)
            p[1] = mass * positive
        }
        return p
    }

    private func ApplicableScoped(r ResolvedQuestion, tag VectorTag?, inputKind string) ScopedCalibration? {
        if let record = r.Scoped {
            if record.StateTag == StateTagKey(tag, inputKind) {
                return record
            }
        }
        return nil
    }

    private func ChoiceAnswer(
        r ResolvedQuestion,
        logits[]float64,
        tag VectorTag?,
        inputKind string,
        threshold float64?
    ) JsonObject {
        return ChoiceAnswerWithScoped(r, logits, ApplicableScoped(r, tag, inputKind), inputKind, threshold)
    }

    private func ChoiceAnswerWithScoped(
        r ResolvedQuestion,
        logits[]float64,
        applicable ScopedCalibration?,
        inputKind string,
        threshold float64?,
        probsBuf[]?float64 = nil
    ) JsonObject {
        var p[]float64
        if let record = applicable {
            p = ScopedProbabilities(logits, r, record)
        } else if let buf = probsBuf {
            Prob.SoftmaxInto(logits, r.Temperature, buf)
            p = buf
        } else {
            p = Prob.Softmax(logits, r.Temperature)
        }
        let row = Answer(
            p,
            r.Labels,
            if let record = applicable {
                record.Calibrated
            } else {
                r.Calibrated && r.BaselineAllowed && r.BaselineInputKind == inputKind
            },
            if let record = applicable {
                threshold ?? record.Threshold
            } else {
                threshold
            }
        )
        ApplyResolvedMetadata(row, r)
        if let record = applicable {
            row["scorer_identity"] = record.ScorerIdentity
            row["calibration_method"] = record.Method
            row["calibration_threshold"] = if let t = threshold {
                t
            } else {
                record.Threshold
            }
            row.Remove("calibration_warning")
        }
        return row
    }
}
