package Hyperplane

import System
import System.Collections.Generic
import System.IO

// Option centroid centering (Venn `prewarm`): subtract the option centroid from the question and every option,
// then unit-normalize both.
public data class Prewarmed(Question[]float32, Options[][]float32, Centroid[]float64)

public shared class Prewarm {
    public func Apply(question[]float32, options[][]float32) Prewarmed {
        let centroid = VectorMath.Centroid(options)
        let centered = [options.Length][]float32
        for i in 0 ... options.Length {
            centered[i] = Center(options[i], centroid)
        }
        return Prewarmed(Center(question, centroid), centered, centroid)
    }

    private func Center(v[]float32, centroid[]float64)[]float32 {
        let r = [v.Length]float64
        for j in 0 ... v.Length {
            r[j] = float64(v[j]) - centroid[j]
        }
        return VectorMath.ToFloat32(VectorMath.Normalize64(r))
    }
}

// The venn-1 generic decision head (Venn `CosineAbstention`). Option logits are centered cosines divided by
// `Temperature`. The "none" logit is MLP([state; q]) + NoneIntercept, with MLP = Linear(2d→h), GELU, Linear(h→1).
// `NoneIntercept` is stored already divided by the temperature.
public class CosineAbstentionHead {
    public let Dimensions int32
    public let Hidden int32
    public var Temperature float64
    public var NoneIntercept float64
    // First layer weight, row-major [Hidden, 2·Dimensions] (torch `none.0.weight`).
    public let W1[]float32
    public let B1[]float32
    // Second layer weight [Hidden] (torch `none.2.weight`).
    public let W2[]float32
    public var B2 float32

    public init(temperature float64, noneLogit float64, dimensions int32 = 768, hidden int32 = 512) {
        if !(temperature > 0) || !Double.IsFinite(temperature) || !Double.IsFinite(noneLogit) {
            throw ArgumentException("Head temperature must be finite and positive")
        }
        if dimensions < 1 || hidden < 1 {
            throw ArgumentOutOfRangeException("dimensions", "Head dimensions and hidden size must be positive")
        }
        Dimensions = dimensions
        Hidden = hidden
        Temperature = temperature
        NoneIntercept = noneLogit / temperature
        if !Double.IsFinite(NoneIntercept) {
            throw ArgumentException("Head none logit divided by temperature must be finite")
        }
        W1 = [hidden * 2 * dimensions]float32
        B1 = [hidden]float32
        W2 = [hidden]float32
        B2 = 0
    }

    // True when the abstention MLP has nonzero output weights (a zero MLP gives a constant none logit).
    public prop HasNoneMlp bool {
        get {
            if B2 != 0 {
                return true
            }
            for w in W2 {
                if w != 0 {
                    return true
                }
            }
            return false
        }
    }

    shared {
        // Loads `none.0.*`, `none.2.*`, `temperature` and `none_intercept` from safetensors weights.
        public func FromTensors(tensors Dictionary[string, SafeTensor]) CosineAbstentionHead {
            let w1 = Require(tensors, "none.0.weight")
            if w1.Shape.Length != 2 ||
                w1.Shape[0] < 1 ||
                w1.Shape[1] < 2 ||
                w1.Shape[1] % 2 != 0 ||
                w1.Shape[0] > int64(Int32.MaxValue) ||
                w1.Shape[1] > int64(Int32.MaxValue) {
                throw InvalidDataException("none.0.weight must be [hidden, 2·dimensions]")
            }
            let hidden = int32(w1.Shape[0])
            let dims = int32(w1.Shape[1] / 2)
            let expectedW1 = int64(hidden) * 2L * int64(dims)
            if expectedW1 > int64(Array.MaxLength) || expectedW1 != int64(w1.Data.Length) {
                throw InvalidDataException("Head tensor 'none.0.weight' has the wrong size")
            }
            let b1 = Require(tensors, "none.0.bias")
            let w2 = Require(tensors, "none.2.weight")
            let b2 = Require(tensors, "none.2.bias")
            if b1.Data.Length != hidden || w2.Data.Length != hidden || b2.Data.Length != 1 {
                throw InvalidDataException("Head layer tensors have mismatched sizes")
            }
            let tempTensor = Require(tensors, "temperature")
            let interceptTensor = Require(tensors, "none_intercept")
            if tempTensor.Data.Length != 1 || interceptTensor.Data.Length != 1 {
                throw InvalidDataException("Head scalar tensors must each contain one value")
            }
            let temperature = float64(tempTensor.Data[0])
            let intercept = float64(interceptTensor.Data[0])
            if !(temperature > 0) || !Double.IsFinite(temperature) || !Double.IsFinite(intercept) {
                throw InvalidDataException("Head temperature must be positive and finite and none_intercept finite")
            }
            if !Single.IsFinite(b2.Data[0]) {
                throw InvalidDataException("none.2.bias must have one finite value")
            }
            let head = CosineAbstentionHead(temperature, 0.0, dims, hidden)
            head.NoneIntercept = intercept
            Fill(head.W1, w1.Data, "none.0.weight")
            Fill(head.B1, b1.Data, "none.0.bias")
            Fill(head.W2, w2.Data, "none.2.weight")
            head.B2 = b2.Data[0]
            return head
        }

        private func Require(tensors Dictionary[string, SafeTensor], name string) SafeTensor {
            if tensors.TryGetValue(name, out let t) {
                return t
            }
            throw InvalidDataException("Missing head tensor '$name'")
        }

        private func Fill(target[]float32, source[]float32, name string) {
            if target.Length != source.Length {
                throw InvalidDataException("Head tensor '$name' has the wrong size")
            }
            if !VectorMath.IsFinite(source) {
                throw InvalidDataException("Head tensor '$name' must contain finite values")
            }
            Array.Copy(source, target, source.Length)
        }
    }

    public func ToTensors() List[SafeTensor] {
        let list = List[SafeTensor]()
        list.Add(SafeTensor("none.0.weight", []int64{int64(Hidden), int64(2 * Dimensions)}, Copy(W1)))
        list.Add(SafeTensor("none.0.bias", []int64{int64(Hidden)}, Copy(B1)))
        list.Add(SafeTensor("none.2.weight", []int64{1, int64(Hidden)}, Copy(W2)))
        list.Add(SafeTensor("none.2.bias", []int64{1}, []float32{B2}))
        list.Add(SafeTensor("temperature", []int64{}, []float32{float32(Temperature)}))
        list.Add(SafeTensor("none_intercept", []int64{}, []float32{float32(NoneIntercept)}))
        return list
    }

    public func Clone() CosineAbstentionHead {
        if !Double.IsFinite(NoneIntercept) {
            throw ArgumentException("Head none intercept must be finite")
        }
        let c = CosineAbstentionHead(Temperature, 0.0, Dimensions, Hidden)
        c.NoneIntercept = NoneIntercept
        Array.Copy(W1, c.W1, W1.Length)
        Array.Copy(B1, c.B1, B1.Length)
        Array.Copy(W2, c.W2, W2.Length)
        c.B2 = B2
        return c
    }

    private func Copy(a[]float32)[]float32 {
        let r = [a.Length]float32
        Array.Copy(a, r, a.Length)
        return r
    }

    // Prewarms options once and precomputes the question part of the abstention MLP.
    public func Prepare(question[]float32, options[][]float32, calibrationTemperature float64 = 1.0) PreparedQuestion {
        return PreparedQuestion(this, question, options, calibrationTemperature)
    }

    // Logits for one unit-norm state: one per option, then "none".
    public func Logits(state[]float32, question[]float32, options[][]float32)[]float64 {
        return Prepare(question, options).Logits(state)
    }
}

// A question whose centered options and abstention terms are precomputed, for scoring many states
// (Venn `PreparedQuestion`).
public class PreparedQuestion : IChoiceScorer {
    public let Head CosineAbstentionHead
    public let Options[][]float32
    public let Question[]float32
    public let CalibrationTemperature float64
    // W1[:, d:2d]·q + b1, one value per hidden unit.
    public let QuestionBias[]float64
    private let mlp bool

    public init(
        head CosineAbstentionHead,
        question[]float32,
        options[][]float32,
        calibrationTemperature float64 = 1.0
    ) {
        if !(calibrationTemperature > 0) || !Double.IsFinite(calibrationTemperature) {
            throw ArgumentException("Calibration temperature must be finite and positive")
        }
        if options.Length == 0 {
            throw ArgumentException("A prepared question needs at least one option")
        }
        let d = head.Dimensions
        if question.Length != d || !VectorMath.CheckRows(options, d) {
            throw ArgumentException("Question and options must have $d dimensions")
        }
        Head = head
        CalibrationTemperature = calibrationTemperature
        let p = Prewarm.Apply(question, options)
        Options = p.Options
        Question = p.Question
        mlp = head.HasNoneMlp
        QuestionBias = [head.Hidden]float64
        if mlp {
            let width = 2 * d
            let qSpan = p.Question.AsSpan()
            for j in 0 ... head.Hidden {
                let row = j * width + d
                QuestionBias[j] = VectorMath.DotSpan(head.W1.AsSpan(row, d), qSpan, float64(head.B1[j]))
            }
        }
    }

    public prop OptionCount int32 -> Options.Length

    // Returns option logits followed by the "none" logit for a unit-norm state.
    public func Logits(state[]float32)[]float64 {
        let out = [Options.Length + 1]float64
        LogitsInto(state, out)
        return out
    }

    internal func LogitsInto(state[]float32, dest[]float64) {
        if state.Length != Head.Dimensions {
            throw ArgumentException(
                "State dimension (${state.Length}) does not match head dimensions (${Head.Dimensions})"
            )
        }
        let k = Options.Length
        let invTemp = 1.0 / Head.Temperature
        let stateSpan = state.AsSpan()
        for i in 0 ... k {
            dest[i] = VectorMath.DotSpan(stateSpan, Options[i].AsSpan()) * invTemp
        }
        dest[k] = NoneLogit(state)
    }

    public func NoneLogit(state[]float32) float64 {
        if state.Length != Head.Dimensions {
            throw ArgumentException(
                "State dimension (${state.Length}) does not match head dimensions (${Head.Dimensions})"
            )
        }
        var none = Head.NoneIntercept
        if mlp {
            let d = Head.Dimensions
            let width = 2 * d
            let stateSpan = state.AsSpan()
            var acc = float64(Head.B2)
            for j in 0 ... Head.Hidden {
                let h = VectorMath.DotSpan(Head.W1.AsSpan(j * width, d), stateSpan, QuestionBias[j])
                acc += float64(Head.W2[j]) * Prob.Gelu(h)
            }
            none += acc
        }
        return none
    }

    public func LogitsBatch(states[][]float32)[][]float64 {
        let rows = [states.Length][]float64
        for r in 0 ... states.Length {
            rows[r] = Logits(states[r])
        }
        return rows
    }

    // Unit-normalizes each row and returns softmax(logits / temperature); default temperature is the calibration one.
    public func Probabilities(states[][]float32, temperature float64? = nil)[][]float64 {
        let t = temperature ?? CalibrationTemperature
        if !(t > 0) || !Double.IsFinite(t) {
            throw ArgumentException("Calibration temperature must be finite and positive")
        }
        let rows = [states.Length][]float64
        for r in 0 ... states.Length {
            rows[r] = Prob.Softmax(Logits(VectorMath.Normalize(states[r])), t)
        }
        return rows
    }
}
