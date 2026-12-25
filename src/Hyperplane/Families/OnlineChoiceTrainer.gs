package Hyperplane

import System
import System.Text.Json.Nodes

// A point-in-time model. The built-in linear family exposes mutable arrays, so each export is independent.
public class OnlineChoiceSnapshot {
    private let model LinearChoiceFamily
    public let Updates int64

    internal init(model LinearChoiceFamily, updates int64) {
        this.model = model
        Updates = updates
    }

    public func ToFamily() LinearChoiceFamily -> (FamilySnapshot.CopyFamily(model) as LinearChoiceFamily)!!

    public func Bind() IChoiceScorer -> model.Bind([]float32{}, model.Labels, model.OptionVectors)
}

// Single-writer multinomial logistic SGD. No row history, batch fitting, held-out calibration or reader assertions.
public class OnlineChoiceTrainer {
    private let model LinearChoiceFamily
    private var updates int64 = 0
    public let LearningRate float64
    public prop Updates int64 -> updates

    public init(name string, tag VectorTag, labels[]string, optionVectors[][]float32, learningRate float64 = 0.1) {
        if name.Length < 1 || name.Length > 128 {
            throw ContractError("family_name", "Family name must contain 1..128 characters")
        }
        if labels.Length < 2 || labels.Length > 256 || optionVectors.Length != labels.Length || !VectorMath.CheckRows(
            optionVectors,
            tag.Dimensions
        ) {
            throw ContractError(
                "family_options",
                "Provide 2..256 labeled finite nonzero option vectors matching the tag"
            )
        }
        FamilyMath.CheckLabels(labels, "family_options")
        if !Double.IsFinite(learningRate) || learningRate <= 0.0 || learningRate > 1.0 {
            throw ArgumentOutOfRangeException("learningRate", "Learning rate must be finite and in (0,1]")
        }
        LearningRate = learningRate
        let w = [labels.Length][]float64
        let options = [labels.Length][]float32
        for k in 0 ... labels.Length {
            w[k] = [tag.Dimensions]float64
            options[k] = optionVectors[k][..]
        }
        model = LinearChoiceFamily(
            name,
            tag.Copy(),
            labels[..],
            options,
            w,
            [labels.Length]float64,
            1.0,
            false,
            JsonObject()
        )
    }

    public func Update(state[]float32, label string) {
        let target = Array.IndexOf(model.Labels, label)
        if target < 0 {
            throw ContractError("family_examples", "Example labels must name a registered option")
        }
        if state.Length != model.Tag.Dimensions || !VectorMath.IsFinite(state) || VectorMath.Norm(state) <= 1e-12 {
            throw ContractError("family_state", "Provide a finite nonzero state matching the tag")
        }
        if updates == Int64.MaxValue {
            throw InvalidOperationException("Online update counter exhausted")
        }
        let x = VectorMath.ToFloat64(VectorMath.Normalize(state))
        let z = [model.Labels.Length]float64
        for k in 0 ... z.Length {
            z[k] = VectorMath.Dot64(model.W[k], x) + model.B[k]
        }
        let gradient = Prob.Softmax(z)
        gradient[target] -= 1.0
        for k in 0 ... z.Length {
            let step = -LearningRate * gradient[k]
            model.B[k] += step
            let row = model.W[k]
            for j in 0 ... x.Length {
                row[j] += step * x[j]
            }
        }
        updates += 1
    }

    public func Snapshot() OnlineChoiceSnapshot {
        if updates == 0 {
            throw InvalidOperationException("Update the trainer before publishing a snapshot")
        }
        let copy = (FamilySnapshot.CopyFamily(model) as LinearChoiceFamily)!!
        let state = JsonObject()
        state["algorithm"] = Algorithm
        state["updates"] = updates
        state["learning_rate"] = LearningRate
        state["model_identity"] = copy.Identity
        copy.Report["online"] = state
        copy.Report["online_sha256"] = Hashing.Sha256Hex(CanonicalJson.Serialize(state))
        return OnlineChoiceSnapshot(copy, updates)
    }

    shared {
        private const Algorithm string = "unit-softmax-sgd-v1"

        // The checkpoint checksum detects accidental edits, not forgery. Never promote it to batch provenance.
        public func Resume(family LinearChoiceFamily) OnlineChoiceTrainer {
            guard let state = Js.Obj(family.Report["online"]), let count = Js.Int64(state["updates"]),
            let rate = Js.Num(state["learning_rate"]) else {
                throw ContractError("family_checkpoint", "Expected an online Choice checkpoint")
            }
            if count <= 0 || Js.Str(state["algorithm"]) != Algorithm ||
                family.Calibrated ||
                family.Temperature != 1.0 ||
                Js.Str(family.Report["online_sha256"]) != Hashing.Sha256Hex(CanonicalJson.Serialize(state)) {
                throw ContractError("family_checkpoint", "Invalid online Choice checkpoint")
            }
            let trainer = OnlineChoiceTrainer(family.Name, family.Tag, family.Labels, family.OptionVectors, rate)
            let model = trainer.model
            if family.W.Length != model.W.Length || family.B.Length != model.B.Length {
                throw ContractError("family_checkpoint", "Invalid online Choice dimensions")
            }
            for k in 0 ... model.W.Length {
                let row = family.W[k]
                if row.Length != model.Tag.Dimensions || !Double.IsFinite(family.B[k]) || Math.Abs(
                    family.B[k]
                ) > float64(count) {
                    throw ContractError("family_checkpoint", "Invalid online Choice parameters")
                }
                for value in row {
                    if !Double.IsFinite(value) || Math.Abs(value) > float64(count) {
                        throw ContractError("family_checkpoint", "Invalid online Choice parameters")
                    }
                }
                Array.Copy(row, model.W[k], row.Length)
                model.B[k] = family.B[k]
            }
            if Js.Str(state["model_identity"]) != model.Identity {
                throw ContractError(
                    "family_checkpoint",
                    "Online Choice checkpoint does not match its weights or options"
                )
            }
            trainer.updates = count
            return trainer
        }
    }
}
