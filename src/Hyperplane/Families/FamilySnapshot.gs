package Hyperplane

import System

// Built-in families expose mutable arrays. The registry owns a detached copy so its cached identity
// describes exactly the model it scores, regardless of subsequent changes to caller-owned objects.
internal shared class FamilySnapshot {
    public func IsBuiltin(family IFamily) bool {
        return family is LinearChoiceFamily ||
            family is ResidualChoiceFamily ||
            family is RegressionFamily ||
            family is PointwiseFamily
    }

    public func CopyFamily(family IFamily) IFamily {
        OperationScope.Check()
        if !IsBuiltin(family) {
            return family
        }
        let tag = family.Tag
        let copiedTag = VectorTag(tag.Profile, tag.Revision, tag.Representation, tag.Dimensions, Copy(tag.Fields))
        if let source = family as PointwiseFamily {
            let result = PointwiseFamily(
                source.Name,
                copiedTag,
                Copy(source.Weights),
                source.Intercept,
                source.Temperature,
                source.Calibrated,
                source.Report
            )
            FamilyIdentity.CopyProvenance(source.Report, result.Report)
            if source.VerifiedIdentity != nil && source.VerifiedIdentity == result.Identity {
                if source.Provenance == "fitted" {
                    result.MarkFitted()
                }
                if source.Provenance == "legacy" {
                    result.MarkLoaded()
                }
            } else {
                result.Report.Remove("training_sha256")
                result.Report.Remove("split_hashes")
                result.Report.Remove("embedding_profile")
                result.Report.Remove("reader_identity")
                result.Report.Remove("reader_identity_source")
            }
            return result
        }
        if let source = family as LinearChoiceFamily {
            let result = LinearChoiceFamily(
                source.Name,
                copiedTag,
                Copy(source.Labels),
                Rows32(source.OptionVectors),
                Rows64(source.W),
                Copy(source.B),
                source.Temperature,
                source.Calibrated,
                source.Report
            )
            FamilyIdentity.CopyProvenance(source.Report, result.Report)
            if source.VerifiedIdentity != nil && source.VerifiedIdentity == result.Identity {
                if source.Provenance == "fitted" {
                    result.MarkFitted()
                }
                if source.Provenance == "legacy" {
                    result.MarkLoaded()
                }
            } else {
                result.Report.Remove("training_sha256")
                result.Report.Remove("split_hashes")
                result.Report.Remove("embedding_profile")
                result.Report.Remove("reader_identity")
                result.Report.Remove("reader_identity_source")
            }
            return result
        }
        if let source = family as ResidualChoiceFamily {
            let scorer = ResidualChoiceScorer(
                source.Scorer.LowRank,
                source.Scorer.Dimensions,
                source.Scorer.Rank,
                source.Scorer.Hidden
            )
            let from = source.Scorer.Parameters
            let to = scorer.Parameters
            for i in 0 ... from.Length {
                OperationScope.Check()
                Array.Copy(from[i], to[i], from[i].Length)
            }
            let result = ResidualChoiceFamily(
                source.Name,
                copiedTag,
                scorer,
                source.Universal.Clone(),
                Copy(source.Question),
                Copy(source.Labels),
                Rows32(source.OptionVectors),
                source.Temperature,
                source.Calibrated,
                source.K2Fallback,
                source.Report
            )
            FamilyIdentity.CopyProvenance(source.Report, result.Report)
            if source.VerifiedIdentity != nil && source.VerifiedIdentity == result.Identity {
                if source.Provenance == "fitted" {
                    result.MarkFitted()
                }
                if source.Provenance == "legacy" {
                    result.MarkLoaded()
                }
            } else {
                result.Report.Remove("training_sha256")
                result.Report.Remove("split_hashes")
                result.Report.Remove("embedding_profile")
                result.Report.Remove("reader_identity")
                result.Report.Remove("reader_identity_source")
            }
            return result
        }
        if let source = family as RegressionFamily {
            let h = source.Head
            let head = RegressionHead(
                h.Form,
                h.Extended,
                Optional(h.Coef),
                h.Intercept,
                OptionalRows(h.KernelX),
                Optional(h.Dual),
                h.Mu,
                h.Gamma,
                Optional(h.ExtraMean),
                Optional(h.ExtraSd),
                h.Scale,
                Copy(h.Inputs),
                Copy(h.Offsets),
                h.Calibrated
            )
            let result = RegressionFamily(source.Name, copiedTag, head, source.Report)
            FamilyIdentity.CopyProvenance(source.Report, result.Report)
            if source.VerifiedIdentity != nil && source.VerifiedIdentity == result.Identity {
                if source.Provenance == "fitted" {
                    result.MarkFitted()
                }
                if source.Provenance == "legacy" {
                    result.MarkLoaded()
                }
            } else {
                result.Report.Remove("training_sha256")
                result.Report.Remove("split_hashes")
                result.Report.Remove("embedding_profile")
                result.Report.Remove("reader_identity")
                result.Report.Remove("reader_identity_source")
            }
            return result
        }
        return family
    }

    private func Copy[T](values[]T)[]T {
        OperationScope.Check()
        let result = [values.Length]T
        Array.Copy(values, result, values.Length)
        OperationScope.Check()
        return result
    }

    private func Optional(values[]?float64)[]?float64 {
        if let v = values {
            return Copy(v)
        }
        return nil
    }

    private func OptionalRows(values[]?[]float64)[]?[]float64 {
        if let v = values {
            return Rows64(v)
        }
        return nil
    }

    private func Rows32(rows[][]float32)[][]float32 {
        let result = [rows.Length][]float32
        for i in 0 ... rows.Length {
            result[i] = Copy(rows[i])
        }
        return result
    }

    private func Rows64(rows[][]float64)[][]float64 {
        let result = [rows.Length][]float64
        for i in 0 ... rows.Length {
            result[i] = Copy(rows[i])
        }
        return result
    }
}
