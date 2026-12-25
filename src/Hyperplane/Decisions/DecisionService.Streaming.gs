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
    // ---- Index apply ---------------------------------------------------------------------------------------

    // Validates an IndexApply question over index `handle` and returns NDJSON lines `{offset, rows}`.
    public func StreamIndex(
        handle string,
        question JsonObject,
        cancellationToken CancellationToken = default(CancellationToken)
    ) IEnumerable[string] {
        using let operation = OperationScope.Enter(cancellationToken)
        let snapshot = Registry()
        let index = SnapshotIndex(snapshot, handle)
        let reads = List[bool]()
        var q = ReadQuestion(question, Revision, reads)
        var reader = if reads.Count > 0 {
            ActualReaderIdentity()
        } else {
            index.ReaderIdentity
        }
        if let reference = Js.Str(Js.Get(question, "question_ref")) {
            if !snapshot.Questions.ContainsKey(reference) {
                throw ContractError("question_handle", "Missing question handle", 404)
            }
            CheckReferenceOverrides(question, true)
            if let identity = snapshot.Questions[reference].ReaderIdentity {
                reader = identity
            }
            q = Merge(snapshot.Questions[reference].Definition, question)
        }
        let requireFamily = RequireFamilyScorer(q)
        let cap = StreamInt(q, "row_cap", index.Vectors.Length, 0, 1000000)
        let batch = StreamInt(q, "batch_size", 65536, 1, 65536)
        let threshold = Threshold(q)
        let state = StateValue(index.Vectors, true)
        state.InputKind = index.InputKind
        ValidateReaderMatch(question, nil, state, index, snapshot, true)
        let rows = index.Vectors.Take(Math.Min(cap, index.Vectors.Length)).ToArray()
        if let family = snapshot.Families.GetValueOrDefault(Js.Str(Js.Get(q, "family")) ?? "") as IFamily {
            CheckFamilyFeatures(family, index.Tag)
        }
        if let family = snapshot.Families.GetValueOrDefault(Js.Str(Js.Get(q, "family")) ?? "") as IRegressionFamily {
            if requireFamily {
                throw ContractError("scorer_requirement", "require_family_scorer applies to option scoring only")
            }
            if family.TextOnly {
                throw ContractError("family_state", "This family answers from text; index rows carry vectors only")
            }
            return RegressionLines(
                family,
                rows,
                index.Ids,
                batch,
                OperationScope.Token,
                SnapshotIdentity(snapshot, family),
                reader
            )
        }
        let r = Resolve(q, "IndexApply", snapshot)
        if let cf = snapshot.Families.GetValueOrDefault(Js.Str(Js.Get(q, "family")) ?? "") as IChoiceFamily {
            if cf.Fields {
                throw ContractError("family_state", "Multi-vector families cannot consume single-vector index rows")
            }
        }
        let familyName = Js.Str(Js.Get(q, "family")) ?? ""
        let entry = snapshot.Families.GetValueOrDefault(familyName) as IFamily
        return ChoiceLines(
            r,
            rows,
            index.Ids,
            batch,
            threshold,
            index.Tag,
            index.InputKind,
            OperationScope.Token,
            familyName,
            entry,
            reader
        )
    }

    private func RegressionLines(
        family IRegressionFamily,
        rows[][]float32,
        ids[]string,
        batch int32,
        cancellationToken CancellationToken,
        identity string?,
        reader ReaderIdentity?
    ) sequence[string] {
        cancellationToken.ThrowIfCancellationRequested()
        let provenance = FamilyProvenance(family)
        var offset = 0
        while offset < rows.Length {
            using let operation = OperationScope.Enter(cancellationToken)
            OperationScope.Check()
            let count = Math.Min(batch, rows.Length - offset)
            let batchRows = rows.Skip(offset).Take(count).ToArray()
            let safeRows = if FamilySnapshot.IsBuiltin(family) {
                batchRows
            } else {
                CopyRows(batchRows)
            }
            let answers = family.AnswersWithCancellation(safeRows, nil, cancellationToken)
            let list = JsonArray()
            for i in 0 ... answers.Length {
                ApplyFamilyIdentity(answers[i], identity, provenance)
                if let actual = reader {
                    answers[i]["reader_identity"] = actual.ToJson()
                }
                answers[i]["id"] = ids[offset + i]
                Js.Add(list, answers[i])
            }
            OperationScope.Check()
            let line = Line(offset, list)
            operation.Dispose()
            yield line
            offset += batch
        }
    }

    private func ChoiceLines(
        r ResolvedQuestion,
        rows[][]float32,
        ids[]string,
        batch int32,
        threshold float64?,
        tag VectorTag?,
        inputKind string,
        cancellationToken CancellationToken,
        familyName string,
        entry IFamily?,
        reader ReaderIdentity?
    ) sequence[string] {
        cancellationToken.ThrowIfCancellationRequested()
        let applicable = ApplicableScoped(r, tag, inputKind)
        let logitLen = r.Labels.Length + 1
        let logitsBuf = [logitLen]float64
        let probsBuf = [logitLen]float64
        let prepared = r.Scorer as PreparedQuestion
        var offset = 0
        while offset < rows.Length {
            using let operation = OperationScope.Enter(cancellationToken)
            OperationScope.Check()
            let count = Math.Min(batch, rows.Length - offset)
            let list = JsonArray()
            let events = if diagnostics != nil && offset == 0 {
                List[DecisionDiagnostic]()
            } else {
                nil
            }
            for i in 0 ... count {
                OperationScope.Check()
                let logits = if let pq = prepared {
                    pq.LogitsInto(rows[offset + i], logitsBuf)
                    logitsBuf
                } else {
                    RowLogits(r.Scorer, rows[offset + i], logitLen, normalized: true)
                }
                let row = ChoiceAnswerWithScoped(r, logits, applicable, inputKind, threshold, probsBuf)
                if let actual = reader {
                    row["reader_identity"] = actual.ToJson()
                }
                if offset == 0 && i == 0 {
                    Served(events, familyName, entry, r, row)
                }
                row["id"] = ids[offset + i]
                Js.Add(list, row)
            }
            let line = Line(offset, list)
            operation.Dispose()
            if let pending = events {
                for item in pending {
                    Notify(item)
                }
            }
            yield line
            offset += batch
        }
    }

    private func Line(offset int32, rows JsonArray) string {
        let o = JsonObject()
        o["offset"] = offset
        o["rows"] = rows
        return Js.Write(o) + "\n"
    }
}
