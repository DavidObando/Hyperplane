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
    // ---- Reading -------------------------------------------------------------------------------------------

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        return EmbeddingInformation.Vectors(ReadEmbeddings(texts, false, cancellationToken))
    }

    private func EmbedWithInfo(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        return ReadEmbeddings(texts, true, cancellationToken)
    }

    private func ReadEmbeddings(texts[]string, withInfo bool, cancellationToken CancellationToken)[]EmbeddingRow {
        let batch = ReadEmbeddingBatch(texts, withInfo, cancellationToken)
        return batch.Rows
    }

    private func ReadEmbeddingBatch(texts[]string, withInfo bool, cancellationToken CancellationToken) EmbeddingBatch {
        using let operation = OperationScope.Enter(cancellationToken)
        for text in texts {
            OperationScope.Check()
            if text.Length < 1 || text.Length > MaximumTextLength {
                throw ContractError("text_length", "Texts must contain 1..32768 UTF-16 code units")
            }
        }
        guard let e = Embedder else {
            throw ContractError("reader_missing", "No reader is configured; send vectors or start with a reader", 503)
        }
        let serialized = !(e is CoalescingEmbedder)
        if serialized {
            while !Monitor.TryEnter(readerGate, 50) {
                OperationScope.Check()
            }
        }
        try {
            OperationScope.Check()
            let reader = if let provider = e as IReaderIdentity {
                provider.ReaderIdentity
            } else {
                nil
            }
            let rows = if let informed = e as IEmbedderWithInfo && withInfo {
                informed.EmbedWithInfo(texts, OperationScope.Token)
            } else {
                EmbeddingInformation.Wrap(e.Embed(texts, OperationScope.Token))
            }
            OperationScope.Check()
            if rows.Length != texts.Length {
                throw ContractError("reader_rows", "The reader returned the wrong number of vectors", 500)
            }
            for item in rows {
                OperationScope.Check()
                let row = item.Vector
                if row.Length != Dimensions {
                    throw ContractError("reader_dimensions", "The reader returned the wrong vector dimensions", 500)
                }
                if !VectorMath.IsFinite(row) {
                    throw ContractError("non_finite_vector", "The reader returned a non-finite vector", 500)
                }
                if VectorMath.Norm(row) <= 1e-12 {
                    throw ContractError("zero_vector", "The reader returned a zero vector", 500)
                }
            }
            Interlocked.Add(&EmbedCount, int64(texts.Length))
            return EmbeddingBatch(rows, reader)
        } finally {
            if serialized {
                Monitor.Exit(readerGate)
            }
        }
    }

    private func FeatureTag(node JsonNode?) VectorTag? {
        if node == nil {
            return nil
        }
        let tag = VectorTag.Parse(node)
        if tag.Representation != "features" ||
            tag.Profile != Profile.Id ||
            tag.Revision != Revision ||
            tag.Dimensions != Dimensions {
            throw ContractError(
                "vector_tag",
                "Expected a features tag matching the service profile, revision and dimensions"
            )
        }
        return tag
    }

    private func CheckFeatureTags(expected VectorTag?, actual VectorTag?) {
        if expected != nil || actual != nil {
            if expected == nil || actual == nil {
                throw ContractError("vector_tag", "Feature vectors require the matching features tag")
            }

            expected.Check(actual)
        }
    }

    private func CheckFamilyFeatures(family IFamily, tag VectorTag?) {
        let expected = if family.Tag.Representation == "features" {
            family.Tag
        } else {
            nil
        }
        CheckFeatureTags(expected, tag)
    }

    // Tagged features may contain zero rows; all other vector inputs must be nonzero.
    public func Vector(
        value JsonNode?,
        declaredRevision string? = nil,
        maxRows int32 = 512,
        cancellationToken CancellationToken = default(CancellationToken)
    ) StateValue {
        return VectorForFeatures(value, declaredRevision, maxRows, cancellationToken, nil)
    }

    private func TextState(texts[]string, plural bool, withInfo bool) StateValue {
        let embedded = ReadEmbeddingBatch(texts, withInfo, OperationScope.Token)
        let result = StateValue(EmbeddingInformation.Vectors(embedded.Rows), plural)
        if withInfo {
            result.EmbeddingRows = embedded.Rows
        }
        result.InputKind = "text"
        result.ReaderIdentity = embedded.Reader
        return result
    }

    private func VectorForFeatures(
        value JsonNode?,
        declaredRevision string?,
        maxRows int32,
        cancellationToken CancellationToken,
        featureTag VectorTag?,
        withInfo bool = false
    ) StateValue {
        using let operation = OperationScope.Enter(cancellationToken)
        if let supplied = featureTag {
            FeatureTag(supplied.ToJson())
        }
        let declared = declaredRevision ?? Revision
        if let s = Js.Str(value) {
            if featureTag != nil {
                throw ContractError("vector_tag", "Features must be numeric vectors")
            }
            if declared != Revision {
                throw ContractError("embedder_revision", "Raw text uses only the pinned model")
            }
            return TextState([]string{s}, false, withInfo)
        }
        var revision = declared
        var node = value
        var tag = featureTag
        if let o = Js.Obj(value) {
            if o.ContainsKey("tag") {
                let supplied = FeatureTag(o["tag"]) ?? throw ContractError("vector_tag", "Invalid features tag")
                if tag != nil {
                    CheckFeatureTags(tag, supplied)
                }
                tag = supplied
            }
            let rev = if o.ContainsKey("revision") {
                Js.Str(o["revision"]) ?? ""
            } else {
                declared
            }
            if o.ContainsKey("images") || o.ContainsKey("audios") || o.ContainsKey("image") || o.ContainsKey("audio") {
                throw ContractError("media_unsupported", "This service embeds text only; send vectors for media")
            }
            CheckExclusiveStateKeys(o)
            if o.ContainsKey("texts") {
                if tag != nil {
                    throw ContractError("vector_tag", "Features must be numeric vectors")
                }
                if rev != Revision {
                    throw ContractError("embedder_revision", "Raw text and media use only the pinned model")
                }
                guard let items = Js.Arr(o["texts"]) else {
                    throw ContractError("state_limit", "Provide 1..$maxRows texts")
                }
                if items.Count < 1 || items.Count > maxRows {
                    throw ContractError("state_limit", "Provide 1..$maxRows texts")
                }
                let texts = [items.Count]string
                for i in 0 ... items.Count {
                    guard let t = Js.Str(items[i]) else {
                        throw ContractError("state_texts", "Texts must be strings")
                    }
                    texts[i] = t
                }
                return TextState(texts, true, withInfo)
            }
            if o.ContainsKey("text") {
                if tag != nil {
                    throw ContractError("vector_tag", "Features must be numeric vectors")
                }
                if rev != Revision {
                    throw ContractError("embedder_revision", "Raw text is embedded only by the pinned model")
                }
                guard let t = Js.Str(o["text"]) else {
                    throw ContractError("state_shape", "Text must be a string")
                }
                return TextState([]string{t}, false, withInfo)
            }
            revision = rev
            node = if o.ContainsKey("vector") {
                o["vector"]
            } else {
                Js.Get(o, "vectors")
            }
        }
        var rows[][]float32 = [0][]float32
        var plural = false
        guard let arr = Js.Arr(node) else {
            throw ContractError("invalid_vector", "Vector must be numeric")
        }
        if arr.Count > 0 && Js.Arr(arr[0]) != nil {
            guard let m = Js.Matrix(node) else {
                throw ContractError("invalid_vector", "Vector must be numeric")
            }
            rows = m
            plural = true
        } else {
            guard let v = Js.Vector(node) else {
                throw ContractError("invalid_vector", "Vector must be numeric")
            }
            rows = [][]float32{v}
        }
        if revision != Revision {
            throw ContractError("embedder_revision", "Use the pinned reader revision; re-embed incompatible vectors")
        }
        for row in rows {
            OperationScope.Check()
            if row.Length != Dimensions || !VectorMath.IsFinite(row) {
                throw ContractError("invalid_vector", "Expected finite $Dimensions-dimensional vectors")
            }
        }
        if plural && (rows.Length < 1 || rows.Length > maxRows) {
            throw ContractError("state_limit", "At most $maxRows state vectors")
        }
        for row in rows {
            OperationScope.Check()
            let norm = VectorMath.Norm(row)
            if tag == nil && norm <= 1e-12 {
                throw ContractError("zero_vector", "Zero vectors are not valid embeddings")
            }
            if tag != nil && norm > 0 && norm <= 1e-12 {
                throw ContractError("invalid_vector", "Nonzero feature vectors must have norm above 1e-12")
            }
        }
        let result = StateValue(rows, plural)
        result.SetTag(tag)
        return result
    }

    private func One(value JsonNode?, code string, message string)[]float32 {
        let s = Vector(value)
        if s.Plural {
            throw ContractError(code, message)
        }
        return s.Rows[0]
    }
}
