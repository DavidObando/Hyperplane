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
    // ---- Indexes -------------------------------------------------------------------------------------------

    // Registers unit-normalized rows with distinct ids (and optional outcomes); returns the content-addressed handle.
    public func RegisterIndex(
        vectors JsonNode?,
        ids JsonNode?,
        outcomes JsonNode? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) string {
        using let operation = OperationScope.Enter(cancellationToken)
        let values = Vector(vectors, nil, 1000000)
        guard let idList = Js.Arr(ids) else {
            throw ContractError("invalid_index", "Distinct IDs must match index rows")
        }
        let names = [idList.Count]string
        for i in 0 ... names.Length {
            OperationScope.Check()
            names[i] = IdText(idList[i])
        }
        if !values.Plural || names.Length != values.Rows.Length || HashSet[string](names).Count != names.Length {
            throw ContractError("invalid_index", "Distinct IDs must match index rows")
        }
        var outcomeList JsonArray? = nil
        if !Js.IsNull(outcomes) && outcomes != nil {
            guard let o = Js.Arr(outcomes) else {
                throw ContractError("invalid_index", "Outcomes must match rows")
            }
            if o.Count != names.Length {
                throw ContractError("invalid_index", "Outcomes must match rows")
            }
            outcomeList = Js.Clone(o) as JsonArray
        }
        let rows = VectorMath.NormalizeRows(values.Rows)
        let key = JsonArray()
        Js.Add(key, Js.FromStrings(names))
        key.Add(Js.Clone(outcomeList))
        let bytes = List[byte](Hashing.Float32Bytes(rows))
        bytes.AddRange(Encoding.UTF8.GetBytes(CanonicalJson.Serialize(key)))
        let indexReader = if values.InputKind == "text" {
            values.ReaderIdentity
        } else {
            nil
        }
        if let tag = values.Tag {
            bytes.AddRange(Encoding.UTF8.GetBytes(CanonicalJson.Serialize(tag.ToJson())))
        }
        if values.InputKind == "text" {
            bytes.AddRange(Encoding.UTF8.GetBytes("hyperplane-text-index-v1"))
            if let identity = indexReader {
                bytes.AddRange(Encoding.UTF8.GetBytes(CanonicalJson.Serialize(identity.ToJson())))
            }
        }
        let handle = Hashing.Sha256Hex(bytes.ToArray())
        Monitor.Enter(gate)
        defer Monitor.Exit(gate)
        OperationScope.Check()
        let entry = IndexEntry(handle, rows, names, outcomeList)
        entry.SetTag(values.Tag)
        entry.InputKind = values.InputKind
        entry.ReaderIdentity = indexReader
        indexes[handle] = entry
        PublishRegistry()
        return handle
    }

    public func Index(handle string?) IndexEntry {
        var found IndexEntry? = nil
        lock gate {
            if let h = handle {
                if indexes.TryGetValue(h, out let entry) {
                    found = entry
                }
            }
        }
        guard let entry = found else {
            throw ContractError("index_handle", "Missing or stale index handle", 404)
        }
        let rows = [entry.Vectors.Length][]float32
        for i in 0 ... rows.Length {
            rows[i] = entry.Vectors[i].ToArray()
        }
        let copy = IndexEntry(entry.Handle, rows, entry.Ids.ToArray(), Js.Clone(entry.Outcomes) as JsonArray)
        copy.SetTag(entry.Tag)
        copy.InputKind = entry.InputKind
        copy.ReaderIdentity = entry.ReaderIdentity
        return copy
    }

    private func SnapshotIndex(snapshot DecisionRegistry, handle string?) IndexEntry {
        if let h = handle {
            if snapshot.Indexes.TryGetValue(h, out let entry) {
                return entry
            }
        }
        throw ContractError("index_handle", "Missing or stale index handle", 404)
    }

    public func DeleteIndex(handle string, cancellationToken CancellationToken = default(CancellationToken)) bool {
        using let operation = OperationScope.Enter(cancellationToken)
        Monitor.Enter(gate)
        defer Monitor.Exit(gate)
        OperationScope.Check()
        let removed = indexes.Remove(handle)
        if removed {
            PublishRegistry()
        }
        return removed
    }

    public prop IndexCount int32 {
        get {
            Monitor.Enter(gate)
            defer Monitor.Exit(gate)
            return indexes.Count
        }
    }
}
