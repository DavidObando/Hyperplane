package Hyperplane

import System
import System.Collections.Generic
import System.IO
import System.Security.Cryptography
import System.Text
import System.Text.Json
import System.Text.Json.Nodes

// One stored case returned by an outcome store search.
public data class Evidence(Id string, Outcome float64, Distance float64)

// Every stored case of one option, for compiling outcome heads.
public data class OptionCases(Vectors [][]float32, Outcomes []float64)

// An app-owned store of (state vector, option, outcome) cases (Venn outcome adapter contract).
public interface IOutcomeStore {
    prop Tag VectorTag { get; }
    // Human-readable consistency statement, e.g. "immediate in-process".
    prop ReadAfterWrite string { get; }
    // Distance reported in evidence, e.g. "squared_l2".
    prop Distance string { get; }

    // Per option, one list per query of up to k nearest cases. Filters are scalar equality predicates on
    // app-owned metadata, applied before the k-NN (never as a post-filter). With exactMatch, a stored case whose
    // float16 key equals the query is returned alone at distance 0.
    func Search(queries [][]float32, options []string, k int32, filters JsonObject?, exactMatch bool) Dictionary[string, [][]Evidence];

    // Every stored case per option.
    func Export() Dictionary[string, OptionCases];
}

public interface IWritableOutcomeStore : IOutcomeStore {
    func Add(id string, option string, vector []float32, outcome float64, metadata JsonObject? = nil);
}

// Brute-force exact store with per-option partitions and squared-L2 distance (Venn `FaissOutcomeAdapter` analogue).
// Thread-safe: reads and writes are serialized.
public class InMemoryOutcomeStore : IWritableOutcomeStore {
    private class Partition {
        public let Ids List[string] = List[string]()
        public let Vectors List[[]float32] = List[[]float32]()
        public let Outcomes List[float64] = List[float64]()
        public let Metadata List[JsonObject?] = List[JsonObject?]()
        public let Exact Dictionary[string, int32] = Dictionary[string, int32]()
    }

    private let partitions Dictionary[string, Partition] = Dictionary[string, Partition]()
    private let order List[string] = List[string]()
    private let gate Object = Object()
    private let tag VectorTag

    public init(tag VectorTag) {
        this.tag = tag
    }

    public prop Tag VectorTag -> tag
    public prop ReadAfterWrite string -> "immediate in-process"
    public prop Distance string -> "squared_l2"

    public prop Count int32 {
        get {
            lock gate {
                var n = 0
                for kv in partitions {
                    n += kv.Value.Ids.Count
                }
                return n
            }
        }
    }

    public func Add(id string, option string, vector []float32, outcome float64, metadata JsonObject? = nil) {
        if id.Length == 0 || option.Length == 0 || option == "none" {
            throw ContractError("outcome_case", "Cases need an ID and an option other than none")
        }
        if vector.Length != tag.Dimensions || !VectorMath.IsFinite(vector) || VectorMath.Norm(vector) <= 1e-12 {
            throw ContractError("outcome_case", "Case vectors must be finite, nonzero and match the store tag")
        }
        if !Double.IsFinite(outcome) {
            throw ContractError("outcome_case", "Outcomes must be finite")
        }
        let copy = [vector.Length]float32
        Array.Copy(vector, copy, vector.Length)
        lock gate {
            var p = partitions.GetValueOrDefault(option)
            if p == nil {
                p = Partition()
                partitions[option] = p!!
                order.Add(option)
            }
            let part = p!!
            part.Exact.TryAdd(Fingerprint(copy), part.Ids.Count)
            part.Ids.Add(id)
            part.Vectors.Add(copy)
            part.Outcomes.Add(outcome)
            part.Metadata.Add(if let m = metadata {
                m.DeepClone().AsObject()
            } else {
                nil
            })
        }
    }

    public func Export() Dictionary[string, OptionCases] {
        let result = Dictionary[string, OptionCases]()
        lock gate {
            for option in order {
                let p = partitions[option]
                result[option] = OptionCases(p.Vectors.ToArray(), p.Outcomes.ToArray())
            }
        }
        return result
    }

    public func Search(queries [][]float32, options []string, k int32, filters JsonObject?, exactMatch bool) Dictionary[string, [][]Evidence] {
        let result = Dictionary[string, [][]Evidence]()
        lock gate {
            for option in options {
                let rows = [queries.Length][]Evidence
                for r in 0 ... rows.Length {
                    rows[r] = []Evidence{}
                }
                result[option] = rows
                let p = partitions.GetValueOrDefault(option)
                if p == nil {
                    continue
                }
                let eligible = List[int32]()
                for i in 0 ... p.Ids.Count {
                    if Matches(p.Metadata[i], filters) {
                        eligible.Add(i)
                    }
                }
                if eligible.Count == 0 {
                    continue
                }
                let count = Math.Min(k, eligible.Count)
                for r in 0 ... queries.Length {
                    let q = queries[r]
                    if exactMatch {
                        if p.Exact.TryGetValue(Fingerprint(q), out let pos) {
                            if eligible.Contains(pos) {
                                rows[r] = []Evidence{Evidence(p.Ids[pos], p.Outcomes[pos], 0.0)}
                                continue
                            }
                        }
                    }
                    let distances = [eligible.Count]float64
                    let positions = [eligible.Count]int32
                    for e in 0 ... eligible.Count {
                        positions[e] = eligible[e]
                        distances[e] = Math.Max(0.0, VectorMath.SquaredDistance(q, p.Vectors[eligible[e]]))
                    }
                    let idx = [eligible.Count]int32
                    for e in 0 ... idx.Length {
                        idx[e] = e
                    }
                    Array.Sort(idx, (a, b) -> {
                        let c = distances[a].CompareTo(distances[b])
                        return if c != 0 {
                            c
                        } else {
                            positions[a].CompareTo(positions[b])
                        }
                    })
                    let evidence = [count]Evidence
                    for e in 0 ... count {
                        let pos = positions[idx[e]]
                        evidence[e] = Evidence(p.Ids[pos], p.Outcomes[pos], distances[idx[e]])
                    }
                    rows[r] = evidence
                }
            }
        }
        return result
    }

    shared {
        // SHA-256 of the float16 key of a vector (exact-match lookups).
        public func Fingerprint(vector []float32) string {
            let bytes = [vector.Length * 2]byte
            for i in 0 ... vector.Length {
                let bits = BitConverter.HalfToUInt16Bits(Half(vector[i]))
                bytes[2 * i] = byte(bits & 0xFF)
                bytes[2 * i + 1] = byte(bits >> 8)
            }
            return Convert.ToHexString(SHA256.HashData(bytes))
        }

        // Scalar equality on metadata: a missing key equals null; numbers compare numerically.
        public func Matches(metadata JsonObject?, filters JsonObject?) bool {
            guard let f = filters else {
                return true
            }
            for kv in f {
                let actual = if let m = metadata {
                    Js.Get(m, kv.Key)
                } else {
                    nil
                }
                if !ScalarEquals(actual, kv.Value) {
                    return false
                }
            }
            return true
        }

        public func ScalarEquals(a JsonNode?, b JsonNode?) bool {
            let ka = Js.Kind(a)
            let kb = Js.Kind(b)
            if ka == JsonValueKind.Null || kb == JsonValueKind.Null {
                return ka == kb
            }
            if let x = Js.Num(a) {
                if let y = Js.Num(b) {
                    return x == y
                }
                return false
            }
            if let s = Js.Str(a) {
                return s == Js.Str(b)
            }
            if let x = Js.Bool(a) {
                return x == Js.Bool(b)
            }
            return false
        }
    }
}

// A persistent store: `store.json` (tag), `cases.jsonl` (id, option, outcome, metadata) and `vectors.f32`
// (little-endian float32 rows in case order). Cases are appended; the in-memory copy serves reads.
public class FileOutcomeStore : IWritableOutcomeStore {
    private let memory InMemoryOutcomeStore
    private let directory string
    private let gate Object = Object()

    private init(directory string, tag VectorTag) {
        this.directory = directory
        memory = InMemoryOutcomeStore(tag)
    }

    shared {
        // Opens the store at `directory`, creating it with `tag` when it does not exist.
        public func Open(directory string, tag VectorTag? = nil) FileOutcomeStore {
            Directory.CreateDirectory(directory)
            let meta = Path.Combine(directory, "store.json")
            var storeTag VectorTag
            if File.Exists(meta) {
                storeTag = VectorTag.Parse(Js.Get(JsonNode.Parse(File.ReadAllText(meta))!!.AsObject(), "tag"))
                if let t = tag {
                    storeTag.Check(t)
                }
            } else {
                guard let t = tag else {
                    throw ContractError("outcome_store", "A new store needs its vector tag")
                }
                storeTag = t
                let o = JsonObject()
                o["format_version"] = 1
                o["tag"] = t.ToJson()
                File.WriteAllText(meta, Js.Write(o, true, true) + "\n")
            }
            let store = FileOutcomeStore(directory, storeTag)
            store.Load()
            return store
        }
    }

    public prop Tag VectorTag -> memory.Tag
    public prop ReadAfterWrite string -> "immediate in-process; durable after append"
    public prop Distance string -> "squared_l2"
    public prop Count int32 -> memory.Count

    private func Load() {
        let casesPath = Path.Combine(directory, "cases.jsonl")
        let vectorsPath = Path.Combine(directory, "vectors.f32")
        if !File.Exists(casesPath) {
            return
        }
        let lines = File.ReadAllLines(casesPath)
        let bytes = File.ReadAllBytes(vectorsPath)
        let d = memory.Tag.Dimensions
        var count = 0
        for line in lines {
            if line.Trim().Length > 0 {
                count += 1
            }
        }
        if bytes.Length != count * d * 4 {
            throw InvalidDataException("Outcome store vectors and cases disagree")
        }
        var row = 0
        for line in lines {
            if line.Trim().Length == 0 {
                continue
            }
            let o = JsonNode.Parse(line)!!.AsObject()
            let v = [d]float32
            Buffer.BlockCopy(bytes, row * d * 4, v, 0, d * 4)
            memory.Add(Js.Str(o["id"])!!, Js.Str(o["option"])!!, v, Js.Num(o["outcome"])!!, Js.Obj(Js.Get(o, "metadata")))
            row += 1
        }
    }

    public func Add(id string, option string, vector []float32, outcome float64, metadata JsonObject? = nil) {
        lock gate {
            memory.Add(id, option, vector, outcome, metadata)
            let o = JsonObject()
            o["id"] = id
            o["option"] = option
            o["outcome"] = outcome
            if let m = metadata {
                o["metadata"] = m.DeepClone()
            }
            let bytes = [vector.Length * 4]byte
            Buffer.BlockCopy(vector, 0, bytes, 0, bytes.Length)
            using let vectors = FileStream(Path.Combine(directory, "vectors.f32"), FileMode.Append, FileAccess.Write)
            vectors.Write(bytes, 0, bytes.Length)
            vectors.Flush(true)
            File.AppendAllText(Path.Combine(directory, "cases.jsonl"), Js.Write(o, true) + "\n")
        }
    }

    public func Search(queries [][]float32, options []string, k int32, filters JsonObject?, exactMatch bool) Dictionary[string, [][]Evidence] {
        return memory.Search(queries, options, k, filters, exactMatch)
    }

    public func Export() Dictionary[string, OptionCases] -> memory.Export()
}
