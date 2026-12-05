package Hyperplane

import System
import System.Collections.Generic
import System.IO
import System.Runtime.ExceptionServices
import System.Security.Cryptography
import System.Text
import System.Text.Json
import System.Text.Json.Nodes
import System.Threading

// One stored case returned by an outcome store search.
public data class Evidence(Id string, Outcome float64, Distance float64)

// Every stored case of one option, for compiling outcome heads.
public data class OptionCases(Vectors[][]float32, Outcomes[]float64)

// An app-owned store of (state vector, option, outcome) cases (Venn outcome adapter contract).
public interface IOutcomeStore {
    prop Tag VectorTag {
        get;
    }
    // Human-readable consistency statement, e.g. "immediate in-process".
    prop ReadAfterWrite string {
        get;
    }
    // Distance reported in evidence, e.g. "squared_l2".
    prop Distance string {
        get;
    }

    // Per option, one list per query of up to k nearest cases. Filters are scalar equality predicates on
    // app-owned metadata, applied before the k-NN (never as a post-filter). With exactMatch, a stored case whose
    // float16 key equals the query is returned alone at distance 0.
    func Search(queries[][]float32, options[]string, k int32, filters JsonObject?, exactMatch bool) Dictionary[
        string,
        [][]Evidence
    ];

    func SearchWithCancellation(
        queries[][]float32,
        options[]string,
        k int32,
        filters JsonObject?,
        exactMatch bool,
        cancellationToken CancellationToken
    ) Dictionary[string, [][]Evidence] {
        using let operation = OperationScope.Enter(cancellationToken)
        let result = Search(queries, options, k, filters, exactMatch)
        OperationScope.Check()
        return result
    }

    // Every stored case per option.
    func Export() Dictionary[string, OptionCases];

    func ExportWithCancellation(cancellationToken CancellationToken) Dictionary[string, OptionCases] {
        using let operation = OperationScope.Enter(cancellationToken)
        let result = Export()
        OperationScope.Check()
        return result
    }
}

public interface IWritableOutcomeStore : IOutcomeStore {
    func Add(id string, option string, vector[]float32, outcome float64, metadata JsonObject? = nil);
}

// Brute-force exact store with per-option partitions and squared-L2 distance (Venn `FaissOutcomeAdapter` analogue).
// Thread-safe: reads and writes are serialized.
public class InMemoryOutcomeStore : IWritableOutcomeStore {
    private class PartitionSnapshot {
        public let Ids[]string
        public let Vectors[][]float32
        public let Outcomes[]float64
        public let Metadata[]JsonObject?

        public init(ids[]string, vectors[][]float32, outcomes[]float64, metadata[]JsonObject?) {
            Ids = ids
            Vectors = vectors
            Outcomes = outcomes
            Metadata = metadata
        }
    }

    private class Partition {
        public let Ids List[string] = List[string]()
        public let Vectors List[[]float32] = List[[]float32]()
        public let Outcomes List[float64] = List[float64]()
        public let Metadata List[JsonObject?] = List[JsonObject?]()
        public let Exact Dictionary[string, List[int32]] = Dictionary[string, List[int32]]()
        public var Snapshot PartitionSnapshot? = nil

        public func GetSnapshot() PartitionSnapshot {
            if let existing = Snapshot {
                return existing
            }
            let created = PartitionSnapshot(Ids.ToArray(), Vectors.ToArray(), Outcomes.ToArray(), Metadata.ToArray())
            Snapshot = created
            return created
        }
    }

    private let partitions Dictionary[string, Partition] = Dictionary[string, Partition]()
    private let order List[string] = List[string]()
    private let gate Object = Object()
    private let tag VectorTag

    public init(tag VectorTag) {
        this.tag = tag.Copy()
    }

    public prop Tag VectorTag -> tag.Copy()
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

    public func Add(id string, option string, vector[]float32, outcome float64, metadata JsonObject? = nil) {
        ValidateCase(tag, id, option, vector, outcome)
        let copy = [vector.Length]float32
        Array.Copy(vector, copy, vector.Length)
        lock gate {
            var p = partitions.GetValueOrDefault(option)
            if p == nil {
                p = Partition()
                partitions[option] = p
                order.Add(option)
            }
            let part = p
            let fingerprint = Fingerprint(copy)
            if !part.Exact.ContainsKey(fingerprint) {
                part.Exact[fingerprint] = List[int32]()
            }
            part.Exact[fingerprint].Add(part.Ids.Count)
            part.Ids.Add(id)
            part.Vectors.Add(copy)
            part.Outcomes.Add(outcome)
            part.Metadata.Add(
                if let m = metadata {
                    m.DeepClone().AsObject()
                } else {
                    nil
                }
            )
            part.Snapshot = nil
        }
    }

    public func Export() Dictionary[string, OptionCases] {
        let result = Dictionary[string, OptionCases]()
        using let reader = OperationScope.Acquire(gate)
        for option in order {
            OperationScope.Check()
            let p = partitions[option]
            let vectors = [p.Vectors.Count][]float32
            for i in 0 ... p.Vectors.Count {
                OperationScope.Check()
                let src = p.Vectors[i]
                let copy = [src.Length]float32
                Array.Copy(src, copy, src.Length)
                vectors[i] = copy
            }
            result[option] = OptionCases(vectors, p.Outcomes.ToArray())
        }
        return result
    }

    public func Search(queries[][]float32, options[]string, k int32, filters JsonObject?, exactMatch bool) Dictionary[
        string,
        [][]Evidence
    ] {
        OperationScope.Check()
        if k < 0 {
            throw ArgumentOutOfRangeException("k", "k must be non-negative")
        }
        for q in queries {
            OperationScope.Check()
            if q.Length != Tag.Dimensions || !VectorMath.IsFinite(q) {
                throw ContractError(
                    "outcome_query",
                    "Search queries must be finite ${Tag.Dimensions}-dimensional vectors"
                )
            }
        }
        let queryFingerprints = if exactMatch && k > 0 {
            let fps = [queries.Length]string
            for r in 0 ... queries.Length {
                OperationScope.Check()
                fps[r] = Fingerprint(queries[r])
            }
            fps
        } else {
            nil
        }
        // Snapshot immutable partition arrays and any exact-match hits under a brief lock
        // so distance calculation and top-k selection run lock-free across concurrent readers.
        let snapshots = [options.Length]PartitionSnapshot?
        let exactMatches = if exactMatch && k > 0 {
            [options.Length * queries.Length][]?int32
        } else {
            nil
        }
        if k > 0 {
            using let reader = OperationScope.Acquire(gate)
            for oi in 0 ... options.Length {
                OperationScope.Check()
                let p = partitions.GetValueOrDefault(options[oi])
                if p == nil {
                    continue
                }
                snapshots[oi] = p.GetSnapshot()
                if let fps = queryFingerprints, let exactTable = exactMatches {
                    let rowBase = oi * queries.Length
                    let copied = Dictionary[string, []int32](StringComparer.Ordinal)
                    for r in 0 ... queries.Length {
                        if (r & 255) == 0 {
                            OperationScope.Check()
                        }
                        let fp = fps[r]
                        if copied.TryGetValue(fp, out let cachedRows) {
                            exactTable[rowBase + r] = cachedRows
                        } else if p.Exact.TryGetValue(fp, out let exactRows) {
                            let arr = exactRows.ToArray()
                            copied[fp] = arr
                            exactTable[rowBase + r] = arr
                        }
                    }
                }
            }
        }
        let result = Dictionary[string, [][]Evidence]()
        for oi in 0 ... options.Length {
            OperationScope.Check()
            let option = options[oi]
            let rows = [queries.Length][]Evidence
            for r in 0 ... rows.Length {
                if (r & 255) == 0 {
                    OperationScope.Check()
                }
                rows[r] = []Evidence{}
            }
            result[option] = rows
            if k == 0 {
                continue
            }
            guard let snap = snapshots[oi] else {
                continue
            }
            let eligible = List[int32]()
            for i in 0 ... snap.Ids.Length {
                OperationScope.Check()
                if Matches(snap.Metadata[i], filters) {
                    eligible.Add(i)
                }
            }
            if eligible.Count == 0 {
                continue
            }
            let count = Math.Min(k, eligible.Count)
            let heapDist = [count]float64
            let heapPos = [count]int32
            for r in 0 ... queries.Length {
                OperationScope.Check()
                let q = queries[r]
                if let exactTable = exactMatches {
                    if let exactRows = exactTable[oi * queries.Length + r] {
                        for pos in exactRows {
                            OperationScope.Check()
                            if Matches(snap.Metadata[pos], filters) {
                                rows[r] = []Evidence{Evidence(snap.Ids[pos], snap.Outcomes[pos], 0.0)}
                                break
                            }
                        }
                        if rows[r].Length == 1 {
                            continue
                        }
                    }
                }
                // Maintain a bounded max-heap of size `count` ordered by worst (distance, position) at root.
                var heapSize = 0
                for e in 0 ... eligible.Count {
                    if e == 1 {
                        OperationProbe.Reach("builtin-search")
                    }
                    OperationScope.Check()
                    let pos = eligible[e]
                    let dist = Math.Max(0.0, VectorMath.SquaredDistance(q, snap.Vectors[pos]))
                    if heapSize < count {
                        heapDist[heapSize] = dist
                        heapPos[heapSize] = pos
                        SiftUpMax(heapDist, heapPos, heapSize)
                        heapSize += 1
                    } else if dist < heapDist[0] || (dist == heapDist[0] && pos < heapPos[0]) {
                        heapDist[0] = dist
                        heapPos[0] = pos
                        SiftDownMax(heapDist, heapPos, 0, heapSize)
                    }
                }
                // In-place heapsort yields exact ascending (distance, position) order.
                var end = heapSize - 1
                while end > 0 {
                    if (end & 255) == 0 {
                        OperationScope.Check()
                    }
                    let td = heapDist[0]
                    heapDist[0] = heapDist[end]
                    heapDist[end] = td
                    let tp = heapPos[0]
                    heapPos[0] = heapPos[end]
                    heapPos[end] = tp
                    SiftDownMax(heapDist, heapPos, 0, end)
                    end -= 1
                }
                let evidence = [heapSize]Evidence
                for e in 0 ... heapSize {
                    if (e & 255) == 0 {
                        OperationScope.Check()
                    }
                    let pos = heapPos[e]
                    evidence[e] = Evidence(snap.Ids[pos], snap.Outcomes[pos], heapDist[e])
                }
                rows[r] = evidence
            }
        }
        OperationScope.Check()
        return result
    }

    shared {
        private func SiftUpMax(dist[]float64, pos[]int32, index int32) {
            var i = index
            while i > 0 {
                let parent = (i - 1) >> 1
                if dist[i] > dist[parent] || (dist[i] == dist[parent] && pos[i] > pos[parent]) {
                    let td = dist[i]
                    dist[i] = dist[parent]
                    dist[parent] = td
                    let tp = pos[i]
                    pos[i] = pos[parent]
                    pos[parent] = tp
                    i = parent
                } else {
                    break
                }
            }
        }

        private func SiftDownMax(dist[]float64, pos[]int32, index int32, size int32) {
            var i = index
            while true {
                let left = (i << 1) + 1
                if left >= size {
                    break
                }
                let right = left + 1
                var largest = left
                if right < size && (dist[right] > dist[left] || (dist[right] == dist[left] && pos[right] > pos[left])) {
                    largest = right
                }
                if dist[largest] > dist[i] || (dist[largest] == dist[i] && pos[largest] > pos[i]) {
                    let td = dist[i]
                    dist[i] = dist[largest]
                    dist[largest] = td
                    let tp = pos[i]
                    pos[i] = pos[largest]
                    pos[largest] = tp
                    i = largest
                } else {
                    break
                }
            }
        }

        internal func ValidateCase(tag VectorTag, id string, option string, vector[]float32, outcome float64) {
            if id.Length == 0 || option.Length == 0 || option == "none" {
                throw ContractError("outcome_case", "Cases need an ID and an option other than none")
            }
            if vector.Length != tag.Dimensions || !VectorMath.IsFinite(vector) ||
                (tag.Representation != "features" && VectorMath.Norm(vector) <= 1e-12) {
                throw ContractError(
                    "outcome_case",
                    "Case vectors must be finite, match the store tag and be nonzero unless tagged features"
                )
            }
            if !Double.IsFinite(outcome) {
                throw ContractError("outcome_case", "Outcomes must be finite")
            }
        }

        // SHA-256 of the float16 key of a vector (exact-match lookups).
        public func Fingerprint(vector[]float32) string {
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
    private var writeFailure Exception? = nil

    private init(directory string, tag VectorTag) {
        this.directory = directory
        memory = InMemoryOutcomeStore(tag)
    }

    shared {
        // Opens the store at `directory`, creating it with `tag` when it does not exist.
        public func Open(directory string, tag VectorTag? = nil) FileOutcomeStore {
            Directory.CreateDirectory(directory)
            let meta = Path.Combine(directory, "store.json")
            let existing = File.Exists(meta)
            var storeTag VectorTag
            if existing {
                storeTag = VectorTag.Parse(Js.Get(JsonNode.Parse(File.ReadAllText(meta))!!.AsObject(), "tag"))
                if let t = tag {
                    storeTag.Check(t)
                }
            } else {
                guard let t = tag else {
                    throw ContractError("outcome_store", "A new store needs its vector tag")
                }
                storeTag = t.Copy()
                let o = JsonObject()
                o["format_version"] = 1
                o["tag"] = storeTag.ToJson()
                let metaBytes = Encoding.UTF8.GetBytes(Js.Write(o, true, true) + "\n")
                let pendingMeta = meta + "." + Guid.NewGuid().ToString("N") + ".pending"
                try {
                    using let output = FileStream(pendingMeta, FileMode.Create, FileAccess.Write)
                    output.Write(metaBytes, 0, metaBytes.Length)
                    output.Flush(true)
                    output.Dispose()
                    File.Move(pendingMeta, meta, true)
                } finally {
                    try {
                        if File.Exists(pendingMeta) {
                            File.Delete(pendingMeta)
                        }
                    } catch (IOException) { } catch (UnauthorizedAccessException) { }
                }
            }
            let store = FileOutcomeStore(directory, storeTag)
            store.Load(!existing)
            return store
        }
    }

    public prop Tag VectorTag -> memory.Tag
    public prop ReadAfterWrite string -> "immediate in-process; durable after both append flushes; recovery keeps the consistent prefix"
    public prop Distance string -> "squared_l2"
    public prop Count int32 -> memory.Count

    private func Load(initialize bool) {
        let casesPath = Path.Combine(directory, "cases.jsonl")
        let vectorsPath = Path.Combine(directory, "vectors.f32")
        let casesExist = File.Exists(casesPath)
        let vectorsExist = File.Exists(vectorsPath)
        if !initialize && !casesExist && !vectorsExist {
            return
        }
        let text = if casesExist {
            File.ReadAllText(casesPath)
        } else {
            ""
        }
        let bytes = if vectorsExist {
            File.ReadAllBytes(vectorsPath)
        } else {
            []byte{}
        }
        let d = memory.Tag.Dimensions
        let rowBytes = int64(d) * 4L
        let available = int64(bytes.Length) / rowBytes
        var position = 0
        var row = 0
        while position < text.Length {
            let end = text.IndexOf('\n', position)
            if end < 0 {
                break
            }
            let line = text.Substring(position, end - position)
            if line.Trim().Length == 0 {
                position = end + 1
                continue
            }
            if int64(row) >= available {
                break
            }
            var parsed JsonObject? = nil
            var id string? = nil
            var option string? = nil
            var outcome float64? = nil
            var metadata JsonObject? = nil
            try {
                parsed = Js.Obj(JsonNode.Parse(line))
                if let obj = parsed {
                    id = Js.Str(Js.Get(obj, "id"))
                    option = Js.Str(Js.Get(obj, "option"))
                    outcome = Js.Num(Js.Get(obj, "outcome"))
                    metadata = Js.Obj(Js.Get(obj, "metadata"))
                }
            } catch (JsonException) {
                break
            } catch (ArgumentException) {
                break
            }
            guard let caseId = id, let caseOption = option, let caseOutcome = outcome else {
                break
            }
            let v = [d]float32
            Buffer.BlockCopy(bytes, row * d * 4, v, 0, d * 4)
            try {
                memory.Add(caseId, caseOption, v, caseOutcome, metadata)
            } catch (ContractError) {
                break
            }
            row += 1
            position = end + 1
        }
        // Healthy stores require no writes; only repair the unmatched tails or missing files.
        let vectorLength = int64(row) * rowBytes
        if !vectorsExist || int64(bytes.Length) != vectorLength {
            using let vectors = FileStream(vectorsPath, FileMode.OpenOrCreate, FileAccess.Write)
            vectors.SetLength(vectorLength)
            vectors.Flush(true)
        }
        if !casesExist || position != text.Length {
            let repaired = Encoding.UTF8.GetBytes(text.Substring(0, position))
            let pending = casesPath + ".pending"
            try {
                WriteCases(pending, repaired)
                File.Move(pending, casesPath, true)
            } finally {
                File.Delete(pending)
            }
        }
    }

    private func WriteCases(path string, bytes[]byte) {
        using let output = FileStream(path, FileMode.Create, FileAccess.Write)
        output.Write(bytes, 0, bytes.Length)
        output.Flush(true)
    }

    public func Add(id string, option string, vector[]float32, outcome float64, metadata JsonObject? = nil) {
        AddWithStreams(
            id,
            option,
            vector,
            outcome,
            metadata,
            path -> FileStream(path, FileMode.Append, FileAccess.Write)
        )
    }

    internal func AddWithStreams(
        id string,
        option string,
        vector[]float32,
        outcome float64,
        metadata JsonObject?,
        openAppend Func[string, FileStream]
    ) {
        lock gate {
            if let failure = writeFailure {
                throw InvalidOperationException(
                    "Outcome store writes are disabled after append cleanup failed; repair/reopen the store",
                    failure
                )
            }
            let snapshot = [vector.Length]float32
            Array.Copy(vector, snapshot, vector.Length)
            InMemoryOutcomeStore.ValidateCase(Tag, id, option, snapshot, outcome)
            let storedMetadata = metadata?.DeepClone() as JsonObject
            let o = JsonObject()
            o["id"] = id
            o["option"] = option
            o["outcome"] = outcome
            if let m = storedMetadata {
                o["metadata"] = m.DeepClone()
            }
            let bytes = [snapshot.Length * 4]byte
            Buffer.BlockCopy(snapshot, 0, bytes, 0, bytes.Length)
            let record = Encoding.UTF8.GetBytes(Js.Write(o, true) + "\n")
            var vectorStream FileStream? = nil
            var caseStream FileStream? = nil
            let failures = List[Exception]()
            var unusable = false
            try {
                let vectors = openAppend(Path.Combine(directory, "vectors.f32"))
                vectorStream = vectors
                let cases = openAppend(Path.Combine(directory, "cases.jsonl"))
                caseStream = cases
                let vectorLength = vectors.Length
                let caseLength = cases.Length
                try {
                    vectors.Write(bytes, 0, bytes.Length)
                    vectors.Flush(true)
                    cases.Write(record, 0, record.Length)
                    cases.Flush(true)
                } catch (e Exception) {
                    failures.Add(e)
                    try {
                        vectors.SetLength(vectorLength)
                        vectors.Flush(true)
                    } catch (rollback Exception) {
                        unusable = true
                        failures.Add(rollback)
                    }
                    try {
                        cases.SetLength(caseLength)
                        cases.Flush(true)
                    } catch (rollback Exception) {
                        unusable = true
                        failures.Add(rollback)
                    }
                }
            } catch (e Exception) {
                failures.Add(e)
            } finally {
                if let stream = caseStream {
                    try {
                        stream.Dispose()
                    } catch (e Exception) {
                        unusable = true
                        failures.Add(e)
                    }
                }
                if let stream = vectorStream {
                    try {
                        stream.Dispose()
                    } catch (e Exception) {
                        unusable = true
                        failures.Add(e)
                    }
                }
            }
            if failures.Count > 0 {
                let failure Exception = if failures.Count == 1 {
                    failures[0]
                } else {
                    AggregateException(
                        "Outcome store append/cleanup failed; see original, rollback and disposal errors",
                        failures
                    )
                }
                if unusable {
                    writeFailure = failure
                }
                ExceptionDispatchInfo.Capture(failure).Throw()
            }
            memory.Add(id, option, snapshot, outcome, storedMetadata)
        }
    }

    public func Search(queries[][]float32, options[]string, k int32, filters JsonObject?, exactMatch bool) Dictionary[
        string,
        [][]Evidence
    ] {
        return memory.Search(queries, options, k, filters, exactMatch)
    }

    public func Export() Dictionary[string, OptionCases] -> memory.Export()
}
