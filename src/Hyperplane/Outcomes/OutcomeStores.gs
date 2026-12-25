package Hyperplane

import System
import System.Collections.Generic
import System.IO
import System.IO.MemoryMappedFiles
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

// Only the exact-hit shortcut uses this key. Distances always use the original float32 vectors.
public enum OutcomeExactMatchPolicy {
    VennFloat16,
    Float32
}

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
    // app-owned metadata, applied before the k-NN (never as a post-filter). With exactMatch, the first eligible
    // case with the store's exact key (by default Venn float16) is returned alone at distance 0.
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
// Readers snapshot partitions under a short lock, then rank without holding it.
public class InMemoryOutcomeStore : IWritableOutcomeStore {
    private class PartitionSnapshot {
        public let Ids[]string
        public let Vectors[][]float32
        public let Outcomes[]float64
        public let Metadata[]JsonObject?
        public let Offsets[]int64
        private var index OutcomeCandidateIndex? = nil
        private let indexGate Object = Object()

        public init(partition Partition) {
            Ids = partition.Ids.ToArray()
            Vectors = partition.Vectors.ToArray()
            Outcomes = partition.Outcomes.ToArray()
            Metadata = partition.Metadata.ToArray()
            Offsets = partition.Offsets.ToArray()
        }

        public func GetIndex() OutcomeCandidateIndex {
            using let reader = OperationScope.Acquire(indexGate)
            if let existing = index {
                return existing
            }
            let created = OutcomeCandidateIndex(Vectors)
            index = created
            return created
        }
    }

    private class Partition {
        public let Ids List[string] = List[string]()
        public let Vectors List[[]float32] = List[[]float32]()
        public let Outcomes List[float64] = List[float64]()
        public let Metadata List[JsonObject?] = List[JsonObject?]()
        public let Offsets List[int64] = List[int64]()
        public let Exact Dictionary[string, List[int32]] = Dictionary[string, List[int32]]()
        public var Snapshot PartitionSnapshot? = nil

        public func GetSnapshot() PartitionSnapshot {
            if let existing = Snapshot {
                return existing
            }
            let created = PartitionSnapshot(this)
            Snapshot = created
            return created
        }
    }

    private let partitions Dictionary[string, Partition] = Dictionary[string, Partition]()
    private let order List[string] = List[string]()
    private let gate Object = Object()
    private let tag VectorTag
    private let mapped MemoryMappedViewAccessor?
    private let candidateCount int32
    private let policy OutcomeExactMatchPolicy

    public convenience init(tag VectorTag) {
        init(tag, OutcomeExactMatchPolicy.VennFloat16, 0, nil)
    }

    public convenience init(tag VectorTag, exactMatchPolicy OutcomeExactMatchPolicy) {
        init(tag, exactMatchPolicy, 0, nil)
    }

    internal init(
        tag VectorTag,
        exactMatchPolicy OutcomeExactMatchPolicy,
        candidates int32,
        view MemoryMappedViewAccessor?
    ) {
        ValidatePolicy(exactMatchPolicy)
        this.tag = tag.Copy()
        policy = exactMatchPolicy
        mapped = view
        candidateCount = candidates
    }

    public prop Tag VectorTag -> tag.Copy()
    public prop ExactMatchPolicy OutcomeExactMatchPolicy -> policy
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
        let copy = [vector.Length]float32
        Array.Copy(vector, copy, vector.Length)
        AppendRow(id, option, copy, outcome, metadata?.DeepClone() as JsonObject, 0L)
    }

    // Takes ownership of the row, or retains only its file offset when backed by a mapped view.
    internal func AppendRow(
        id string,
        option string,
        vector[]float32,
        outcome float64,
        metadata JsonObject?,
        offset int64
    ) {
        ValidateCase(tag, id, option, vector, outcome)
        let fingerprint = Fingerprint(vector, policy)
        lock gate {
            var p = partitions.GetValueOrDefault(option)
            if p == nil {
                p = Partition()
                partitions[option] = p
                order.Add(option)
            }
            let part = p
            if !part.Exact.ContainsKey(fingerprint) {
                part.Exact[fingerprint] = List[int32]()
            }
            part.Exact[fingerprint].Add(part.Ids.Count)
            part.Ids.Add(id)
            if mapped == nil {
                part.Vectors.Add(vector)
            } else {
                part.Offsets.Add(offset)
            }
            part.Outcomes.Add(outcome)
            part.Metadata.Add(metadata)
            part.Snapshot = nil
        }
    }

    public func Export() Dictionary[string, OptionCases] {
        let result = Dictionary[string, OptionCases]()
        using let reader = OperationScope.Acquire(gate)
        for option in order {
            OperationScope.Check()
            let p = partitions[option]
            let vectors = [p.Ids.Count][]float32
            for i in 0 ... vectors.Length {
                OperationScope.Check()
                let copy = [tag.Dimensions]float32
                if let view = mapped {
                    ReadMapped(view, p.Offsets[i], copy)
                } else {
                    Array.Copy(p.Vectors[i], copy, copy.Length)
                }
                vectors[i] = copy
            }
            result[option] = OptionCases(vectors, p.Outcomes.ToArray())
        }
        return result
    }

    private func ReadVector(snap PartitionSnapshot, pos int32, scratch[]float32)[]float32 {
        if let view = mapped {
            ReadMapped(view, snap.Offsets[pos], scratch)
            return scratch
        }
        return snap.Vectors[pos]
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
            if q.Length != tag.Dimensions || !VectorMath.IsFinite(q) {
                throw ContractError(
                    "outcome_query",
                    "Search queries must be finite ${tag.Dimensions}-dimensional vectors"
                )
            }
        }
        let queryFingerprints = if exactMatch && k > 0 {
            let fps = [queries.Length]string
            for r in 0 ... queries.Length {
                OperationScope.Check()
                fps[r] = Fingerprint(queries[r], policy)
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
        let scratch = if mapped != nil {
            [tag.Dimensions]float32
        } else {
            []float32{}
        }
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
            let budget = Math.Max(k, candidateCount)
            let indexed = candidateCount > 0 && budget < snap.Ids.Length
            var eligible = List[int32]()
            if !indexed && filters != nil {
                for i in 0 ... snap.Ids.Length {
                    OperationScope.Check()
                    if Matches(snap.Metadata[i], filters) {
                        eligible.Add(i)
                    }
                }
            }
            let allRows = !indexed && filters == nil
            let count = if indexed || allRows {
                Math.Min(k, snap.Ids.Length)
            } else {
                Math.Min(k, eligible.Count)
            }
            let heapDist = [count]float64
            let heapPos = [count]int32
            for r in 0 ... queries.Length {
                OperationScope.Check()
                let q = queries[r]
                if let exactTable = exactMatches {
                    if let exactRows = exactTable[oi * queries.Length + r] {
                        for pos in exactRows {
                            OperationScope.Check()
                            if !Matches(snap.Metadata[pos], filters) {
                                continue
                            }
                            if policy == OutcomeExactMatchPolicy.Float32 &&
                                !SameBits(q, ReadVector(snap, pos, scratch)) {
                                continue
                            }
                            rows[r] = []Evidence{Evidence(snap.Ids[pos], snap.Outcomes[pos], 0.0)}
                            break
                        }
                        if rows[r].Length == 1 {
                            continue
                        }
                    }
                }
                if indexed {
                    eligible = snap.GetIndex().Candidates(q, budget, snap.Metadata, filters)
                }
                let candidates = if allRows {
                    snap.Ids.Length
                } else {
                    eligible.Count
                }
                // Maintain a bounded max-heap of size `count` ordered by worst (distance, position) at root.
                var heapSize = 0
                for e in 0 ... candidates {
                    if e == 1 {
                        OperationProbe.Reach("builtin-search")
                    }
                    OperationScope.Check()
                    let pos = if allRows {
                        e
                    } else {
                        eligible[e]
                    }
                    let dist = VectorMath.SquaredDistance(q, ReadVector(snap, pos, scratch))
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
        private func ReadMapped(view MemoryMappedViewAccessor, offset int64, row[]float32) {
            if view.ReadArray[float32](offset, row, 0, row.Length) != row.Length {
                throw EndOfStreamException("Incomplete mapped outcome vector")
            }
        }

        private func SameBits(a[]float32, b[]float32) bool {
            for i in 0 ... a.Length {
                if BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i]) {
                    return false
                }
            }
            return true
        }

        internal func ValidatePolicy(exactMatchPolicy OutcomeExactMatchPolicy) {
            if exactMatchPolicy != OutcomeExactMatchPolicy.VennFloat16 &&
                exactMatchPolicy != OutcomeExactMatchPolicy.Float32 {
                throw ArgumentOutOfRangeException("exactMatchPolicy")
            }
        }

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

        public func Fingerprint(vector[]float32) string -> Fingerprint(vector, OutcomeExactMatchPolicy.VennFloat16)

        // SHA-256 of the little-endian key. Full-precision hits are also checked bit for bit.
        public func Fingerprint(vector[]float32, exactMatchPolicy OutcomeExactMatchPolicy) string {
            ValidatePolicy(exactMatchPolicy)
            if exactMatchPolicy == OutcomeExactMatchPolicy.Float32 {
                let full = [vector.Length * 4]byte
                for i in 0 ... vector.Length {
                    let bits = BitConverter.SingleToUInt32Bits(vector[i])
                    for j in 0 ... 4 {
                        full[4 * i + j] = byte((bits >> (8 * j)) & 0xFFU)
                    }
                }
                return Convert.ToHexString(SHA256.HashData(full))
            }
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

    private init(directory string, tag VectorTag, policy OutcomeExactMatchPolicy) {
        this.directory = directory
        memory = InMemoryOutcomeStore(tag, policy)
    }

    shared {
        // Opens the store at `directory`, creating it with `tag` when it does not exist.
        public func Open(directory string, tag VectorTag? = nil) FileOutcomeStore {
            return OpenCore(directory, tag, nil)
        }

        public func Open(directory string, tag VectorTag?, exactMatchPolicy OutcomeExactMatchPolicy) FileOutcomeStore {
            InMemoryOutcomeStore.ValidatePolicy(exactMatchPolicy)
            return OpenCore(directory, tag, exactMatchPolicy)
        }

        private func OpenCore(directory string, tag VectorTag?, requested OutcomeExactMatchPolicy?) FileOutcomeStore {
            Directory.CreateDirectory(directory)
            let meta = Path.Combine(directory, "store.json")
            let existing = File.Exists(meta)
            var storeTag VectorTag
            var policy = requested ?? OutcomeExactMatchPolicy.VennFloat16
            if existing {
                let (savedTag, savedPolicy) = OutcomeStoreFiles.ReadManifest(directory, tag)
                if let expected = requested && expected != savedPolicy {
                    throw ContractError("outcome_store", "Exact-match policy does not match the stored policy")
                }
                storeTag = savedTag
                policy = savedPolicy
            } else {
                guard let t = tag else {
                    throw ContractError("outcome_store", "A new store needs its vector tag")
                }
                storeTag = t.Copy()
                let o = JsonObject()
                o["format_version"] = 1
                if policy == OutcomeExactMatchPolicy.Float32 {
                    o["format_version"] = 2
                    o["exact_match_policy"] = "float32"
                }
                o["tag"] = storeTag.ToJson()
                let metaBytes = Encoding.UTF8.GetBytes(Js.Write(o, true, true) + "\n")
                OutcomeStoreFiles.CheckRecordSize(metaBytes.Length)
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
            let store = FileOutcomeStore(directory, storeTag, policy)
            OutcomeStoreFiles.Load(directory, store.memory, !existing, true)
            return store
        }
    }

    public prop Tag VectorTag -> memory.Tag
    public prop ExactMatchPolicy OutcomeExactMatchPolicy -> memory.ExactMatchPolicy
    public prop ReadAfterWrite string -> "immediate in-process; durable after both append flushes; recovery keeps the consistent prefix"
    public prop Distance string -> "squared_l2"
    public prop Count int32 -> memory.Count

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
            OutcomeStoreFiles.CheckRecordSize(record.Length - 1)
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
            memory.AppendRow(id, option, snapshot, outcome, storedMetadata, 0L)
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
