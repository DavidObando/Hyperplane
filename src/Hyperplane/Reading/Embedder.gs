package Hyperplane

import System
import System.Collections.Generic
import System.IO
import System.Linq
import System.Security.Cryptography
import System.Text
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks

// A frozen reader: turns text into unit vectors under one pinned profile.
public interface IEmbedder {
    prop Profile EmbedderProfile {
        get;
    }

    // Returns one row per text, each with Profile.Dimensions values.
    func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32;

    func EmbedAsync(texts[]string, cancellationToken CancellationToken = default(CancellationToken)) Task[[][]float32] {
        return EmbedderDefaults.EmbedAsync(this, texts, cancellationToken)
    }
}

// Optional per-row information. Nil means the reader cannot establish the value.
public data class EmbeddingInfo(TokenCount int32?, Truncated bool?)

public data class EmbeddingRow(Vector[]float32, Info EmbeddingInfo?)

// A read-only projection of a cached row. ToArray returns caller-owned storage.
public class EmbeddingView {
    private let row EmbeddingRow
    internal init(value EmbeddingRow) {
        row = value
    }
    public prop Vector ReadOnlySpan[float32] -> row.Vector.AsSpan()
    public prop Info EmbeddingInfo? -> row.Info

    public func ToArray()[]float32 -> row.Vector.ToArray()
}

public interface IEmbedderWithInfo : IEmbedder {
    func EmbedWithInfo(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[]EmbeddingRow;

    func EmbedWithInfoAsync(texts[]string, cancellationToken CancellationToken = default(CancellationToken)) Task[
        []EmbeddingRow
    ];
}

// Optional negative capability: false means no input can provide information for this reader.
public interface IEmbeddingInfoAvailability {
    prop MayProvideEmbeddingInfo bool {
        get;
    }
}

public shared class EmbeddingInformation {
    public func Wrap(rows[][]float32)[]EmbeddingRow {
        let result = [rows.Length]EmbeddingRow
        for i in 0 ... rows.Length {
            result[i] = EmbeddingRow(rows[i], nil)
        }
        return result
    }

    public func Vectors(rows[]EmbeddingRow)[][]float32 {
        let result = [rows.Length][]float32
        for i in 0 ... rows.Length {
            result[i] = rows[i].Vector
        }
        return result
    }
}

public shared class EmbedderDefaults {
    public func EmbedAsync(embedder IEmbedder, texts[]string, cancellationToken CancellationToken) Task[[][]float32] {
        return Task.Run(() -> embedder.Embed(texts, cancellationToken))
    }
}

// Content-addressed key for a cached embedding: SHA-256 of [reader, revision, prompt, dimensions, text].
public shared class EmbeddingKeys {
    public func Key(profile EmbedderProfile, text string) string {
        let arr = JsonArray()
        Js.Add(arr, JsonValue.Create(profile.Reader))
        Js.Add(arr, JsonValue.Create(profile.Revision))
        Js.Add(arr, JsonValue.Create("text-only"))
        Js.Add(arr, JsonValue.Create(profile.Prompt))
        Js.Add(arr, JsonValue.Create(profile.Dimensions))
        Js.Add(arr, JsonValue.Create(text))
        return Hashing.Sha256Hex(Encoding.UTF8.GetBytes(Js.Write(arr)))
    }

    public func ReaderKey(identity ReaderIdentity, text string) string {
        let arr = JsonArray()
        Js.Add(arr, JsonValue.Create("hyperplane-reader-cache-v1"))
        Js.Add(arr, identity.ToJson())
        Js.Add(arr, JsonValue.Create(text))
        return Hashing.Sha256Hex(CanonicalJson.Serialize(arr))
    }
}

public shared class Hashing {
    public func Sha256Hex(bytes[]byte) string -> Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant()

    public func Sha256Hex(text string) string -> Sha256Hex(Encoding.UTF8.GetBytes(text))

    public func Sha256File(path string) string {
        using let stream = File.OpenRead(path)
        return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant()
    }

    public func Float32Bytes(rows[][]float32)[]byte {
        var total = 0
        for r in rows {
            total += r.Length
        }
        let bytes = [total * 4]byte
        var offset = 0
        for r in rows {
            Buffer.BlockCopy(r, 0, bytes, offset, r.Length * 4)
            offset += r.Length * 4
        }
        return bytes
    }

    public func Float64Bytes(values[]float64)[]byte {
        let bytes = [values.Length * 8]byte
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length)
        return bytes
    }
}

internal data class CachedEmbedding(Row EmbeddingRow, InfoChecked bool)

// Optional live validity check for readers whose frozen configuration can become unusable.
public interface IReaderValidation {
    func ValidateReader();
}

// Wraps an embedder with an in-memory LRU cache and an optional directory of float32 blobs.
public class CachedEmbedder : IEmbedderWithInfo, IEmbeddingInfoAvailability, IReaderIdentity, IReaderValidation {
    private const MaxInformationPriority = 6
    private let inner IEmbedder
    private let borrowed bool
    private let capacity int32
    private let directory string?
    private let readerIdentity ReaderIdentity?
    private let diskKeyPrefix string?
    private let diskUseCanonical bool
    private let cachedLegacyProfile EmbedderProfile?
    private let gate Object = Object()
    private let entries Dictionary[string, LinkedListNode[KeyValuePair[string, CachedEmbedding]]] = Dictionary[
        string,
        LinkedListNode[KeyValuePair[string, CachedEmbedding]]
    ]()
    private let order LinkedList[KeyValuePair[string, CachedEmbedding]] = LinkedList[
        KeyValuePair[string, CachedEmbedding]
    ]()

    public var Hits int64 = 0
    public var Misses int64 = 0

    public convenience init(inner IEmbedder, capacity int32 = 65536, directory string? = nil) {
        init(inner, capacity, directory, false)
    }

    public convenience init(inner IEmbedder, capacity int32, directory string?, allowLegacyProfileKeys bool) {
        init(inner, capacity, directory, allowLegacyProfileKeys, false)
    }

    shared {
        // Trusted callers only: all vector arrays, including duplicate rows, must be treated as immutable.
        public func Borrowed(
            inner IEmbedder,
            capacity int32 = 65536,
            directory string? = nil,
            allowLegacyProfileKeys bool = false
        ) CachedEmbedder -> CachedEmbedder(inner, capacity, directory, allowLegacyProfileKeys, true)
    }

    private init(inner IEmbedder, capacity int32, directory string?, allowLegacyProfileKeys bool, borrowed bool) {
        this.borrowed = borrowed
        this.inner = inner
        this.capacity = Math.Max(1, capacity)
        let provider = inner as IReaderIdentity
        readerIdentity = provider?.ReaderIdentity
        this.directory = if readerIdentity != nil &&
            readerIdentity.Complete ||
            (readerIdentity == nil && allowLegacyProfileKeys) {
            directory
        } else {
            nil
        }
        if let d = this.directory {
            Directory.CreateDirectory(d)
            if let identity = readerIdentity {
                diskUseCanonical = true
                cachedLegacyProfile = nil
                diskKeyPrefix = "[\"hyperplane-reader-cache-v1\"," + CanonicalJson.Serialize(identity.ToJson()) + ","
            } else {
                diskUseCanonical = false
                let profile = inner.Profile
                cachedLegacyProfile = profile
                diskKeyPrefix = LegacyProfilePrefix(profile)
            }
        } else {
            diskKeyPrefix = nil
            diskUseCanonical = false
            cachedLegacyProfile = nil
        }
    }

    private func LegacyProfilePrefix(profile EmbedderProfile) string {
        let arr = JsonArray()
        Js.Add(arr, JsonValue.Create(profile.Reader))
        Js.Add(arr, JsonValue.Create(profile.Revision))
        Js.Add(arr, JsonValue.Create("text-only"))
        Js.Add(arr, JsonValue.Create(profile.Prompt))
        Js.Add(arr, JsonValue.Create(profile.Dimensions))
        let raw = Js.Write(arr)
        return raw.Substring(0, raw.Length - 1) + ","
    }

    private func CacheKey(text string) string {
        guard let prefix = diskKeyPrefix else {
            // In-memory-only caches are scoped to a single inner embedder; text itself is an exact key.
            return text
        }
        if diskUseCanonical {
            return Hashing.Sha256Hex(prefix + CanonicalJson.Serialize(JsonValue.Create(text)) + "]")
        }
        let profile = inner.Profile
        let activePrefix = if profile == cachedLegacyProfile {
            prefix
        } else {
            LegacyProfilePrefix(profile)
        }
        return Hashing.Sha256Hex(Encoding.UTF8.GetBytes(activePrefix + Js.Write(JsonValue.Create(text)) + "]"))
    }

    public prop Profile EmbedderProfile -> inner.Profile

    // True only when this instance is configured to read and write persistent cache files.
    public prop PersistsToDisk bool -> directory != nil

    public prop ReaderIdentity ReaderIdentity? -> readerIdentity

    public func ValidateReader() {
        if let validation = inner as IReaderValidation {
            validation.ValidateReader()
        }
    }

    public prop MayProvideEmbeddingInfo bool {
        get {
            if !(inner is IEmbedderWithInfo) {
                return false
            }
            if let availability = inner as IEmbeddingInfoAvailability {
                return availability.MayProvideEmbeddingInfo
            }
            return true
        }
    }

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        let (result, keys, missing, duplicates) = ReadBatch(texts, false, cancellationToken)
        if missing.Length > 0 {
            let pending = missing.Select(i -> texts[i]).ToArray()
            FinishBatch(
                result,
                keys,
                missing,
                duplicates,
                EmbeddingInformation.Wrap(inner.Embed(pending, cancellationToken)),
                false,
                cancellationToken
            )
        }
        return ExportVectors(result)
    }

    public async func EmbedAsync(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[][]float32 {
        let (result, keys, missing, duplicates) = ReadBatch(texts, false, cancellationToken)
        if missing.Length > 0 {
            let pending = missing.Select(i -> texts[i]).ToArray()
            let rows = await inner.EmbedAsync(pending, cancellationToken).ConfigureAwait(false)
            FinishBatch(result, keys, missing, duplicates, EmbeddingInformation.Wrap(rows), false, cancellationToken)
        }
        return ExportVectors(result)
    }

    private func ExportVectors(rows[]EmbeddingRow)[][]float32 {
        let vectors = EmbeddingInformation.Vectors(rows)
        if !borrowed {
            for i in 0 ... vectors.Length {
                vectors[i] = vectors[i].ToArray()
            }
        }
        return vectors
    }

    private func ExportRows(rows[]EmbeddingRow)[]EmbeddingRow {
        if !borrowed {
            for i in 0 ... rows.Length {
                rows[i] = EmbeddingRow(rows[i].Vector.ToArray(), rows[i].Info)
            }
        }
        return rows
    }

    public func ReadOnlyRows(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingView {
        let rows = ReadInformed(texts, cancellationToken)
        return rows.Select(row -> EmbeddingView(row)).ToArray()
    }

    public func EmbedWithInfo(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        return ExportRows(ReadInformed(texts, cancellationToken))
    }

    private func ReadInformed(texts[]string, cancellationToken CancellationToken)[]EmbeddingRow {
        let (result, keys, missing, duplicates) = ReadBatch(texts, true, cancellationToken)
        if missing.Length > 0 {
            let pending = missing.Select(i -> texts[i]).ToArray()
            let rows = if let informed = inner as IEmbedderWithInfo && MayProvideEmbeddingInfo {
                informed.EmbedWithInfo(pending, cancellationToken)
            } else {
                EmbeddingInformation.Wrap(inner.Embed(pending, cancellationToken))
            }
            FinishBatch(result, keys, missing, duplicates, rows, true, cancellationToken)
        }
        return result
    }

    public async func EmbedWithInfoAsync(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        let (result, keys, missing, duplicates) = ReadBatch(texts, true, cancellationToken)
        if missing.Length > 0 {
            let pending = missing.Select(i -> texts[i]).ToArray()
            var rows[]EmbeddingRow
            if let informed = inner as IEmbedderWithInfo && MayProvideEmbeddingInfo {
                rows = await informed.EmbedWithInfoAsync(pending, cancellationToken).ConfigureAwait(false)
            } else {
                let vectors = await inner.EmbedAsync(pending, cancellationToken).ConfigureAwait(false)
                rows = EmbeddingInformation.Wrap(vectors)
            }
            FinishBatch(result, keys, missing, duplicates, rows, true, cancellationToken)
        }
        return ExportRows(result)
    }

    private func ReadBatch(texts[]string, withInfo bool, cancellationToken CancellationToken)(
        []EmbeddingRow,
        []string,
        []int32,
        Dictionary[int32, int32]
    ) {
        cancellationToken.ThrowIfCancellationRequested()
        ValidateReader()
        let result = [texts.Length]EmbeddingRow
        let missingIdx = List[int32]()
        let first = Dictionary[string, int32]()
        let cachedHits = Dictionary[string, CachedEmbedding]()
        let duplicates = Dictionary[int32, int32]()
        let keys = [texts.Length]string
        for i in 0 ... texts.Length {
            cancellationToken.ThrowIfCancellationRequested()
            keys[i] = CacheKey(texts[i])
            if cachedHits.TryGetValue(keys[i], out let cached) {
                result[i] = cached.Row
                // Restore an evicted hit without replacing a concurrently upgraded candidate.
                Remember(keys[i], cached)
                Interlocked.Increment(ref Hits)
            } else if first.TryGetValue(keys[i], out let previous) {
                duplicates[i] = previous
                Interlocked.Increment(ref Hits)
            } else {
                let entry = TryGet(keys[i], withInfo)
                if let cached = entry && (!withInfo || cached.InfoChecked || !MayProvideEmbeddingInfo) {
                    result[i] = cached.Row
                    cachedHits[keys[i]] = cached
                    Interlocked.Increment(ref Hits)
                } else {
                    first[keys[i]] = i
                    missingIdx.Add(i)
                }
            }
        }
        cancellationToken.ThrowIfCancellationRequested()
        Interlocked.Add(ref Misses, int64(missingIdx.Count))
        ValidateReader()
        return (result, keys, missingIdx.ToArray(), duplicates)
    }

    private func FinishBatch(
        result[]EmbeddingRow,
        keys[]string,
        missing[]int32,
        duplicates Dictionary[int32, int32],
        rows[]EmbeddingRow,
        infoChecked bool,
        cancellationToken CancellationToken
    ) {
        cancellationToken.ThrowIfCancellationRequested()
        ValidateReader()
        if rows.Length != missing.Length || !VectorMath.CheckRows(
            EmbeddingInformation.Vectors(rows),
            Profile.Dimensions
        ) {
            throw ContractError("reader_rows", "The reader returned invalid embedding rows", 500)
        }
        for j in 0 ... missing.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let i = missing[j]
            result[i] = rows[j]
            Put(keys[i], CachedEmbedding(rows[j], infoChecked))
            if infoChecked {
                if let selected = TryGet(keys[i], true) {
                    result[i] = selected.Row
                }
            }
            cancellationToken.ThrowIfCancellationRequested()
        }
        for duplicate in duplicates {
            result[duplicate.Key] = result[duplicate.Value]
        }
        cancellationToken.ThrowIfCancellationRequested()
        ValidateReader()
    }

    private func TryGet(key string, withInfo bool) CachedEmbedding? {
        var memory CachedEmbedding? = nil
        lock gate {
            if entries.TryGetValue(key, out let node) {
                order.Remove(node)
                order.AddFirst(node)
                memory = node.Value.Value
            }
        }
        if let cached = memory && (!withInfo || Priority(cached) == MaxInformationPriority) {
            return cached
        }
        if let d = directory {
            for suffix in[]string{
                ".embedding-true-complete",
                ".embedding-true",
                ".embedding-false-complete",
                ".embedding-false",
                ".embedding-count",
                ".embedding",
                ".embedding-partial"
            } {
                let minimum = if let cached = memory {
                    Priority(cached)
                } else {
                    -1
                }
                if StoredPriorityLimit(suffix) <= minimum {
                    continue
                }
                if let entry = ReadStoredInfo(Path.Combine(d, key + suffix), minimum) {
                    memory = entry
                }
            }
            if let cached = memory {
                return Remember(key, cached)
            }
            let expectedBytes = Profile.Dimensions * 4
            let vectorPath = Path.Combine(d, key + ".vector")
            if File.Exists(vectorPath) {
                if let bytes = ReadFile(vectorPath, expectedBytes) {
                    let v = [Profile.Dimensions]float32
                    Buffer.BlockCopy(bytes, 0, v, 0, bytes.Length)
                    if VectorMath.IsFinite(v) && VectorMath.Norm(v) > 1e-12 {
                        let entry = CachedEmbedding(EmbeddingRow(v, nil), false)
                        return Remember(key, entry)
                    }
                }
            }
            let path = Path.Combine(d, key + ".f32")
            if File.Exists(path) {
                guard let bytes = ReadFile(path, expectedBytes) else {
                    return nil
                }
                let v = [Profile.Dimensions]float32
                Buffer.BlockCopy(bytes, 0, v, 0, bytes.Length)
                if !VectorMath.IsFinite(v) || VectorMath.Norm(v) <= 1e-12 {
                    return nil
                }
                let entry = CachedEmbedding(EmbeddingRow(v, nil), false)
                return Remember(key, entry)
            }
        }
        return memory
    }

    // Category files are written only by InfoSuffix; legacy filenames can contain any priority.
    private func StoredPriorityLimit(suffix string) int32 -> switch suffix {
        case ".embedding-true-complete": MaxInformationPriority
        case ".embedding-true": 5
        case ".embedding-false-complete": 4
        case ".embedding-false": 3
        case ".embedding-count": 2
        default: MaxInformationPriority
    }

    private func ReadStoredInfo(path string, minimumPriority int32) CachedEmbedding? {
        if !File.Exists(path) {
            return nil
        }
        // Keep header and vector on one handle across atomic replacement, without buffering the vector for a header probe.
        using let stream = FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1)
        if stream.Length != 12 + Profile.Dimensions * 4 {
            return nil
        }
        using let reader = BinaryReader(stream)
        let header = reader.ReadBytes(12)
        if header.Length != 12 || BitConverter.ToInt32(header, 0) != 1 {
            return nil
        }
        let tokens = BitConverter.ToInt32(header, 4)
        let truncated = BitConverter.ToInt32(header, 8)
        if tokens < -1 || truncated < -1 || truncated > 1 {
            return nil
        }
        let info = if tokens == -1 && truncated == -1 {
            nil
        } else {
            EmbeddingInfo(
                if tokens < 0 {
                    nil
                } else {
                    tokens
                },
                if truncated < 0 {
                    nil
                } else {
                    truncated == 1
                }
            )
        }
        if InformationPriority(info, info != nil) <= minimumPriority {
            return nil
        }
        let vector = [Profile.Dimensions]float32
        let bytes = reader.ReadBytes(vector.Length * 4)
        if bytes.Length != vector.Length * 4 {
            return nil
        }
        Buffer.BlockCopy(bytes, 0, vector, 0, bytes.Length)
        if !VectorMath.IsFinite(vector) || VectorMath.Norm(vector) <= 1e-12 {
            return nil
        }
        return CachedEmbedding(EmbeddingRow(vector, info), info != nil)
    }

    private func ReadFile(path string, expectedLength int32)[]?byte {
        using let stream = FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete)
        if stream.Length != int64(expectedLength) {
            return nil
        }
        using let reader = BinaryReader(stream)
        let bytes = reader.ReadBytes(expectedLength)
        return if bytes.Length == expectedLength {
            bytes
        } else {
            nil
        }
    }

    private func Put(key string, value CachedEmbedding) {
        Remember(key, value)
        if let d = directory {
            // Vector-only and unknown results cannot overwrite an information-bearing entry.
            if !HasInfo(value.Row) {
                let bytes = [value.Row.Vector.Length * 4]byte
                Buffer.BlockCopy(value.Row.Vector, 0, bytes, 0, bytes.Length)
                let path = Path.Combine(d, key + ".vector")
                WriteAtomic(path, bytes)
                return
            }
            let bytes = [12 + value.Row.Vector.Length * 4]byte
            Buffer.BlockCopy(BitConverter.GetBytes(1), 0, bytes, 0, 4)
            var tokens = -1
            var truncated = -1
            if let info = value.Row.Info {
                if let count = info.TokenCount {
                    tokens = count
                }
                if let cut = info.Truncated {
                    truncated = if cut {
                        1
                    } else {
                        0
                    }
                }
            }
            Buffer.BlockCopy(BitConverter.GetBytes(tokens), 0, bytes, 4, 4)
            Buffer.BlockCopy(BitConverter.GetBytes(truncated), 0, bytes, 8, 4)
            Buffer.BlockCopy(value.Row.Vector, 0, bytes, 12, value.Row.Vector.Length * 4)
            let path = Path.Combine(d, key + InfoSuffix(value.Row))
            WriteAtomic(path, bytes)
        }
    }

    private func WriteAtomic(path string, bytes[]byte) {
        let tmp = path + "." + Guid.NewGuid().ToString("N") + ".tmp"
        try {
            File.WriteAllBytes(tmp, bytes)
            File.Move(tmp, path, true)
        } finally {
            try {
                if File.Exists(tmp) {
                    File.Delete(tmp)
                }
            } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
    }

    private func Remember(key string, value CachedEmbedding) CachedEmbedding {
        lock gate {
            if entries.TryGetValue(key, out let existing) {
                order.Remove(existing)
                if Priority(existing.Value.Value) >= Priority(value) {
                    order.AddFirst(existing)
                    return existing.Value.Value
                }
                entries.Remove(key)
            }

            let node = order.AddFirst(KeyValuePair[string, CachedEmbedding](key, value))
            entries[key] = node
            while entries.Count > capacity {
                let last = order.Last!!
                order.RemoveLast()
                entries.Remove(last.Value.Key)
            }
            return value
        }
    }

    private func HasInfo(row EmbeddingRow) bool {
        if let info = row.Info {
            return info.TokenCount != nil || info.Truncated != nil
        }
        return false
    }

    private func Priority(value CachedEmbedding) int32 -> InformationPriority(value.Row.Info, value.InfoChecked)

    private func InformationPriority(information EmbeddingInfo?, infoChecked bool) int32 {
        if let info = information {
            if let cut = info.Truncated {
                if cut {
                    return if info.TokenCount != nil {
                        MaxInformationPriority
                    } else {
                        5
                    }
                }
                return if info.TokenCount != nil {
                    4
                } else {
                    3
                }
            }
            if info.TokenCount != nil {
                return 2
            }
        }
        return if infoChecked {
            1
        } else {
            0
        }
    }

    private func InfoSuffix(row EmbeddingRow) string {
        let info = row.Info!!
        if let cut = info.Truncated {
            if cut {
                return if info.TokenCount != nil {
                    ".embedding-true-complete"
                } else {
                    ".embedding-true"
                }
            }
            return if info.TokenCount != nil {
                ".embedding-false-complete"
            } else {
                ".embedding-false"
            }
        }
        return ".embedding-count"
    }
}

// Hash-seeded unit vectors: identical text gives identical vectors. For tests, demos and quickstarts only;
// it carries an experimental profile and has no semantic meaning.
public class DeterministicEmbedder : IEmbedder {
    private let profile EmbedderProfile

    public init(dimensions int32 = 64, profileId string = "experimental:deterministic") {
        profile = EmbedderProfile(
            profileId,
            "hyperplane/deterministic",
            "0000000000000000000000000000000000000001",
            dimensions,
            "none"
        )
    }

    public prop Profile EmbedderProfile -> profile

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        cancellationToken.ThrowIfCancellationRequested()
        let rows = [texts.Length][]float32
        for i in 0 ... texts.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let digest = SHA256.HashData(Encoding.UTF8.GetBytes(texts[i]))
            let rng = Rng(BitConverter.ToInt64(digest, 0))
            let v = [profile.Dimensions]float32
            for j in 0 ... v.Length {
                v[j] = float32(rng.NextNormal())
            }
            rows[i] = VectorMath.Normalize(v)
        }
        return rows
    }
}
