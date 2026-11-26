package Hyperplane

import System
import System.Collections.Generic
import System.IO
import System.Security.Cryptography
import System.Text
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks

// A frozen reader: turns text into unit vectors under one pinned profile.
public interface IEmbedder {
    prop Profile EmbedderProfile { get; }

    // Returns one row per text, each with Profile.Dimensions values.
    func Embed(texts []string, cancellationToken CancellationToken = default(CancellationToken)) [][]float32;

    func EmbedAsync(texts []string, cancellationToken CancellationToken = default(CancellationToken)) Task[[][]float32] {
        return EmbedderDefaults.EmbedAsync(this, texts, cancellationToken)
    }
}

public shared class EmbedderDefaults {
    public func EmbedAsync(embedder IEmbedder, texts []string, cancellationToken CancellationToken) Task[[][]float32] {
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
}

public shared class Hashing {
    public func Sha256Hex(bytes []byte) string -> Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant()

    public func Sha256Hex(text string) string -> Sha256Hex(Encoding.UTF8.GetBytes(text))

    public func Sha256File(path string) string {
        using let stream = File.OpenRead(path)
        return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant()
    }

    public func Float32Bytes(rows [][]float32) []byte {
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

    public func Float64Bytes(values []float64) []byte {
        let bytes = [values.Length * 8]byte
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length)
        return bytes
    }
}

// Wraps an embedder with an in-memory LRU cache and an optional directory of float32 blobs.
public class CachedEmbedder : IEmbedder {
    private let inner IEmbedder
    private let capacity int32
    private let directory string?
    private let gate Object = Object()
    private let entries Dictionary[string, LinkedListNode[KeyValuePair[string, []float32]]] = Dictionary[string, LinkedListNode[KeyValuePair[string, []float32]]]()
    private let order LinkedList[KeyValuePair[string, []float32]] = LinkedList[KeyValuePair[string, []float32]]()

    public var Hits int64 = 0
    public var Misses int64 = 0

    public init(inner IEmbedder, capacity int32 = 65536, directory string? = nil) {
        this.inner = inner
        this.capacity = Math.Max(1, capacity)
        this.directory = directory
        if let d = directory {
            Directory.CreateDirectory(d)
        }
    }

    public prop Profile EmbedderProfile -> inner.Profile

    public func Embed(texts []string, cancellationToken CancellationToken = default(CancellationToken)) [][]float32 {
        let result = [texts.Length][]float32
        let missingIdx = List[int32]()
        let keys = [texts.Length]string
        for i in 0 ... texts.Length {
            keys[i] = EmbeddingKeys.Key(inner.Profile, texts[i])
            if let v = TryGet(keys[i]) {
                result[i] = v
                Interlocked.Increment(ref Hits)
            } else {
                missingIdx.Add(i)
            }
        }
        if missingIdx.Count > 0 {
            Interlocked.Add(ref Misses, int64(missingIdx.Count))
            let pending = [missingIdx.Count]string
            for j in 0 ... missingIdx.Count {
                pending[j] = texts[missingIdx[j]]
            }
            let rows = inner.Embed(pending, cancellationToken)
            for j in 0 ... missingIdx.Count {
                let i = missingIdx[j]
                result[i] = rows[j]
                Put(keys[i], rows[j])
            }
        }
        return result
    }

    private func TryGet(key string) []?float32 {
        lock gate {
            if entries.TryGetValue(key, out let node) {
                order.Remove(node)
                order.AddFirst(node)
                return node.Value.Value
            }
        }
        if let d = directory {
            let path = Path.Combine(d, key + ".f32")
            if File.Exists(path) {
                let bytes = File.ReadAllBytes(path)
                let v = [bytes.Length / 4]float32
                Buffer.BlockCopy(bytes, 0, v, 0, bytes.Length)
                Remember(key, v)
                return v
            }
        }
        return nil
    }

    private func Put(key string, value []float32) {
        Remember(key, value)
        if let d = directory {
            let bytes = [value.Length * 4]byte
            Buffer.BlockCopy(value, 0, bytes, 0, bytes.Length)
            let path = Path.Combine(d, key + ".f32")
            let tmp = path + "." + Guid.NewGuid().ToString("N") + ".tmp"
            File.WriteAllBytes(tmp, bytes)
            File.Move(tmp, path, true)
        }
    }

    private func Remember(key string, value []float32) {
        lock gate {
            if entries.TryGetValue(key, out let existing) {
                order.Remove(existing)
                entries.Remove(key)
            }
            let node = order.AddFirst(KeyValuePair[string, []float32](key, value))
            entries[key] = node
            while entries.Count > capacity {
                let last = order.Last!!
                order.RemoveLast()
                entries.Remove(last.Value.Key)
            }
        }
    }
}

// Hash-seeded unit vectors: identical text gives identical vectors. For tests, demos and quickstarts only;
// it carries an experimental profile and has no semantic meaning.
public class DeterministicEmbedder : IEmbedder {
    private let profile EmbedderProfile

    public init(dimensions int32 = 64, profileId string = "experimental:deterministic") {
        profile = EmbedderProfile(profileId, "hyperplane/deterministic", "0000000000000000000000000000000000000001", dimensions, "none")
    }

    public prop Profile EmbedderProfile -> profile

    public func Embed(texts []string, cancellationToken CancellationToken = default(CancellationToken)) [][]float32 {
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
