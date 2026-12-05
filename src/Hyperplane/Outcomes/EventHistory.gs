package Hyperplane

import System
import System.Collections.Generic
import System.Text
import System.Text.Json.Nodes

// In-memory, append-only, content-addressed decision-event DAG with single-parent branching (Venn `EventHistory`).
// Each event is canonical JSON hashed with SHA-256; IDs match Venn's for the same content. Records observed and
// hypothetical decisions without confusing them; it is not a database, encryption boundary or causal state machine.
public class EventHistory {
    private let events Dictionary[string, []byte] = Dictionary[string, []byte]()
    private let gate Object = Object()
    public let MaxEventBytes int32

    public init(maxEventBytes int32 = 65536) {
        if maxEventBytes < 1 || maxEventBytes > 1048576 {
            throw ArgumentOutOfRangeException("maxEventBytes", "must be between 1 and 1048576")
        }
        MaxEventBytes = maxEventBytes
    }

    public prop Count int32 {
        get {
            lock gate {
                return events.Count
            }
        }
    }

    // Appends an event and returns its content-addressed ID. `observed` separates measured outcomes from proposed or
    // simulated events. Provenance must carry nonempty string `source` and `revision`.
    public func Append(
        branch string,
        kind string,
        payload JsonNode?,
        provenance JsonObject,
        observed bool,
        parent string? = nil
    ) string {
        if let p = parent {
            var found = false
            lock gate {
                found = events.ContainsKey(p)
            }
            if !found {
                throw ContractError("history", "Unknown event ID")
            }
        }
        if branch.Length == 0 || kind.Length == 0 {
            throw ContractError("history", "Branch and event kind must be nonempty strings")
        }
        for key in[]string{"source", "revision"} {
            let s = Js.Str(Js.Get(provenance, key))
            if s == nil || s.Length == 0 {
                throw ContractError("history", "Provenance must provide nonempty source and revision")
            }
        }
        let record = JsonObject()
        record["parent"] = if let p = parent {
            JsonValue.Create(p)
        } else {
            nil
        }
        record["branch"] = branch
        record["kind"] = kind
        record["payload"] = payload?.DeepClone()
        record["provenance"] = provenance.DeepClone()
        record["observed"] = observed
        var text string
        try {
            text = CanonicalJson.Serialize(record)
        } catch (e ContractError) {
            throw ContractError("history", "History events require finite JSON data")
        }
        let encoded = Encoding.UTF8.GetBytes(text)
        if encoded.Length > MaxEventBytes {
            throw ContractError("history", "History event exceeds the configured byte limit")
        }
        let id = Hashing.Sha256Hex(encoded)
        lock gate {
            if events.TryGetValue(id, out let existing) {
                if !existing.AsSpan().SequenceEqual(encoded) {
                    throw ContractError("history", "Digest collision for different event content")
                }
            }
            events[id] = encoded
        }
        return id
    }

    // A detached event record with its `id`; unknown or tampered IDs are rejected.
    public func Get(id string) JsonObject {
        var encoded[]?byte = nil
        lock gate {
            if events.TryGetValue(id, out let e) {
                encoded = e
            }
        }
        guard let bytes = encoded else {
            throw ContractError("history", "Unknown event ID")
        }
        if Hashing.Sha256Hex(bytes) != id {
            throw ContractError("history", "Stored event content hash mismatch")
        }
        let parsed = JsonNode.Parse(bytes)!!.AsObject()
        let r = JsonObject()
        r["id"] = id
        for kv in parsed {
            r[kv.Key] = kv.Value?.DeepClone()
        }
        return r
    }

    // Root-to-head events; branches never import sibling events.
    public func Lineage(id string) List[JsonObject] {
        let path = List[JsonObject]()
        let seen = HashSet[string]()
        var current string? = id
        while let c = current {
            let ev = Get(c)
            if !seen.Add(c) {
                throw ContractError("history", "Cycle in history store")
            }
            path.Add(ev)
            current = Js.Str(ev["parent"])
        }
        path.Reverse()
        return path
    }
}
