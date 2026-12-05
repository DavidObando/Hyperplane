package Hyperplane

import System
import System.Collections.Concurrent
import System.Collections.Generic
import System.Text.Json.Nodes
import System.Text.RegularExpressions

// A pinned reader: profile ID, reader model, immutable revision, vector dimension and prompt protocol.
// Vectors are only comparable within one profile; profiles are not alignments.
public data class EmbedderProfile(Id string, Reader string, Revision string, Dimensions int32, Prompt string) {
    public func Check(profile string, revision string) {
        if profile != Id || revision != Revision {
            throw ContractError(
                "profile_mismatch",
                "Profile mismatch: re-embed and re-register; profiles are not alignments"
            )
        }
    }
}

// Constants for the venn-1 profile and its published decision head (markrussinovich/venn-1).
public shared class Venn1 {
    public const ProfileId string = "venn-1"
    public const ReaderId string = "google/embeddinggemma-2"
    public const ReaderRevision string = "f9972ac22e696a105c482202646979e33e4b5a1e"
    public const Dimensions int32 = 768
    public const Prompt string = "Classification"
    public const HeadRepository string = "markrussinovich/venn-1"
    public const HeadRevision string = "e618a6919e5a15c6ced46c9874424363c2955283"
    public const HeadSha256 string = "03c62c7fbc5f5d6b49e171084c9b64291a1201b4cf967b5abbc9ebcfa3137aa9"
    public const HeadConfigSha256 string = "bc0a852fd28ff2112e32be26e40b7f5ce1b2429feb2a8c992ac81fe8e16024f1"

    public prop Profile EmbedderProfile -> EmbedderProfile(ProfileId, ReaderId, ReaderRevision, Dimensions, Prompt)
}

// Registry of non-experimental profiles that vector tags may name. venn-1 is always known.
public shared class Profiles {
    private let known ConcurrentDictionary[string, EmbedderProfile] = ConcurrentDictionary[string, EmbedderProfile]()

    public func Register(profile EmbedderProfile) {
        if profile.Id.StartsWith("experimental:") {
            throw ContractError("profile_name", "Experimental profiles are not registered; tag them directly")
        }
        if profile.Id == Venn1.ProfileId && profile != Venn1.Profile {
            throw ContractError("profile_name", "venn-1 is pinned and cannot be redefined")
        }
        known[profile.Id] = profile
    }

    public func TryGet(id string) EmbedderProfile? {
        if id == Venn1.ProfileId {
            return Venn1.Profile
        }
        if known.TryGetValue(id, out let p) {
            return p
        }
        return nil
    }

    public func IsExperimental(id string) bool -> id.StartsWith("experimental:")
}

// Provenance carried by every stored vector: profile, revision, representation, dimension and field order.
// Profiles starting with `experimental:` name an alternative reader and require a 40-hex commit revision.
public class VectorTag : IEquatable[VectorTag] {
    public let Profile string
    public let Revision string
    public let Representation string
    public let Dimensions int32
    public let Fields[]string

    public init(profile string, revision string, representation string, dimensions int32, fields[]?string = nil) {
        Profile = profile
        Revision = revision
        Representation = representation
        Dimensions = dimensions
        Fields = fields ?? []string{}
        if profile.StartsWith("experimental:") {
            if profile.Length < 14 || profile.Length > 128 || !IsLowerHex40(revision) {
                throw ContractError("vector_tag", "Experimental readers require a named profile and immutable revision")
            }
        } else {
            guard let known = Profiles.TryGet(profile) else {
                throw ContractError(
                    "vector_tag",
                    "Unknown profile '$profile'; register it or use an experimental: profile"
                )
            }
            known.Check(profile, revision)
        }
        if representation.Length < 1 || representation.Length > 128 || dimensions < 1 || dimensions > 16384 {
            throw ContractError("vector_tag", "Invalid vector representation tag")
        }
        let seen = HashSet[string]()
        for f in Fields {
            if f.Length == 0 || !seen.Add(f) {
                throw ContractError("vector_tag", "Invalid vector representation tag")
            }
        }
    }

    private init(source VectorTag) {
        Profile = source.Profile
        Revision = source.Revision
        Representation = source.Representation
        Dimensions = source.Dimensions
        Fields = [source.Fields.Length]string
        Array.Copy(source.Fields, Fields, Fields.Length)
    }

    internal func Copy() VectorTag -> VectorTag(this)

    shared {
        // The text tag of the venn-1 profile.
        public prop Text VectorTag -> VectorTag(Venn1.ProfileId, Venn1.ReaderRevision, "text-classification", 768)

        // Parses a complete tag object (exactly profile, revision, representation, dimensions, fields).
        public func Parse(node JsonNode?) VectorTag {
            guard let obj = Js.Obj(node) else {
                throw ContractError("vector_tag", "Provide the complete vector tag")
            }
            let expected = HashSet[string]{"profile", "revision", "representation", "dimensions", "fields"}
            var count = 0
            for kv in obj {
                if !expected.Contains(kv.Key) {
                    throw ContractError("vector_tag", "Provide the complete vector tag")
                }
                count += 1
            }
            if count != 5 {
                throw ContractError("vector_tag", "Provide the complete vector tag")
            }
            guard let profile = Js.Str(obj["profile"]), let revision = Js.Str(obj["revision"]),
            let representation = Js.Str(obj["representation"]), let dims = Js.Int(obj["dimensions"]),
            let fieldsArr = Js.Arr(obj["fields"]) else {
                throw ContractError("vector_tag", "Invalid vector representation tag")
            }
            let fields = [fieldsArr.Count]string
            for i in 0 ... fieldsArr.Count {
                guard let f = Js.Str(fieldsArr[i]) else {
                    throw ContractError("vector_tag", "Tag fields must be an ordered array of strings")
                }
                fields[i] = f
            }
            return VectorTag(profile, revision, representation, dims, fields)
        }
    }

    public func ToJson() JsonObject {
        let o = JsonObject()
        o["profile"] = Profile
        o["revision"] = Revision
        o["representation"] = Representation
        o["dimensions"] = Dimensions
        o["fields"] = Js.FromStrings(Fields)
        return o
    }

    // Throws unless `other` is exactly this tag.
    public func Check(other VectorTag) {
        if !Equals(other) {
            throw ContractError(
                "vector_tag_mismatch",
                "Vector tag mismatch: re-embed the store; layouts are not interchangeable"
            )
        }
    }

    public func Equals(other VectorTag?) bool {
        guard let o = other else {
            return false
        }
        if Profile != o.Profile ||
            Revision != o.Revision ||
            Representation != o.Representation ||
            Dimensions != o.Dimensions {
            return false
        }
        if Fields.Length != o.Fields.Length {
            return false
        }
        for i in 0 ... Fields.Length {
            if Fields[i] != o.Fields[i] {
                return false
            }
        }
        return true
    }

    public override func Equals(obj object?) bool {
        if let t = obj as VectorTag {
            return Equals(t)
        }
        return false
    }

    public override func GetHashCode() int32 -> HashCode.Combine(
        Profile,
        Revision,
        Representation,
        Dimensions,
        Fields.Length
    )

    public override func ToString() string -> Js.Write(ToJson(), true)

    private func IsLowerHex40(value string) bool {
        if value.Length != 40 {
            return false
        }
        for c in value {
            let isDigit = c >= '0' && c <= '9'
            let isLowerHex = c >= 'a' && c <= 'f'
            if !isDigit && !isLowerHex {
                return false
            }
        }
        return true
    }
}
