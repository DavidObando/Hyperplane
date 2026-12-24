package Hyperplane

import System
import System.Collections.Generic
import System.IO
import System.Linq
import System.Text
import System.Text.Json
import System.Text.Json.Nodes
import System.Threading

// A registered vector index: unit-norm rows with distinct ids and optional outcomes (labels or numbers).
public data class IndexEntry(Handle string, Vectors[][]float32, Ids[]string, Outcomes JsonArray?) {
    private var tag VectorTag? = nil
    internal var InputKind string = "vector"
    internal var ReaderIdentity ReaderIdentity? = nil
    internal var CachedOutcomeLabels CachedIndexOutcomes? = nil
    public prop Tag VectorTag? {
        get {
            if let value = tag {
                return value.Copy()
            }
            return nil
        }
    }
    internal func SetTag(value VectorTag?) {
        tag = if let v = value {
            v.Copy()
        } else {
            nil
        }
    }
}

// A prepared option question registered with `RegisterQuestion`.
public data class RegisteredQuestion(Definition JsonObject, Scorer IChoiceScorer, Labels[]string, Question[]float32) {
    internal var ReaderIdentity ReaderIdentity? = nil
}

// A question resolved to a scorer, with its labels, temperature and calibration flag.
public data class ResolvedQuestion(
    Scorer IChoiceScorer,
    Labels[]string,
    Question[]float32,
    Temperature float64,
    Calibrated bool,
    FamilyIdentity string? = nil,
    FamilyProvenance string = "generic",
    ScorerIdentity string? = nil,
    ScorerType string = "generic"
) {
    internal var Scoped ScopedCalibration? = nil
    internal var BaselineAllowed bool = true
    internal var BaselineInputKind string = ""
    internal var LegacyUnbound bool = false
}

// A resolved state: one vector, or rows when the state was plural.
public data class StateValue(Rows[][]float32, Plural bool) {
    private var tag VectorTag? = nil
    internal var InputKind string = "vector"
    internal var ReaderIdentity ReaderIdentity? = nil
    internal var EmbeddingRows[]?EmbeddingRow = nil
    public prop Tag VectorTag? {
        get {
            if let value = tag {
                return value.Copy()
            }
            return nil
        }
    }
    internal func SetTag(value VectorTag?) {
        tag = if let v = value {
            v.Copy()
        } else {
            nil
        }
    }
}

internal data class EmbeddingBatch(Rows[]EmbeddingRow, Reader ReaderIdentity?)

internal data class CalibrationRecord(Temperature float64, Binding string?)

internal data class CachedIndexOutcomes(Distinct[]string, ReferenceLabel[]int32)

internal data class PointwiseRankItem(Id string, Probability float64)

internal data class ScopedCalibration(
    Family string,
    Scope string,
    Binding string,
    StateTag string,
    Method string,
    Temperature float64,
    Slope float64,
    Intercept float64,
    Threshold float64?,
    Calibrated bool,
    Report JsonObject,
    Center float64? = nil,
    CenteredIntercept float64? = nil
) {
    private var cachedScorerIdentity string? = nil

    public prop ScorerIdentity string {
        get {
            let existing = Volatile.Read(in cachedScorerIdentity)
            if existing != nil {
                return existing
            }
            let identity = JsonObject()
            identity["format"] = "hyperplane-calibrated-scorer-v1"
            identity["scope"] = Scope
            identity["method"] = Method
            identity["temperature"] = Temperature
            identity["slope"] = Slope
            identity["intercept"] = Intercept
            if Method == "platt" {
                if let c = Center, let ci = CenteredIntercept {
                    identity["center"] = c
                    identity["centered_intercept"] = ci
                }
            }
            let hash = CanonicalJson.Sha256(identity)
            Volatile.Write(ref cachedScorerIdentity, hash)
            return hash
        }
    }
}

internal data class InlinePlan(
    Input JsonObject,
    RequestFamily string?,
    Question JsonObject,
    Kind string,
    Threshold float64?,
    Entry IFamily?,
    Resolved ResolvedQuestion?
)

// Registry dictionaries are detached at publication; built-in entries are privately owned.
internal class DecisionRegistry {
    public let Indexes Dictionary[string, IndexEntry]
    public let Questions Dictionary[string, RegisteredQuestion]
    public let Families Dictionary[string, IFamily]
    public let Identities Dictionary[IFamily, string]
    public let Bindings Dictionary[string, string]
    public let Calibrations Dictionary[string, CalibrationRecord]
    public let Scoped Dictionary[string, ScopedCalibration]
    public let Cache Dictionary[string, IChoiceScorer]
    public let CacheGate Object = Object()
    public var InlinePlans[]InlinePlan = []InlinePlan{}
    internal let VectorPlans Dictionary[string, VectorPlan] = Dictionary[string, VectorPlan]()

    public init(
        indexes Dictionary[string, IndexEntry],
        questions Dictionary[string, RegisteredQuestion],
        families Dictionary[string, IFamily],
        identities Dictionary[IFamily, string],
        bindings Dictionary[string, string],
        calibrations Dictionary[string, CalibrationRecord],
        scopedRecords Dictionary[string, ScopedCalibration],
        cache Dictionary[string, IChoiceScorer]
    ) {
        Indexes = Dictionary[string, IndexEntry](indexes)
        Questions = Dictionary[string, RegisteredQuestion](questions)
        Families = Dictionary[string, IFamily](families)
        Identities = Dictionary[IFamily, string](identities)
        Bindings = Dictionary[string, string](bindings)
        Calibrations = Dictionary[string, CalibrationRecord](calibrations)
        Scoped = Dictionary[string, ScopedCalibration](scopedRecords)
        Cache = Dictionary[string, IChoiceScorer](cache)
    }
}

// Do not expose a registry-owned scorer's mutable head or residual parameters through Question().
internal class RegistryScorerView : IChoiceScorer {
    private let scorer IChoiceScorer
    public init(scorer IChoiceScorer) {
        this.scorer = scorer
    }

    public func Logits(state[]float32)[]float64 -> scorer.Logits(state)
}

// Answers typed questions over vectors (Venn `DecisionService`): Choice, Score, Noul and IndexApply through the
// generic head or a registered family, NearestReference / SetMembership / PopulationShift over geometry, and
// nearest_outcome through the outcome service. Raises `ContractError` for invalid requests. Thread-safe.
public partial class DecisionService {
    public let Profile EmbedderProfile
    public let Dimensions int32
    public let Bundle HeadBundle
    // Provenance of the generic inference snapshot, not of fitted family scorers.
    public let HeadDirectory string?
    public let HeadConfigSha256 string?
    public let HeadWeightsSha256 string?
    public let Embedder IEmbedder?
    public let Outcomes OutcomeService
    // Reconstructed from verified persisted manifests on startup; event IDs are independent of family IDs.
    public let FamilyHistory EventHistory = EventHistory()
    public let Home string?
    public let AllowUnboundCalibration bool
    public var EmbedCount int64 = 0
    public var PrewarmCount int64 = 0
    public const PreparedCapacity = 1024
    public const MaximumTextLength = 32768
    private const InlineCharacterCapacity = 131072

    private let gate Object = Object()
    private let inferenceHead CosineAbstentionHead
    private let incompleteReaderNamespace string = Guid.NewGuid().ToString("N")
    private let genericConfiguration string
    private let genericBinding string
    private let readerGate Object = Object()
    private let familyWriter Object = Object()
    private let calibrationWriter Object = Object()
    private let diagnostics Action[DecisionDiagnostic]?
    private let notifying AsyncLocal[bool] = AsyncLocal[bool]()
    private var questionVersion int64 = 0
    private let indexes Dictionary[string, IndexEntry] = Dictionary[string, IndexEntry]()
    private let questions Dictionary[string, RegisteredQuestion] = Dictionary[string, RegisteredQuestion]()
    private var prepared Dictionary[string, IChoiceScorer] = Dictionary[string, IChoiceScorer]()
    private var calibrations Dictionary[string, CalibrationRecord] = Dictionary[string, CalibrationRecord]()
    private var scopedCalibrations Dictionary[string, ScopedCalibration] = Dictionary[string, ScopedCalibration]()
    private let families Dictionary[string, IFamily] = Dictionary[string, IFamily]()
    private let familyIdentities Dictionary[IFamily, string] = Dictionary[IFamily, string]()
    private let familyEvents Dictionary[string, string] = Dictionary[string, string]()
    private let familyBindings Dictionary[string, string] = Dictionary[string, string]()
    private let familyStore FamilyStore?
    private let calibrationPath string?
    private var registry DecisionRegistry? = nil

    // `head` defaults to the heuristic head; `home` enables persisted calibrations and families
    // (`<home>/registry/calibrations.json`, `<home>/registry/families/`); `familyLoader` reloads stored families.
    public init(
        head HeadBundle? = nil,
        embedder IEmbedder? = nil,
        home string? = nil,
        profile EmbedderProfile? = nil,
        outcomes OutcomeService? = nil,
        familyLoader Func[JsonObject, string, IFamily]? = nil,
        allowUnboundCalibration bool = false,
        diagnostics Action[DecisionDiagnostic]? = nil
    ) {
        this.diagnostics = diagnostics
        let startup = List[DecisionDiagnostic]()
        AllowUnboundCalibration = allowUnboundCalibration
        Embedder = embedder
        var p = profile ?? Venn1.Profile
        if let e = embedder {
            p = e.Profile
        }
        Profile = p
        Dimensions = p.Dimensions
        let bundle = head ?? HeadBundle.Heuristic(p.Dimensions)
        if bundle.Head.Dimensions != p.Dimensions {
            throw ArgumentException(
                "The head expects ${bundle.Head.Dimensions}-dimensional vectors but the profile has ${p.Dimensions}"
            )
        }
        if bundle.VerifiedConfigSha256 != nil && p != Venn1.Profile {
            throw ContractError(
                "head_profile",
                "The loaded venn-1 head requires the pinned reader, revision and Classification prompt. Use a heuristic or fitted family for other profiles."
            )
        }
        Bundle = bundle
        inferenceHead = bundle.Head.Clone()
        if bundle.MatchesVerified(inferenceHead) {
            HeadDirectory = bundle.Directory
            HeadConfigSha256 = bundle.VerifiedConfigSha256
            HeadWeightsSha256 = bundle.VerifiedWeightsSha256
        } else {
            HeadDirectory = nil
            HeadConfigSha256 = nil
            HeadWeightsSha256 = nil
        }
        genericConfiguration = CalculateGenericConfiguration(inferenceHead)
        genericBinding = "generic:" + genericConfiguration
        if diagnostics != nil {
            startup.Add(
                DecisionDiagnostic(
                    "head",
                    if bundle.IsHeuristic {
                        "heuristic"
                    } else if HeadWeightsSha256 != nil {
                        "verified"
                    } else {
                        "unverified"
                    },
                    nil,
                    nil,
                    genericConfiguration
                )
            )
        }
        Outcomes = outcomes ?? OutcomeService()
        Home = home
        if let h = home {
            let registry = Path.Combine(h, "registry")
            System.IO.Directory.CreateDirectory(registry)
            let path = Path.Combine(registry, "calibrations.json")
            calibrationPath = path
            var calibrationStatus = "absent"
            if File.Exists(path) {
                try {
                    guard let stored = Js.Obj(Js.Parse(File.ReadAllText(path))) else {
                        throw InvalidDataException("Invalid calibrations object")
                    }
                    var records = stored
                    if stored.ContainsKey("version") {
                        let version = Js.Int(stored["version"])
                        if (version != 1 && version != 2) ||
                            stored.Count != (
                            if version == 2 {
                                3
                            } else {
                                2
                            }
                        ) {
                            throw InvalidDataException("Unsupported calibration file version")
                        }
                        records = Js.Obj(stored["records"]) ?? throw InvalidDataException("Invalid calibration records")
                        if version == 2 {
                            let scoped = Js.Obj(stored["scoped"]) ??
                                throw InvalidDataException("Invalid scoped calibrations")
                            for kv in scoped {
                                let record = ReadScopedCalibration(kv.Value)
                                if kv.Key != ScopedKey(record.Family) {
                                    throw InvalidDataException("Invalid scoped calibration key")
                                }
                                scopedCalibrations[kv.Key] = record
                            }
                        }
                    }
                    for kv in records {
                        let obj = Js.Obj(kv.Value)
                        let t = if let record = obj {
                            Js.Num(record["temperature"])
                        } else {
                            Js.Num(kv.Value)
                        }
                        guard let temperature = t else {
                            throw InvalidDataException("Invalid calibration temperature")
                        }
                        if !Double.IsFinite(temperature) || temperature <= 0 {
                            throw InvalidDataException("Invalid calibration temperature")
                        }
                        let binding = if let record = obj {
                            Js.Str(record["binding"]) ?? throw InvalidDataException("Invalid calibration binding")
                        } else {
                            nil
                        }
                        calibrations[kv.Key] = CalibrationRecord(temperature, binding)
                    }
                    calibrationStatus = "loaded"
                } catch (e Exception) {
                    calibrations.Clear()
                    scopedCalibrations.Clear()
                    calibrationStatus = "invalid"
                    try {
                        File.Move(path, path + "." + Guid.NewGuid().ToString("N") + ".invalid")
                        calibrationStatus = "quarantined"
                    } catch (IOException) { } catch (UnauthorizedAccessException) { }
                    Console.Error.WriteLine("Ignoring invalid calibrations: ${e.GetType().Name}: ${e.Message}")
                }
            }
            if diagnostics != nil {
                startup.Add(DecisionDiagnostic("calibration_load", calibrationStatus))
            }
            let store = FamilyStore(Path.Combine(registry, "families"))
            familyStore = store
            let loader = familyLoader ?? FamilyFormats.Loader(inferenceHead.Clone())
            let loaded = store.LoadAllWithStatus(
                (manifest, basePath) -> {
                    let family = loader(manifest, basePath)
                    if family.Tag.Profile != Profile.Id ||
                        family.Tag.Revision != Profile.Revision ||
                        family.Tag.Dimensions != Dimensions {
                        throw FamilyCompatibilityException(
                            "Registered family profile, revision or dimensions differ; restore compatible configuration"
                        )
                    }
                    if FamilySnapshot.IsBuiltin(family) && !FamilyIdentity.MatchesEmbeddingProfile(family, Profile) {
                        throw FamilyCompatibilityException(
                            "Registered family reader or prompt differs; restore compatible configuration"
                        )
                    }
                    return family
                },
                if diagnostics != nil {
                    startup
                } else {
                    nil
                }
            )
            for family in loaded {
                let snapshot = FamilySnapshot.CopyFamily(family)
                let identity = if FamilySnapshot.IsBuiltin(snapshot) {
                    snapshot.Identity
                } else {
                    nil
                }
                families[snapshot.Name] = snapshot
                if FamilySnapshot.IsBuiltin(snapshot) {
                    if let id = identity {
                        familyIdentities[snapshot] = id
                    }
                }
                familyBindings[snapshot.Name] = BindingForFamily(snapshot, identity)
                RecordFamilyLineage(snapshot, identity)
                if diagnostics != nil {
                    startup.Add(DecisionDiagnostic("family_load", "loaded", Hashing.Sha256Hex(snapshot.Name), identity))
                }
            }
        } else {
            calibrationPath = nil
            familyStore = nil
            if diagnostics != nil {
                startup.Add(DecisionDiagnostic("calibration_load", "absent"))
            }
        }
        PublishRegistry()
        for item in startup {
            Notify(item)
        }
    }

    private func Notify(item DecisionDiagnostic) {
        if let callback = diagnostics {
            if notifying.Value {
                return
            }
            notifying.Value = true
            try {
                callback(
                    DecisionDiagnostic(
                        item.Kind,
                        item.Status,
                        DiagnosticDigest(item.FamilyKey),
                        DiagnosticDigest(item.FamilyIdentity),
                        DiagnosticDigest(item.ScorerIdentity)
                    )
                )
            } catch (Exception) { } finally {
                notifying.Value = false
            }
        }
    }

    private func DiagnosticDigest(value string?) string? {
        guard let digest = value else {
            return nil
        }
        let normalized = digest.ToLowerInvariant()
        return if FamilyIdentity.IsSha256(normalized) {
            normalized
        } else {
            nil
        }
    }

    private func Served(
        events List[DecisionDiagnostic]?,
        family string,
        entry IFamily?,
        r ResolvedQuestion,
        answer JsonObject
    ) {
        guard let events = events else {
            return
        }
        let key = Hashing.Sha256Hex(family)
        let scorer = Js.Str(answer["scorer_identity"])
        events.Add(
            DecisionDiagnostic(
                "calibration",
                if Js.Bool(answer["calibrated"]) == true {
                    "active"
                } else {
                    "inactive"
                },
                key,
                r.FamilyIdentity,
                scorer
            )
        )
        if (entry != nil || family.Length > 0) && r.Scorer is PreparedQuestion {
            let choice = entry as IChoiceFamily
            let reason = if entry == nil {
                "family_missing"
            } else if choice != nil && choice.K2Fallback && r.Labels.Length == 2 {
                "k2"
            } else {
                "generic"
            }
            events.Add(DecisionDiagnostic("scorer_fallback", reason, key, r.FamilyIdentity, scorer))
        }
    }

    // Called while gate is held (or during construction).
    private func PublishRegistry(resetCache bool = false) {
        let current = Volatile.Read(in registry)
        var next DecisionRegistry
        if current != nil && !resetCache {
            lock current.CacheGate {
                next = DecisionRegistry(
                    indexes,
                    questions,
                    families,
                    familyIdentities,
                    familyBindings,
                    calibrations,
                    scopedCalibrations,
                    current.Cache
                )
            }
        } else {
            next = DecisionRegistry(
                indexes,
                questions,
                families,
                familyIdentities,
                familyBindings,
                calibrations,
                scopedCalibrations,
                prepared
            )
        }
        Volatile.Write(ref registry, next)
    }

    private func Registry() DecisionRegistry {
        OperationScope.Check()
        return Volatile.Read(in registry)!!
    }

    public prop ModelId string -> Profile.Reader
    public prop Revision string -> Profile.Revision
    public prop TextTag VectorTag -> VectorTag(Profile.Id, Profile.Revision, "text-classification", Dimensions)
    public prop GenericTemperature float64 -> Bundle.ChoiceTemperature

    public prop PreparedCount int32 {
        get {
            let snapshot = Registry()
            lock snapshot.CacheGate {
                return snapshot.Cache.Count
            }
        }
    }

    public func Model() JsonObject {
        let m = JsonObject()
        m["id"] = ModelId
        m["revision"] = Revision
        if let identity = ActualReaderIdentity() {
            m["reader_identity"] = identity.ToJson()
        }
        return m
    }

    internal func ActualReaderIdentity() ReaderIdentity? {
        if let provider = Embedder as IReaderIdentity {
            return provider.ReaderIdentity
        }
        return nil
    }

    private func TrackReaderIdentity(
        state StateValue,
        asserted ReaderIdentity?,
        ref embeddedReader ReaderIdentity?,
        ref allTextReadersKnown bool
    ) {
        if state.InputKind != "text" {
            return
        }
        guard let actual = state.ReaderIdentity else {
            allTextReadersKnown = false
            if asserted != nil {
                throw ContractError(
                    "reader_identity_unverifiable",
                    "Cannot assert reader_identity when training text was embedded by an unidentified reader"
                )
            }
            return
        }
        if let expected = asserted {
            if CanonicalJson.Serialize(actual.ToJson()) != CanonicalJson.Serialize(expected.ToJson()) {
                throw ContractError(
                    "reader_identity_mismatch",
                    "reader_identity does not match the reader used to embed training text"
                )
            }
        }
        if let previous = embeddedReader {
            if CanonicalJson.Serialize(previous.ToJson()) != CanonicalJson.Serialize(actual.ToJson()) {
                throw ContractError("reader_identity_mismatch", "Training text was embedded by different readers")
            }
        } else {
            embeddedReader = actual
        }
    }
}
