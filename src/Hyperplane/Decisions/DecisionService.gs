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
public class DecisionService {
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

    // ---- Calibrations --------------------------------------------------------------------------------------

    // Fits and stores a temperature for `family`/`kind` from 200..10000 labeled logit rows.
    public func RegisterCalibration(
        family string,
        logits JsonNode?,
        targets JsonNode?,
        kind string = "Choice",
        cancellationToken CancellationToken = default(CancellationToken)
    ) float64 {
        using let operation = OperationScope.Enter(cancellationToken)
        var binding = ""
        lock gate {
            binding = CurrentBinding(family)
        }
        let rows = Js.Arr(logits)
        let labels = Js.Arr(targets)
        if rows == nil || labels == nil || rows.Count < 200 || rows.Count > 10000 || labels.Count != rows.Count {
            throw ContractError("calibration_size", "Register 200..10000 labeled logits")
        }
        let n = rows.Count
        let values = [n][]float64
        let y = [n]int32
        for i in 0 ... n {
            let row = Js.Vector64(rows[i])
            let t = Js.Num(labels[i])
            if row == nil || t == nil || !VectorMath.IsFinite64(row) ||
                row.Length == 0 ||
                (i > 0 && row.Length != values[0].Length) {
                throw ContractError("calibration_labels", "Invalid calibration labels or logits")
            }
            let label = t
            if label != Math.Floor(label) || label < 0 || label >= float64(row.Length) {
                throw ContractError("calibration_labels", "Invalid calibration labels or logits")
            }
            values[i] = row
            y[i] = int32(label)
        }
        let temperature = TemperatureCalibration.Fit(values, y)
        ChangeCalibration(family, kind, temperature, binding)
        return temperature
    }

    // Fits on actual states through a snapshot of the scorer. Optional report states must be held out by the caller.
    public func RegisterScopedCalibration(
        family string,
        body JsonObject,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        let allowedFields = HashSet[string](
            []string{
                "question",
                "method",
                "calibration_minimum_report_rows",
                "calibration_error_bar",
                "target_accuracy",
                "states",
                "targets",
                "report_states",
                "report_targets"
            }
        )
        for field in body {
            if !allowedFields.Contains(field.Key) {
                throw ContractError("calibration_field", "Unknown scoped calibration field '${field.Key}'")
            }
        }
        guard let inputQuestion = Js.Obj(body["question"]) else {
            throw ContractError("calibration_question", "Provide a Choice question")
        }
        var q = ReadQuestion(inputQuestion, Revision)
        let initial = Registry()
        if let handle = Js.Str(Js.Get(q, "question_ref")) {
            if q.Count != 1 || !initial.Questions.ContainsKey(handle) {
                throw ContractError("calibration_question", "Use an existing question_ref without overrides")
            }
            q = initial.Questions[handle].Definition.DeepClone().AsObject()
        }
        let declaredFamily = Js.Str(Js.Get(q, "family"))
        if q.ContainsKey("family") && declaredFamily == nil {
            throw ContractError("calibration_question", "Question family must be a string")
        }
        if declaredFamily != nil && declaredFamily != family {
            throw ContractError("calibration_question", "Question family must match calibration family")
        }
        q["family"] = family
        let kind = if q.ContainsKey("type") {
            Js.Str(q["type"]) ?? ""
        } else {
            "Choice"
        }
        if kind != "Choice" && kind != "IndexApply" {
            throw ContractError("calibration_question", "Scoped calibration supports Choice and IndexApply")
        }
        if q.ContainsKey("calibration_purpose") {
            throw ContractError("calibration_question", "Scoped calibration requires Choice semantics")
        }
        q["type"] = "Choice"
        let method = if body.ContainsKey("method") {
            Js.Str(body["method"]) ?? ""
        } else {
            "temperature"
        }
        if method != "temperature" && method != "platt" && method != "none" {
            throw ContractError("calibration_method", "Use temperature, platt or none")
        }
        let minimumRows = if body.ContainsKey("calibration_minimum_report_rows") {
            Js.Int(body["calibration_minimum_report_rows"]) ?? -1
        } else {
            500
        }
        let errorBar = if body.ContainsKey("calibration_error_bar") {
            Js.Num(body["calibration_error_bar"]) ?? Double.NaN
        } else {
            0.05
        }
        FamilyMath.CheckCalibrationCriteria(minimumRows, errorBar)
        var targetAccuracy float64? = nil
        if body.ContainsKey("target_accuracy") {
            targetAccuracy = Js.Num(body["target_accuracy"])
            if targetAccuracy == nil || !Double.IsFinite(targetAccuracy) || targetAccuracy < 0 || targetAccuracy > 1 {
                throw ContractError("calibration_target", "target_accuracy must be finite and in [0,1]")
            }
        }
        var familySnapshot IFamily? = nil
        if initial.Families.TryGetValue(family, out let f) {
            familySnapshot = f
            if !FamilySnapshot.IsBuiltin(f) {
                throw ContractError("calibration_family", "Custom family scorers cannot be safely bound")
            }
            if let cf = f as IChoiceFamily {
                if cf.Fields {
                    throw ContractError("calibration_family", "Field scorers are not supported")
                }
            } else {
                throw ContractError("calibration_family", "A choice scorer is required")
            }
        }
        let r = Resolve(q, "Choice", initial)
        let fingerprint = CalibrationScope(q, r, initial)
        let binding = CurrentBinding(family, initial)
        if method == "platt" && r.Labels.Length != 2 {
            throw ContractError("calibration_method", "Platt scaling requires exactly two ordered options")
        }
        let states = Vector(body["states"], maxRows: 10000, cancellationToken: OperationScope.Token)
        if !states.Plural || states.Rows.Length < 200 {
            throw ContractError("calibration_size", "Provide 200..10000 calibration states")
        }
        let distinctStates = HashSet[string]()
        for state in states.Rows {
            OperationScope.Check()
            distinctStates.Add(CanonicalCalibrationState(state))
        }
        if distinctStates.Count < 200 {
            throw ContractError(
                "calibration_size",
                "Provide at least 200 distinct calibration states after normalization"
            )
        }
        if let f = familySnapshot {
            CheckFamilyFeatures(f, states.Tag)
        }
        let targets = CalibrationTargets(body["targets"], states.Rows.Length, r.Labels.Length + 1)
        let logits = CalibrationLogits(r, states.Rows)
        var temperature = r.Temperature
        var slope = 0.0
        var intercept = 0.0
        var plattCenter float64? = nil
        var plattCenteredIntercept float64? = nil
        if method == "temperature" {
            let classes = HashSet[int32](targets)
            var informative = false
            for row in logits {
                OperationScope.Check()
                for i in 1 ... row.Length {
                    informative = informative || row[i] != row[0]
                }
            }
            if classes.Count < 2 || !informative {
                throw ContractError(
                    "calibration_labels",
                    "Temperature fitting requires multiple targets and informative logits"
                )
            }
            temperature = TemperatureCalibration.Fit(logits, targets, OperationScope.Token)
        } else if method == "platt" {
            let scores = List[float64]()
            let binary = List[int32]()
            for i in 0 ... targets.Length {
                OperationScope.Check()
                if targets[i] != 2 {
                    scores.Add(logits[i][1] - logits[i][0])
                    binary.Add(targets[i])
                }
            }
            try {
                let fit = PlattCalibration.Fit(scores.ToArray(), binary.ToArray(), OperationScope.Token)
                slope = fit.Slope
                intercept = fit.Intercept
                plattCenter = fit.Center
                plattCenteredIntercept = fit.CenteredIntercept
            } catch (e ArgumentException) {
                throw ContractError("calibration_labels", e.Message)
            }
        }
        let tag = StateTagKey(states.Tag, states.InputKind)
        let report = JsonObject()
        report["method"] = method
        report["fit_rows"] = states.Rows.Length
        report["distinct_fit_states"] = distinctStates.Count
        report["calibration_minimum_report_rows"] = minimumRows
        report["calibration_error_bar"] = errorBar
        report["family"] = family
        report["labels"] = Js.FromStrings(r.Labels)
        report["scope"] = fingerprint
        report["family_identity"] = r.FamilyIdentity
        report["scorer_identity"] = r.ScorerIdentity
        report["input_kind"] = states.InputKind
        report["input_tag"] = if let t = states.Tag {
            t.ToJson() as JsonNode
        } else {
            nil
        }
        report["temperature"] = temperature
        report["slope"] = if method == "platt" {
            JsonValue.Create(slope) as JsonNode
        } else {
            nil
        }
        report["intercept"] = if method == "platt" {
            JsonValue.Create(intercept) as JsonNode
        } else {
            nil
        }
        let provisional = ScopedCalibration(
            family,
            fingerprint,
            binding,
            tag,
            method,
            temperature,
            slope,
            intercept,
            nil,
            false,
            report,
            plattCenter,
            plattCenteredIntercept
        )
        var selected float64? = nil
        if let target = targetAccuracy {
            let p = CalibrationProbabilities(logits, r, provisional)
            let found = ThresholdCalibration.Search(p, targets, target, OperationScope.Token)
            selected = found.Threshold
            report["target_accuracy"] = target
            report["threshold"] = found.Threshold
            report["coverage"] = found.Coverage
            report["answered_accuracy"] = found.Accuracy
            report["answered"] = found.Answered
            report["attainable"] = found.Threshold != nil
            if found.Threshold == nil {
                report["installed"] = false
                report["calibrated"] = false
                return report
            }
        }
        var calibrated = false
        report["report_rows"] = 0
        report["report_ece"] = nil
        report["report_ece_ci95"] = nil
        if body.ContainsKey("report_states") || body.ContainsKey("report_targets") {
            let heldout = Vector(body["report_states"], maxRows: 10000, cancellationToken: OperationScope.Token)
            if !heldout.Plural || heldout.Rows.Length < 2 || StateTagKey(heldout.Tag, heldout.InputKind) != tag {
                throw ContractError(
                    "calibration_report",
                    "Report states require at least two rows and the same state tag"
                )
            }
            if let f = familySnapshot {
                CheckFamilyFeatures(f, heldout.Tag)
            }
            for row in heldout.Rows {
                OperationScope.Check()
                if distinctStates.Contains(CanonicalCalibrationState(row)) {
                    throw ContractError("calibration_report", "Report states must be distinct from fitting states")
                }
            }
            let actual = CalibrationTargets(body["report_targets"], heldout.Rows.Length, r.Labels.Length + 1)
            let p = CalibrationProbabilities(CalibrationLogits(r, heldout.Rows), r, provisional)
            let (ece, ci) = FamilyMath.EceInterval(p, actual)
            report["report_rows"] = heldout.Rows.Length
            report["report_ece"] = ece
            report["report_ece_ci95"] = Js.FromVector64(ci)
            calibrated = heldout.Rows.Length >= minimumRows && ci[1] <= errorBar
        }
        report["calibrated"] = calibrated
        report["additional_report_items_needed"] = Math.Max(0, minimumRows - (Js.Int(report["report_rows"]) ?? 0))
        report["installed"] = true
        let record = ScopedCalibration(
            family,
            fingerprint,
            binding,
            tag,
            method,
            temperature,
            slope,
            intercept,
            selected,
            calibrated,
            report,
            plattCenter,
            plattCenteredIntercept
        )
        using let familyLock = OperationScope.Acquire(familyWriter)
        using let writer = OperationScope.Acquire(calibrationWriter)
        let latest = Registry()
        let current = Resolve(q, "Choice", latest)
        if binding != CurrentBinding(family, latest) || fingerprint != CalibrationScope(q, current, latest) {
            throw ContractError("calibration_family_changed", "Scorer changed while fitting calibration")
        }
        let next = Dictionary[string, CalibrationRecord](latest.Calibrations)
        let nextScoped = Dictionary[string, ScopedCalibration](latest.Scoped)
        nextScoped[ScopedKey(family)] = record
        SaveCalibrations(next, nextScoped)
        writer.Dispose()
        familyLock.Dispose()
        if diagnostics != nil {
            Notify(
                DecisionDiagnostic(
                    "calibration_change",
                    "installed",
                    Hashing.Sha256Hex(family),
                    r.FamilyIdentity,
                    r.ScorerIdentity
                )
            )
        }
        return report.DeepClone().AsObject()
    }

    private func CanonicalCalibrationState(state[]float32) string {
        let normalized = VectorMath.Normalize(state)
        for i in 0 ... normalized.Length {
            if normalized[i] == 0.0F {
                normalized[i] = 0.0F
            }
        }
        return FamilyIdentity.Float32Sha(normalized)
    }

    private func CalibrationTargets(node JsonNode?, count int32, width int32)[]int32 {
        let values = Js.Arr(node) ?? throw ContractError("calibration_labels", "Provide one target index per state")
        if values.Count != count {
            throw ContractError("calibration_labels", "Provide one target index per state")
        }
        let targets = [count]int32
        for i in 0 ... count {
            OperationScope.Check()
            let value = Js.Int(values[i])
            if value == nil || value < 0 || value >= width {
                throw ContractError("calibration_labels", "Target indices must name an option or none")
            }
            targets[i] = value
        }
        return targets
    }

    private func CalibrationLogits(r ResolvedQuestion, states[][]float32)[][]float64 {
        let result = [states.Length][]float64
        for i in 0 ... states.Length {
            OperationScope.Check()
            result[i] = RowLogits(r.Scorer, states[i])
            if result[i].Length != r.Labels.Length + 1 || !VectorMath.IsFinite64(result[i]) {
                throw ContractError("calibration_labels", "Scorer returned invalid logits")
            }
        }
        return result
    }

    private func CalibrationProbabilities(logits[][]float64, r ResolvedQuestion, record ScopedCalibration)[][]float64 {
        let result = [logits.Length][]float64
        for i in 0 ... logits.Length {
            OperationScope.Check()
            result[i] = ScopedProbabilities(logits[i], r, record)
        }
        return result
    }

    // Stores a known temperature for `family`/`kind` (for example one fitted elsewhere).
    public func SetCalibration(
        family string,
        kind string,
        temperature float64,
        cancellationToken CancellationToken = default(CancellationToken)
    ) {
        using let operation = OperationScope.Enter(cancellationToken)
        if !Double.IsFinite(temperature) || temperature <= 0 {
            throw ContractError("calibration_labels", "Calibration temperature must be positive and finite")
        }
        ChangeCalibration(family, kind, temperature)
    }

    public func DeleteCalibration(
        family string,
        kind string = "Choice",
        cancellationToken CancellationToken = default(CancellationToken)
    ) {
        using let operation = OperationScope.Enter(cancellationToken)
        ChangeCalibration(family, kind, nil)
    }

    public func Calibration(family string, kind string = "Choice") float64? {
        lock gate {
            if calibrations.TryGetValue(family + "/" + kind, out let t) {
                let expected = CurrentBinding(family)
                if t.Binding == expected || (t.Binding == nil && !families.ContainsKey(family)) {
                    return t.Temperature
                }
            }

            return nil
        }
    }

    // A report identifies the saved scope; applicability still depends on the served question and input tag.
    public func ScopedCalibrationReport(
        family string,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject? {
        using let operation = OperationScope.Enter(cancellationToken)
        lock gate {
            OperationScope.Check()
            if scopedCalibrations.TryGetValue(ScopedKey(family), out let record) &&
                record.Binding == CurrentBinding(family) {
                let report = record.Report.DeepClone().AsObject()
                report["applicability"] = "requires matching question, scorer and input tag"
                return report
            }
            return nil
        }
    }

    private func BindingForFamily(family IFamily, identity string?) string {
        if FamilySnapshot.IsBuiltin(family) {
            if let id = identity {
                return "family:" + id + ":generic:" + genericConfiguration
            }
        }
        return "runtime:" + Guid.NewGuid().ToString("N")
    }

    // Bindings describe the private model snapshots, not caller-owned arrays.
    private func CurrentBinding(family string, snapshot DecisionRegistry? = nil) string {
        let bindings = if let s = snapshot {
            s.Bindings
        } else {
            familyBindings
        }
        if bindings.TryGetValue(family, out let binding) {
            return binding
        }
        return genericBinding
    }

    private func CalculateGenericConfiguration(head CosineAbstentionHead) string {
        let content = JsonObject()
        content["format"] = "hyperplane-generic-configuration-v2"
        content["head"] = FamilyIdentity.GenericHead(head)
        content["choice_temperature"] = GenericTemperature
        content["embedding_profile"] = FamilyIdentity.EmbeddingProfile(Profile)
        if let identity = ActualReaderIdentity() {
            content["reader_identity"] = identity.ToJson()
            if !identity.Complete {
                content["incomplete_reader_namespace"] = incompleteReaderNamespace
            }
        }
        return Hashing.Sha256Hex(CanonicalJson.Serialize(content))
    }

    private func ChangeCalibration(family string, kind string, value float64?, expectedBinding string? = nil) {
        using let familyLock = OperationScope.Acquire(familyWriter)
        using let writer = OperationScope.Acquire(calibrationWriter)
        let key = family + "/" + kind
        var next = Dictionary[string, CalibrationRecord]()
        var binding = ""
        lock gate {
            next = Dictionary[string, CalibrationRecord](calibrations)
            binding = CurrentBinding(family)
            if let expected = expectedBinding {
                if expected != binding {
                    throw ContractError("calibration_family_changed", "Family changed while fitting calibration")
                }
            }
        }
        if let t = value {
            next[key] = CalibrationRecord(t, binding)
        } else {
            next.Remove(key)
        }
        var nextScoped Dictionary[string, ScopedCalibration]
        lock gate {
            nextScoped = Dictionary[string, ScopedCalibration](scopedCalibrations)
        }
        if value == nil && (kind == "Choice" || kind == "IndexApply") {
            nextScoped.Remove(ScopedKey(family))
        }
        SaveCalibrations(next, nextScoped)
        writer.Dispose()
        familyLock.Dispose()
        if diagnostics != nil {
            Notify(
                DecisionDiagnostic(
                    "calibration_change",
                    if value == nil {
                        "deleted"
                    } else {
                        "installed"
                    },
                    Hashing.Sha256Hex(family)
                )
            )
        }
    }

    private func SaveCalibrations(
        next Dictionary[string, CalibrationRecord],
        nextScoped Dictionary[string, ScopedCalibration]
    ) {
        if let path = calibrationPath {
            let o = JsonObject()
            let records = JsonObject()
            o["version"] = 2
            o["records"] = records
            let scoped = JsonObject()
            o["scoped"] = scoped
            for kv in next {
                OperationScope.Check()
                if let binding = kv.Value.Binding {
                    let record = JsonObject()
                    record["temperature"] = kv.Value.Temperature
                    record["binding"] = binding
                    records[kv.Key] = record
                } else {
                    records[kv.Key] = kv.Value.Temperature
                }
            }
            for kv in nextScoped {
                OperationScope.Check()
                scoped[kv.Key] = WriteScopedCalibration(kv.Value)
            }
            let pending = path + "." + Guid.NewGuid().ToString("N") + ".pending"
            try {
                File.WriteAllText(pending, Js.Write(o, false, true) + "\n")
                lock gate {
                    OperationScope.Check()
                    File.Move(pending, path, true)
                    calibrations = next
                    scopedCalibrations = nextScoped
                    PublishRegistry()
                }
            } finally {
                File.Delete(pending)
            }
        } else {
            lock gate {
                OperationScope.Check()
                calibrations = next
                scopedCalibrations = nextScoped
                PublishRegistry()
            }
        }
    }

    private func ScopedKey(family string) string {
        return CanonicalJson.Sha256(Js.FromStrings([]string{family, "Choice"}))
    }

    private func WriteScopedCalibration(record ScopedCalibration) JsonObject {
        let o = JsonObject()
        o["family"] = record.Family
        o["scope"] = record.Scope
        o["binding"] = record.Binding
        o["state_tag"] = record.StateTag
        o["method"] = record.Method
        o["temperature"] = record.Temperature
        o["slope"] = record.Slope
        o["intercept"] = record.Intercept
        if record.Method == "platt" {
            if let c = record.Center, let ci = record.CenteredIntercept {
                o["center"] = c
                o["centered_intercept"] = ci
            }
        }
        o["threshold"] = record.Threshold
        o["calibrated"] = record.Calibrated
        o["report"] = Js.Clone(record.Report)
        return o
    }

    private func ReadScopedCalibration(node JsonNode?) ScopedCalibration {
        let o = Js.Obj(node) ?? throw InvalidDataException("Invalid scoped calibration")
        let family = Js.Str(o["family"]) ?? throw InvalidDataException("Invalid calibration family")
        let fingerprint = Js.Str(o["scope"]) ?? throw InvalidDataException("Invalid calibration scope")
        let binding = Js.Str(o["binding"]) ?? throw InvalidDataException("Invalid calibration binding")
        let stateTag = Js.Str(o["state_tag"]) ?? throw InvalidDataException("Invalid calibration state tag")
        let method = Js.Str(o["method"]) ?? throw InvalidDataException("Invalid calibration method")
        let temperature = Js.Num(o["temperature"]) ?? throw InvalidDataException("Invalid calibration temperature")
        let slope = Js.Num(o["slope"]) ?? throw InvalidDataException("Invalid Platt slope")
        let intercept = Js.Num(o["intercept"]) ?? throw InvalidDataException("Invalid Platt intercept")
        let threshold = Js.Num(o["threshold"])
        let calibrated = Js.Bool(o["calibrated"]) ?? throw InvalidDataException("Invalid calibration flag")
        let report = Js.Obj(o["report"]) ?? throw InvalidDataException("Invalid calibration report")
        if !FamilyIdentity.IsSha256(fingerprint) ||
            binding.Length == 0 ||
            (method != "platt" && method != "temperature" && method != "none") ||
            !Double.IsFinite(temperature) || temperature <= 0 || !Double.IsFinite(slope) || !Double.IsFinite(
            intercept
        ) ||
            (
            !Js.IsNull(o["threshold"]) &&
                (threshold == nil || !Double.IsFinite(threshold) || threshold < 0 || threshold > 1)
        ) {
            throw InvalidDataException("Invalid scoped calibration parameters")
        }
        let minimumRows = Js.Int(report["calibration_minimum_report_rows"]) ?? -1
        let errorBar = Js.Num(report["calibration_error_bar"]) ?? Double.NaN
        let reportRows = Js.Int(report["report_rows"]) ?? -1
        let inputKind = Js.Str(report["input_kind"]) ?? ""
        let inputIdentity = JsonObject()
        inputIdentity["kind"] = inputKind
        inputIdentity["tag"] = Js.Clone(report["input_tag"])
        if minimumRows < 1 || minimumRows > 1000000 || !Double.IsFinite(errorBar) ||
            errorBar < 0 ||
            errorBar > 1 ||
            reportRows < 0 ||
            Js.Str(report["scope"]) != fingerprint || Js.Str(report["family"]) != family || Js.Str(
            report["method"]
        ) != method ||
            Js.Bool(report["calibrated"]) != calibrated || Js.Bool(report["installed"]) != true || Js.Num(
            report["temperature"]
        ) != temperature ||
            (inputKind != "text" && inputKind != "vector") ||
            CanonicalJson.Serialize(inputIdentity) != stateTag {
            throw InvalidDataException("Invalid scoped calibration report")
        }
        if method == "platt" && (Js.Num(report["slope"]) != slope || Js.Num(report["intercept"]) != intercept) {
            throw InvalidDataException("Invalid Platt report")
        }
        var center float64? = nil
        var centeredIntercept float64? = nil
        if o.ContainsKey("center") || o.ContainsKey("centered_intercept") {
            if method != "platt" {
                throw InvalidDataException("Invalid Platt centering parameters")
            }
            guard let c = Js.Num(Js.Get(o, "center")), let ci = Js.Num(Js.Get(o, "centered_intercept")) else {
                throw InvalidDataException("Invalid Platt centering parameters")
            }
            if !Double.IsFinite(c) || !Double.IsFinite(ci) {
                throw InvalidDataException("Invalid Platt centering parameters")
            }
            let expectedIntercept = if slope == 0.0 {
                ci
            } else {
                ci - slope * c
            }
            if !Double.IsFinite(expectedIntercept) || expectedIntercept != intercept {
                throw InvalidDataException("Invalid Platt centering parameters")
            }
            center = c
            centeredIntercept = ci
        }
        if threshold != nil && Js.Num(report["threshold"]) != threshold {
            throw InvalidDataException("Invalid threshold report")
        }
        if calibrated {
            let ci = Js.Vector64(report["report_ece_ci95"])
            if reportRows < minimumRows || ci == nil || ci.Length != 2 || !VectorMath.IsFinite64(ci) ||
                ci[0] < 0 ||
                ci[1] < ci[0] ||
                ci[1] > errorBar {
                throw InvalidDataException("Invalid calibrated flag")
            }
        }
        return ScopedCalibration(
            family,
            fingerprint,
            binding,
            stateTag,
            method,
            temperature,
            slope,
            intercept,
            threshold,
            calibrated,
            report.DeepClone().AsObject(),
            center,
            centeredIntercept
        )
    }

    private func StateTagKey(tag VectorTag?, inputKind string) string {
        let identity = JsonObject()
        identity["kind"] = inputKind
        identity["tag"] = if let t = tag {
            t.ToJson() as JsonNode
        } else {
            nil
        }
        return CanonicalJson.Serialize(identity)
    }

    // The fingerprint describes the actual selected scorer, not merely the requested family.
    private func CalibrationScope(
        question JsonObject,
        resolved ResolvedQuestion,
        snapshot DecisionRegistry? = nil
    ) string {
        var definition = question
        if let handle = Js.Str(Js.Get(question, "question_ref")) {
            let entries = if let s = snapshot {
                s.Questions
            } else {
                questions
            }
            definition = entries[handle].Definition
        }
        let content = JsonObject()
        content["format"] = "hyperplane-choice-calibration-scope-v1"
        content["binding"] = CurrentBinding(Js.Str(Js.Get(question, "family")) ?? "", snapshot)
        content["scorer_type"] = resolved.ScorerType
        content["scorer_identity"] = resolved.ScorerIdentity
        content["temperature"] = resolved.Temperature
        content["labels"] = Js.FromStrings(resolved.Labels)
        content["question"] = Js.FromVector(resolved.Question)
        content["options"] = Js.Clone(definition["options"])
        content["input_semantics"] = Js.Clone(definition["_calibration_semantics"])
        return CanonicalJson.Sha256(content)
    }

    private func SnapshotCalibration(snapshot DecisionRegistry, family string, kind string) float64? {
        if snapshot.Calibrations.TryGetValue(family + "/" + kind, out let record) {
            if record.Binding == CurrentBinding(family, snapshot) ||
                (record.Binding == nil && !snapshot.Families.ContainsKey(family)) {
                return record.Temperature
            }
        }
        return nil
    }

    private func TemperatureFor(family string, kind string, snapshot DecisionRegistry? = nil) float64 {
        if AllowUnboundCalibration {
            if let s = snapshot {
                return SnapshotCalibration(s, family, kind) ?? GenericTemperature
            }
            return Calibration(family, kind) ?? GenericTemperature
        }
        return GenericTemperature
    }

    // ---- Families ------------------------------------------------------------------------------------------

    public func Family(name string) IFamily? {
        var family IFamily? = nil
        lock gate {
            if families.TryGetValue(name, out let f) {
                family = f
            }
        }
        if let f = family {
            return FamilySnapshot.CopyFamily(f)
        }
        return nil
    }

    public func FamilyLineageHead(name string) string? {
        lock gate {
            if familyEvents.TryGetValue(name, out let id) {
                return id
            }
            return nil
        }
    }

    private func RecordFamilyLineage(family IFamily, identity string?) {
        familyEvents.Remove(family.Name)
        if FamilyProvenance(family) != "fitted" {
            return
        }
        guard let id = identity, let training = Js.Str(family.Report["training_sha256"]) else {
            return
        }
        if !FamilyIdentity.IsSha256(id) || !FamilyIdentity.HasProvenance(family.Report) {
            return
        }
        let provenance = JsonObject()
        provenance["source"] = "hyperplane.family"
        provenance["revision"] = "1"
        let trainingPayload = JsonObject()
        trainingPayload["training_sha256"] = training
        let parent = FamilyHistory.Append("families", "training_data", trainingPayload, provenance, true)
        let payload = JsonObject()
        payload["family_identity"] = id
        payload["training_sha256"] = training
        familyEvents[family.Name] = FamilyHistory.Append("families", "fitted_family", payload, provenance, true, parent)
    }

    public prop FamilyNames[]string {
        get {
            lock gate {
                let names = families.Keys.ToArray()
                Array.Sort(names, StringComparer.Ordinal)
                return names
            }
        }
    }

    // Registers (or replaces) a trained family: rebinds prepared questions that use it, persists it when the service
    // has a home, then switches it in. Regression families cannot replace a family used by option questions.
    public func CommitFamily(family IFamily, cancellationToken CancellationToken = default(CancellationToken)) {
        using let operation = OperationScope.Enter(cancellationToken)
        if family.Tag.Profile != Profile.Id ||
            family.Tag.Revision != Profile.Revision ||
            family.Tag.Dimensions != Dimensions {
            throw ContractError("embedder_revision", "The family's vectors are not from this service's profile")
        }
        using let writer = OperationScope.Acquire(familyWriter)
        let snapshot = FamilySnapshot.CopyFamily(family)
        OperationScope.Check()
        if FamilySnapshot.IsBuiltin(snapshot) && !FamilyIdentity.MatchesEmbeddingProfile(snapshot, Profile) {
            throw ContractError("embedder_revision", "The family's reader or prompt differs from this service")
        }
        if familyStore != nil &&
            (
            FamilyIdentity.HasIncompleteReaderIdentity(family.Report) || FamilyIdentity.HasIncompleteReaderIdentity(
                snapshot.Report
            )
        ) {
            throw ContractError(
                "reader_identity_incomplete",
                "Persistent families require complete reader provenance; re-embed and refit with a verifiable reader"
            )
        }
        let identity = if FamilySnapshot.IsBuiltin(snapshot) {
            snapshot.Identity
        } else {
            nil
        }
        let binding = BindingForFamily(snapshot, identity)
        if let store = familyStore {
            store.CommitWithPublication(
                snapshot,
                publish -> PublishFamily(snapshot.Name, snapshot, identity, binding, publish),
                OperationScope.Token
            )
        } else {
            PublishFamily(snapshot.Name, snapshot, identity, binding, () -> OperationScope.Check())
        }
        writer.Dispose()
        if diagnostics != nil {
            Notify(DecisionDiagnostic("family_change", "committed", Hashing.Sha256Hex(snapshot.Name), identity))
        }
    }

    private func QuestionSnapshot()(int64, []KeyValuePair[string, RegisteredQuestion]) {
        lock gate {
            return (questionVersion, questions.ToArray())
        }
    }

    private func PublishFamily(name string, family IFamily?, identity string?, binding string?, persist Action) {
        while true {
            OperationScope.Check()
            let (version, snapshot) = QuestionSnapshot()
            let cache = Dictionary[string, IChoiceScorer]()
            let rebound = Dictionary[string, RegisteredQuestion]()
            for kv in snapshot {
                OperationScope.Check()
                let definition = kv.Value.Definition
                if Js.Str(Js.Get(definition, "family")) == name {
                    if family is IRegressionFamily {
                        throw ContractError(
                            "family_questions",
                            "Prepared option questions cannot use a regression family; use a new family name"
                        )
                    }
                    if family is PointwiseFamily {
                        throw ContractError(
                            "family_questions",
                            "Prepared option questions cannot use a pointwise family; use a new family name"
                        )
                    }
                    // Rebind even when a future request's scorer requirement cannot be satisfied.
                    let r = Prepare(
                        definition,
                        Js.Str(Js.Get(definition, "type")) ?? "Choice",
                        family,
                        cache,
                        identity,
                        false
                    )
                    let updated = RegisteredQuestion(definition, r.Scorer, r.Labels, r.Question)
                    updated.ReaderIdentity = kv.Value.ReaderIdentity
                    rebound[kv.Key] = updated
                }
            }
            lock gate {
                if version != questionVersion {
                    continue
                }
                persist()
                if families.TryGetValue(name, out let previous) {
                    familyIdentities.Remove(previous)
                }
                if let entry = family {
                    families[name] = entry
                    if FamilySnapshot.IsBuiltin(entry) {
                        if let id = identity {
                            familyIdentities[entry] = id
                        }
                    }
                    familyBindings[name] = binding!!
                    RecordFamilyLineage(entry, identity)
                } else {
                    families.Remove(name)
                    familyBindings.Remove(name)
                    familyEvents.Remove(name)
                }
                prepared = cache
                for kv in rebound {
                    questions[kv.Key] = kv.Value
                }
                questionVersion += 1
                PublishRegistry(true)
                return
            }
        }
    }

    public func DeleteFamily(name string, cancellationToken CancellationToken = default(CancellationToken)) {
        using let operation = OperationScope.Enter(cancellationToken)
        using let writer = OperationScope.Acquire(familyWriter)
        var exists = false
        lock gate {
            exists = families.ContainsKey(name)
        }
        if !exists {
            throw ContractError("family_name", "Family is not registered", 404)
        }
        if let store = familyStore {
            store.DeleteWithPublication(name, publish -> PublishFamily(name, nil, nil, nil, publish))
        } else {
            PublishFamily(name, nil, nil, nil, () -> OperationScope.Check())
        }
        writer.Dispose()
        if diagnostics != nil {
            Notify(DecisionDiagnostic("family_change", "deleted", Hashing.Sha256Hex(name)))
        }
    }

    // Score rows with a regression family; text-only families need `texts`.
    public func RegressionAnswers(
        family IRegressionFamily,
        values[][]float32,
        texts[]?string = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        return RegressionAnswersCore(family, values, texts, nil)
    }

    private func RegressionAnswersSnapshot(
        family IRegressionFamily,
        values[][]float32,
        texts[]?string,
        snapshot DecisionRegistry
    )[]JsonObject {
        return RegressionAnswersCore(family, values, texts, snapshot)
    }

    private func RegressionAnswersCore(
        family IRegressionFamily,
        values[][]float32,
        texts[]?string,
        snapshot DecisionRegistry?
    )[]JsonObject {
        if family.TextOnly && texts == nil {
            throw ContractError("family_state", "This family answers from text; send the text so it can be embedded")
        }
        let valid = if family.Tag.Representation == "features" {
            VectorMath.CheckFeatureRows(values, Dimensions)
        } else {
            VectorMath.CheckRows(values, Dimensions)
        }
        if !valid {
            throw ContractError("family_state", "Vectors do not match the family's profile")
        }
        var scorer = family
        var cachedIdentity string? = nil
        if family is RegressionFamily {
            if let s = snapshot {
                if s.Identities.TryGetValue(family, out let registered) {
                    cachedIdentity = registered
                }
            } else {
                lock gate {
                    if familyIdentities.TryGetValue(family, out let registered) {
                        cachedIdentity = registered
                    }
                }
            }
            if cachedIdentity == nil {
                scorer = (FamilySnapshot.CopyFamily(family) as IRegressionFamily)!!
                if !FamilyIdentity.MatchesEmbeddingProfile(scorer, Profile) {
                    throw ContractError("embedder_revision", "The family's reader or prompt differs from this service")
                }
            }
        }
        let safeValues = if snapshot != nil && !FamilySnapshot.IsBuiltin(scorer) {
            CopyRows(values)
        } else {
            values
        }
        let rows = scorer.AnswersWithCancellation(safeValues, texts, OperationScope.Token)
        let identity = cachedIdentity ?? scorer.Identity
        let provenance = FamilyProvenance(scorer)
        for row in rows {
            ApplyFamilyIdentity(row, identity, provenance)
        }
        return rows
    }

    private func RegisterPointwise(
        name string,
        body JsonObject,
        seed int64,
        tag VectorTag?,
        minimumRows int32,
        errorBar float64
    ) JsonObject {
        for kv in body {
            if kv.Key != "objective" &&
                kv.Key != "form" &&
                kv.Key != "examples" &&
                kv.Key != "seed" &&
                kv.Key != "tag" &&
                kv.Key != "calibration_minimum_report_rows" &&
                kv.Key != "calibration_error_bar" {
                throw ContractError("family_fields", "Unsupported pointwise field '${kv.Key}'")
            }
        }
        if body.ContainsKey("form") && Js.Str(body["form"]) != "linear" {
            throw ContractError("family_form", "Pointwise families use form linear")
        }
        guard let examples = Js.Arr(body["examples"]) else {
            throw ContractError("family_examples", "Provide pointwise examples")
        }
        if examples.Count < 6 || examples.Count > 10000 || int64(examples.Count) * int64(Dimensions) > 4000000L {
            throw ContractError(
                "family_examples",
                "Provide 6..10000 pointwise rows with at most 4000000 total dimensions"
            )
        }
        let contexts = [examples.Count][]float32
        let candidates = [examples.Count][]float32
        let labels = [examples.Count]int32
        let groups = [examples.Count]string
        for i in 0 ... examples.Count {
            OperationScope.Check()
            guard let row = Js.Obj(examples[i]), let group = Js.Str(row["group_id"]) else {
                throw ContractError(
                    "family_examples",
                    "Every pointwise example needs context, candidate, outcome and group_id"
                )
            }
            for kv in row {
                if kv.Key != "context" && kv.Key != "candidate" && kv.Key != "outcome" && kv.Key != "group_id" {
                    throw ContractError("family_examples", "Unknown pointwise example field '${kv.Key}'")
                }
            }
            let context = VectorForFeatures(row["context"], nil, 1, OperationScope.Token, tag)
            let candidate = VectorForFeatures(row["candidate"], nil, 1, OperationScope.Token, tag)
            CheckFeatureTags(tag, context.Tag)
            CheckFeatureTags(tag, candidate.Tag)
            if context.Plural || candidate.Plural || context.InputKind != "vector" || candidate.InputKind != "vector" {
                throw ContractError("family_examples", "Pointwise examples require single numeric vectors")
            }
            contexts[i] = context.Rows[0]
            candidates[i] = candidate.Rows[0]
            let outcome = Js.Int(row["outcome"])
            if outcome == nil || (outcome != 0 && outcome != 1) || Js.Bool(row["outcome"]) != nil {
                throw ContractError("family_examples", "Pointwise outcome must be integer 0 or 1")
            }
            labels[i] = outcome
            groups[i] = group
        }
        let result = PointwiseFamily.Fit(
            name,
            tag ?? TextTag,
            contexts,
            candidates,
            labels,
            groups,
            seed,
            minimumRows,
            errorBar
        )
        result.Report["embedding_profile"] = FamilyIdentity.EmbeddingProfile(Profile)
        result.MarkFitted()
        CommitFamily(result)
        let report = PublicReport(result.Report)
        report["identity"] = result.Identity
        return report
    }

    // Trains and commits a family from a `PUT /families/{name}` body; returns the fitting report.
    // Choice bodies: `examples` ([{state, label, group_id?, weight?}]), `options` ([{label, vector}]), `instructions_vec`,
    // optional `form` (residual|linear), `seed`, `split`, `cv`, `class_weight`. Regression bodies:
    // `objective: "regress"`, `examples` + `target` or `from_store` (index or outcome-store handle) + `target`,
    // optional `form` (ridge|kernel_ridge), `seed`, `split`, `cv`, `alphas`, `prompt`, `inputs`.
    // Pointwise bodies: `objective: "pointwise"`, `examples` ([{context, candidate, outcome, group_id}]).
    public func RegisterFamily(
        name string,
        body JsonObject,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        var fitOptions FitOptions? = nil
        if body.ContainsKey("max_degree_of_parallelism") {
            let degree = Js.Int(body["max_degree_of_parallelism"])
            if degree == nil || degree == 0 || degree < -1 || Js.Bool(body["max_degree_of_parallelism"]) != nil {
                throw ContractError("family_cv", "max_degree_of_parallelism must be -1 or a positive integer")
            }
            fitOptions = FitOptions(degree)
        }
        if name.Length < 1 || name.Length > 128 {
            throw ContractError("family_name", "Family name must contain 1..128 characters")
        }
        var seed = 0L
        if body.ContainsKey("seed") {
            guard let value = Js.Int64(body["seed"]) else {
                throw ContractError("family_seed", "seed must be a finite int64 integer")
            }
            seed = value
        }
        let objective = Js.Str(Js.Get(body, "objective")) ?? "choice"
        if body.ContainsKey("reader_identity") && objective != "choice" {
            throw ContractError("reader_identity", "reader_identity is supported only for choice families")
        }
        var assertedReader ReaderIdentity? = nil
        if body.ContainsKey("reader_identity") {
            guard let identity = Js.Obj(body["reader_identity"]) else {
                throw ContractError("reader_identity", "reader_identity must be a complete ReaderIdentity object")
            }
            let expectedKeys = HashSet[string](
                []string{
                    "model_digest",
                    "pooling",
                    "dimensions",
                    "backend",
                    "device",
                    "context",
                    "batch_size",
                    "truncation",
                    "prompt_prefix",
                    "add_special_tokens",
                    "complete",
                    "backend_configuration"
                }
            )
            for key in[]string{
                "model_digest",
                "pooling",
                "dimensions",
                "backend",
                "device",
                "context",
                "batch_size",
                "truncation",
                "prompt_prefix",
                "add_special_tokens",
                "complete"
            } {
                if !identity.ContainsKey(key) {
                    throw ContractError("reader_identity", "reader_identity is missing '$key'")
                }
            }
            for kv in identity {
                if !expectedKeys.Contains(kv.Key) {
                    throw ContractError("reader_identity", "Unknown reader_identity field '${kv.Key}'")
                }
            }
            if Js.Str(identity["model_digest"]) == nil || Js.Str(identity["pooling"]) == nil || Js.Int(
                identity["dimensions"]
            ) == nil ||
                Js.Str(identity["backend"]) == nil || Js.Str(identity["device"]) == nil || Js.Int(
                identity["context"]
            ) == nil ||
                Js.Int(identity["batch_size"]) == nil || Js.Str(identity["truncation"]) == nil || Js.Str(
                identity["prompt_prefix"]
            ) == nil ||
                Js.Bool(identity["add_special_tokens"]) == nil || Js.Bool(identity["complete"]) != true {
                throw ContractError("reader_identity", "reader_identity must be a complete ReaderIdentity object")
            }
            if identity.ContainsKey("backend_configuration") && Js.Str(identity["backend_configuration"]) == nil &&
                !Js.IsNull(identity["backend_configuration"]) {
                throw ContractError("reader_identity", "backend_configuration must be a string or null")
            }
            let parsed = ReaderIdentity(
                Js.Str(identity["model_digest"])!!,
                Js.Str(identity["pooling"])!!,
                Js.Int(identity["dimensions"])!!,
                Js.Str(identity["backend"]),
                Js.Str(identity["device"]),
                Js.Int(identity["context"]),
                Js.Int(identity["batch_size"]),
                Js.Str(identity["truncation"])!!,
                Js.Str(identity["prompt_prefix"])!!,
                Js.Bool(identity["add_special_tokens"])!!,
                Js.Str(identity["backend_configuration"])
            )
            if !parsed.Complete || parsed.Dimensions != Dimensions {
                throw ContractError(
                    "reader_identity",
                    "reader_identity must be complete and match the service dimensions"
                )
            }
            assertedReader = parsed
        }
        let minimumReportRows = if body.ContainsKey("calibration_minimum_report_rows") {
            Js.Int(body["calibration_minimum_report_rows"]) ?? -1
        } else {
            500
        }
        let calibrationErrorBar = if body.ContainsKey("calibration_error_bar") {
            Js.Num(body["calibration_error_bar"]) ?? Double.NaN
        } else {
            0.05
        }
        FamilyMath.CheckCalibrationCriteria(minimumReportRows, calibrationErrorBar)
        let featureTag = if body.ContainsKey("tag") {
            FeatureTag(body["tag"]) ?? throw ContractError("vector_tag", "Invalid features tag")
        } else {
            nil
        }
        if objective == "regress" {
            return RegisterRegression(name, body, seed, featureTag, minimumReportRows, calibrationErrorBar)
        }
        if objective == "pointwise" {
            return RegisterPointwise(name, body, seed, featureTag, minimumReportRows, calibrationErrorBar)
        }
        if objective != "choice" {
            throw ContractError("family_objective", "Use objective choice, pointwise or regress")
        }
        if !body.ContainsKey("examples") || !body.ContainsKey("options") || !body.ContainsKey("instructions_vec") {
            throw ContractError("family_fields", "Provide examples, options and instructions_vec")
        }
        let form = Js.Str(Js.Get(body, "form")) ?? "residual"
        if form != "residual" && form != "linear" {
            throw ContractError("family_form", "Choice families use form residual or linear")
        }
        guard let examples = Js.Arr(body["examples"]) else {
            throw ContractError("family_examples", "Register 10..100000 labeled examples")
        }
        if examples.Count < 10 || examples.Count > 100000 {
            throw ContractError("family_examples", "Register 10..100000 labeled examples")
        }
        guard let options = Js.Arr(body["options"]) else {
            throw ContractError("family_options", "Provide 2..256 labeled option vectors")
        }
        if options.Count < 2 || options.Count > 256 {
            throw ContractError("family_options", "Provide 2..256 labeled option vectors")
        }
        let labels = [options.Count]string
        let optionVectors = [options.Count][]float32
        let optionTexts = [options.Count]string
        var anyOptionText = false
        var embeddedReader ReaderIdentity? = nil
        var allTextReadersKnown = true
        let lookup = Dictionary[string, int32]()
        for i in 0 ... options.Count {
            guard let option = Js.Obj(options[i]) else {
                throw ContractError("family_examples", "Each option needs a label and a vector")
            }
            if !option.ContainsKey("label") || !option.ContainsKey("vector") {
                throw ContractError("family_examples", "Each option needs a label and a vector")
            }
            labels[i] = IdText(option["label"])
            let optionState = Vector(option["vector"])
            TrackReaderIdentity(optionState, assertedReader, ref embeddedReader, ref allTextReadersKnown)
            optionVectors[i] = Single(optionState)
            optionTexts[i] = InputText(option["vector"]) ?? ""
            anyOptionText = anyOptionText || optionTexts[i].Length > 0
            lookup[labels[i]] = i
        }
        FamilyMath.CheckLabels(labels, "family_examples")
        let rows = [examples.Count][]float64
        let originalTexts = [examples.Count]string
        var trainingInputKind = ""
        let target = [examples.Count]int32
        let exampleWeights = [examples.Count]float64
        var totalWeight = 0.0
        var grouped = false
        for e in examples {
            if let o = Js.Obj(e) {
                if o.ContainsKey("group_id") {
                    grouped = true
                }
            }
        }
        let groups = if grouped {
            [examples.Count]string
        } else {
            nil
        }
        let pendingTextIndices = List[int32]()
        let pendingTexts = List[string]()
        for i in 0 ... examples.Count {
            guard let example = Js.Obj(examples[i]) else {
                throw ContractError("family_examples", "Each example needs a state and a label")
            }
            if !example.ContainsKey("state") || !example.ContainsKey("label") {
                throw ContractError("family_examples", "Each example needs a state and a label")
            }
            for kv in example {
                if kv.Key != "state" && kv.Key != "label" && kv.Key != "group_id" && kv.Key != "weight" {
                    throw ContractError("family_examples", "Unknown choice example field '${kv.Key}'")
                }
            }
            let weight = if example.ContainsKey("weight") {
                Js.Num(example["weight"]) ?? Double.NaN
            } else {
                1.0
            }
            if !Double.IsFinite(weight) || weight <= 0.0 {
                throw ContractError("family_examples", "Example weight must be a positive finite number")
            }
            exampleWeights[i] = weight
            totalWeight += weight
            if !Double.IsFinite(totalWeight) || totalWeight > 100000000.0 {
                throw ContractError("family_examples", "Total example weight must not exceed 100000000")
            }
            let label = IdText(example["label"])
            if !lookup.ContainsKey(label) {
                throw ContractError("family_examples", "Example label '$label' is not an option label")
            }
            target[i] = lookup[label]
            let stateNode = example["state"]
            let directText = if featureTag == nil {
                TryDirectText(stateNode)
            } else {
                nil
            }
            if let text = directText {
                if text.Length < 1 || text.Length > MaximumTextLength {
                    throw ContractError("text_length", "Texts must contain 1..32768 UTF-16 code units")
                }
                pendingTextIndices.Add(i)
                pendingTexts.Add(text)
                originalTexts[i] = text
                if trainingInputKind.Length == 0 {
                    trainingInputKind = "text"
                }
                if trainingInputKind != "text" {
                    trainingInputKind = "mixed"
                }
            } else {
                let state = VectorForFeatures(stateNode, nil, 512, OperationScope.Token, featureTag)
                TrackReaderIdentity(state, assertedReader, ref embeddedReader, ref allTextReadersKnown)
                CheckFeatureTags(featureTag, state.Tag)
                let original = Single(state)
                originalTexts[i] = InputText(stateNode) ?? ""
                let rowKind = if InputText(stateNode) != nil {
                    "text"
                } else {
                    "vector"
                }
                if trainingInputKind.Length == 0 {
                    trainingInputKind = rowKind
                }
                if trainingInputKind != rowKind {
                    trainingInputKind = "mixed"
                }
                rows[i] = ToDouble(original)
            }
            if let g = groups {
                guard let id = Js.Str(Js.Get(example, "group_id")) else {
                    throw ContractError("family_examples", "Provide a string group_id for every grouped example")
                }
                g[i] = id
            }
        }
        if pendingTexts.Count > 0 {
            let batch = ReadEmbeddingBatch(pendingTexts.ToArray(), false, OperationScope.Token)
            let batchState = StateValue(EmbeddingInformation.Vectors(batch.Rows), true)
            batchState.InputKind = "text"
            batchState.ReaderIdentity = batch.Reader
            TrackReaderIdentity(batchState, assertedReader, ref embeddedReader, ref allTextReadersKnown)
            for k in 0 ... pendingTextIndices.Count {
                rows[pendingTextIndices[k]] = ToDouble(batch.Rows[k].Vector)
            }
        }
        let questionState = Vector(body["instructions_vec"])
        TrackReaderIdentity(questionState, assertedReader, ref embeddedReader, ref allTextReadersKnown)
        let question = Single(questionState)
        let split = SplitOf(Js.Get(body, "split"), examples.Count, true)
        var folds = 5
        var maxEpochs = 24
        if let cvNode = Js.Get(body, "cv") {
            if !Js.IsNull(cvNode) {
                guard let cv = Js.Obj(cvNode) else {
                    throw ContractError("family_cv", "cv must be {\"folds\": 2..20, \"max_epochs\": 1..100}")
                }
                for kv in cv {
                    if kv.Key != "folds" && kv.Key != "max_epochs" {
                        throw ContractError("family_cv", "cv must be {\"folds\": 2..20, \"max_epochs\": 1..100}")
                    }
                }
                folds = Js.Int(Js.Get(cv, "folds")) ??
                    (
                    if cv.ContainsKey("folds") {
                        -1
                    } else {
                        5
                    }
                )
                maxEpochs = Js.Int(Js.Get(cv, "max_epochs")) ??
                    (
                    if cv.ContainsKey("max_epochs") {
                        -1
                    } else {
                        24
                    }
                )
                if folds < 2 || folds > 20 || maxEpochs < 1 || maxEpochs > 100 {
                    throw ContractError("family_cv", "cv must be {\"folds\": 2..20, \"max_epochs\": 1..100}")
                }
            }
        }
        let normalized = [rows.Length][]float64
        for i in 0 ... rows.Length {
            OperationScope.Check()
            normalized[i] = Unit64Of(rows[i])
        }
        let observations = ChoiceExamples(
            rows,
            normalized,
            target,
            exampleWeights,
            originalTexts,
            groups,
            split,
            form == "residual"
        )
        let weights = observations.Weights
        var weightReport JsonNode? = nil
        if let cw = Js.Get(body, "class_weight") {
            if Js.Str(cw) == "balanced" {
                let totals = [labels.Length]float64
                var sum = 0.0
                for i in 0 ... weights.Length {
                    totals[observations.Labels[i]] += weights[i]
                    sum += weights[i]
                }
                var classCount = 0
                for total in totals {
                    if total > 0.0 {
                        classCount += 1
                    }
                }
                for i in 0 ... weights.Length {
                    let classTotal = totals[observations.Labels[i]]
                    let multiplier = sum / (float64(classCount) * classTotal)
                    weights[i] = if Double.IsFinite(multiplier) {
                        weights[i] * multiplier
                    } else {
                        (weights[i] / classTotal) * (sum / float64(classCount))
                    }
                }
                weightReport = JsonValue.Create("balanced")
            } else if let weightMap = Js.Obj(cw) {
                let byClass = Dictionary[int32, float64]()
                for kv in weightMap {
                    let w = Js.Num(kv.Value)
                    if !lookup.ContainsKey(kv.Key) || w == nil || !(w > 0) || !Double.IsFinite(w) {
                        throw ContractError(
                            "family_class_weight",
                            "class_weight must be \"balanced\" or {label: positive weight}"
                        )
                    }
                    byClass[lookup[kv.Key]] = w
                }
                for i in 0 ... weights.Length {
                    weights[i] *= byClass.GetValueOrDefault(observations.Labels[i], 1.0)
                }
                weightReport = Js.Clone(weightMap)
            } else if !Js.IsNull(cw) {
                throw ContractError(
                    "family_class_weight",
                    "class_weight must be \"balanced\" or {label: positive weight}"
                )
            }
        }
        var effectiveTotal = 0.0
        for weight in weights {
            effectiveTotal += weight
            if !Double.IsFinite(weight) || weight <= 0.0 || !Double.IsFinite(effectiveTotal) ||
                effectiveTotal > 100000000.0 {
                throw ContractError("family_examples", "Effective weights must be positive and total at most 100000000")
            }
        }
        let trainingDigest = FamilyIdentity.ChoiceTraining(
            observations.Raw,
            observations.Labels,
            weights,
            observations.Groups,
            observations.Texts,
            if anyOptionText {
                optionTexts
            } else {
                nil
            },
            InputText(body["instructions_vec"])
        )
        let family IChoiceFamily = if form == "linear" {
            LinearChoiceFamily.Fit(
                name,
                featureTag ?? TextTag,
                observations.Vectors,
                observations.Labels,
                labels,
                optionVectors,
                seed,
                observations.Split,
                observations.FitGroups,
                folds,
                weights,
                weightReport,
                minimumReportRows: minimumReportRows,
                calibrationErrorBar: calibrationErrorBar,
                fitOptions: fitOptions
            )
        } else {
            FitResidual(
                name,
                featureTag ?? TextTag,
                observations.Vectors,
                observations.Labels,
                labels,
                optionVectors,
                question,
                seed,
                observations.Split,
                observations.FitGroups,
                folds,
                maxEpochs,
                weights,
                weightReport,
                minimumReportRows,
                calibrationErrorBar,
                fitOptions
            )
        }
        family.Report["training_sha256"] = trainingDigest
        if observations.StateGrouped {
            let settings = family.Report["settings"]!!.AsObject()
            let chosen = Js.Str(settings["chosen_by"])!!
            let grouping = if observations.Groups != nil {
                " grouped by normalized state and group_id"
            } else {
                " grouped by normalized state"
            }
            settings["chosen_by"] = chosen.Replace(" grouped by group_id", grouping)
        }
        family.Report["calibration_input_kind"] = trainingInputKind
        family.Report["embedding_profile"] = FamilyIdentity.EmbeddingProfile(Profile)
        if let asserted = assertedReader {
            family.Report["reader_identity"] = asserted.ToJson()
            family.Report["reader_identity_source"] = "caller_asserted"
        }
        if trainingInputKind != "vector" || anyOptionText || InputText(body["instructions_vec"]) != nil {
            if assertedReader == nil {
                if allTextReadersKnown {
                    if let identity = embeddedReader {
                        family.Report["reader_identity"] = identity.ToJson()
                    }
                }
            }
        }
        if let linear = family as LinearChoiceFamily {
            linear.MarkFitted()
        }
        if let residual = family as ResidualChoiceFamily {
            residual.MarkFitted()
        }
        CommitFamily(family)
        let report = PublicReport(family.Report)
        report["identity"] = family.Identity
        return report
    }

    private func RegisterRegression(
        name string,
        body JsonObject,
        seed int64,
        featureTag VectorTag?,
        minimumReportRows int32,
        calibrationErrorBar float64
    ) JsonObject {
        let form = Js.Str(Js.Get(body, "form")) ?? "ridge"
        if form != "ridge" && form != "kernel_ridge" {
            throw ContractError("family_form", "Regression families support form ridge or kernel_ridge")
        }
        var folds = 5
        var repeats = 3
        if let cv = Js.Obj(Js.Get(body, "cv")) {
            folds = BoundedInteger(cv, "folds", 5, 2, 20)
            repeats = BoundedInteger(cv, "repeats", 3, 1, 10)
        } else if body.ContainsKey("cv") {
            throw ContractError("family_cv", "cv must be an object")
        }
        let alphas = RegressionGrid(body, "alphas")
        let gammas = RegressionGrid(body, "gammas")
        let scales = RegressionGrid(body, "scales")
        if let prompt = Js.Str(Js.Get(body, "prompt")) {
            if prompt != Profile.Prompt {
                throw ContractError("embed_prompt", "This reader embeds with the ${Profile.Prompt} prompt only")
            }
        }
        var inputs[]string = [0]string
        if let names = Js.Arr(Js.Get(body, "inputs")) {
            let list = List[string]()
            for n in names {
                guard let text = Js.Str(n) else {
                    throw ContractError("family_inputs", "inputs must be distinct names from log_words, log_chars")
                }
                list.Add(text)
            }
            inputs = list.ToArray()
        }
        let textOnly = inputs.Length > 0
        if textOnly && featureTag != nil {
            throw ContractError("family_inputs", "Text inputs cannot be used with features")
        }
        let fromStore = Js.Str(Js.Get(body, "from_store"))
        let examplesNode = Js.Get(body, "examples")
        let hasExamples = examplesNode != nil && !Js.IsNull(examplesNode)
        if textOnly && fromStore != nil {
            throw ContractError("family_inputs", "prompt and inputs need text states; register from examples")
        }
        if hasExamples == (fromStore != nil) {
            throw ContractError("family_examples", "Provide either examples or from_store")
        }
        let targetName = Js.Str(Js.Get(body, "target"))
        var values[][]float64 = [0][]float64
        var y[]float64 = [0]float64
        var texts[]?string = nil
        var anyReaderText = false
        var indexReaderIdentity ReaderIdentity? = nil
        var fromTextIndex = false
        let source = JsonObject()
        if hasExamples {
            guard let field = targetName else {
                throw ContractError("family_target", "Name the numeric target field")
            }
            guard let examples = Js.Arr(examplesNode) else {
                throw ContractError("family_examples", "Register 10..1000000 examples")
            }
            if examples.Count < 10 || examples.Count > 1000000 {
                throw ContractError("family_examples", "Register 10..1000000 examples")
            }
            CheckRegressionRows(form, examples.Count)
            values = [examples.Count][]float64
            y = [examples.Count]float64
            let collected = [examples.Count]string
            let pendingRegIndices = List[int32]()
            let pendingRegTexts = List[string]()
            for i in 0 ... examples.Count {
                guard let example = Js.Obj(examples[i]) else {
                    throw ContractError("family_examples", "Each example needs a state and a numeric '$field'")
                }
                for kv in example {
                    if kv.Key != "state" && kv.Key != field {
                        throw ContractError("family_examples", "Unknown regression example field '${kv.Key}'")
                    }
                }
                guard let value = Js.Num(Js.Get(example, field)) else {
                    throw ContractError("family_examples", "Each example needs a state and a numeric '$field'")
                }
                y[i] = value
                let stateNode = Js.Get(example, "state")
                collected[i] = InputText(stateNode) ?? ""
                anyReaderText = anyReaderText || InputText(stateNode) != nil
                if textOnly {
                    let text = Js.Str(stateNode) ?? Js.Str(Js.Get(Js.Obj(stateNode) ?? JsonObject(), "text"))
                    guard let t = text else {
                        throw ContractError(
                            "family_state",
                            "This family answers from text; send the text so it can be embedded with the family's prompt"
                        )
                    }
                    collected[i] = t
                } else if featureTag == nil && TryDirectText(stateNode) != nil {
                    let t = TryDirectText(stateNode)!!
                    if t.Length < 1 || t.Length > MaximumTextLength {
                        throw ContractError("text_length", "Texts must contain 1..32768 UTF-16 code units")
                    }
                    pendingRegIndices.Add(i)
                    pendingRegTexts.Add(t)
                } else {
                    let state = VectorForFeatures(stateNode, nil, 1, OperationScope.Token, featureTag)
                    CheckFeatureTags(featureTag, state.Tag)
                    values[i] = ToDouble(Single(state))
                }
            }
            if textOnly {
                let embedded = Embed(collected)
                for i in 0 ... embedded.Length {
                    values[i] = ToDouble(embedded[i])
                }
            } else if pendingRegTexts.Count > 0 {
                let embedded = Embed(pendingRegTexts.ToArray())
                for k in 0 ... pendingRegIndices.Count {
                    values[pendingRegIndices[k]] = ToDouble(embedded[k])
                }
            }
            texts = collected
            source["kind"] = "examples"
            source["rows"] = y.Length
            source["target"] = field
        } else {
            let handle = fromStore!!
            var entry IndexEntry? = nil
            lock gate {
                if indexes.TryGetValue(handle, out let found) {
                    entry = found
                }
            }
            if let index = entry {
                fromTextIndex = index.InputKind == "text"
                indexReaderIdentity = index.ReaderIdentity
                CheckFeatureTags(featureTag, index.Tag)
                CheckRegressionRows(form, index.Vectors.Length)
                guard let outcomes = index.Outcomes else {
                    throw ContractError("family_store", "The index has no outcomes")
                }
                y = [outcomes.Count]float64
                for i in 0 ... outcomes.Count {
                    guard let v = Js.Num(outcomes[i]) else {
                        throw ContractError("family_store", "Index outcomes must be numeric for a regression family")
                    }
                    y[i] = v
                }
                values = [index.Vectors.Length][]float64
                for i in 0 ... values.Length {
                    values[i] = ToDouble(index.Vectors[i])
                }
                source["kind"] = "index"
                source["handle"] = handle
                source["rows"] = y.Length
                source["target"] = "outcome"
            } else if let store = Outcomes.FindStore(handle) {
                let tag = store.Tag
                if featureTag != nil || tag.Representation == "features" {
                    CheckFeatureTags(
                        featureTag,
                        if tag.Representation == "features" {
                            tag
                        } else {
                            nil
                        }
                    )
                }
                if tag.Profile != Profile.Id || tag.Revision != Profile.Revision || tag.Dimensions != Dimensions {
                    throw ContractError(
                        "embedder_revision",
                        "The store's vectors are not from this service's profile; re-embed them"
                    )
                }
                guard let field = targetName else {
                    throw ContractError("family_target", "Name the store partition to learn")
                }
                let exported = store.ExportWithCancellation(OperationScope.Token)
                if !exported.ContainsKey(field) {
                    throw ContractError("family_target", "The store has no partition '$field'")
                }
                let part = exported[field]
                CheckRegressionRows(form, part.Vectors.Length)
                values = [part.Vectors.Length][]float64
                for i in 0 ... values.Length {
                    OperationScope.Check()
                    let norm = VectorMath.Norm(part.Vectors[i])
                    if featureTag != nil && norm > 0 && norm <= 1e-12 {
                        throw ContractError("invalid_vector", "Nonzero feature vectors must have norm above 1e-12")
                    }
                    values[i] = ToDouble(part.Vectors[i])
                }
                y = part.Outcomes
                source["kind"] = "outcome_store"
                source["handle"] = handle
                source["rows"] = y.Length
                source["target"] = field
                source["tag"] = tag.ToJson()
            } else {
                throw ContractError("family_store", "Unknown index or outcome-store handle", 404)
            }
        }
        let split = SplitOf(Js.Get(body, "split"), y.Length, false)
        let extra = if let t = texts {
            if inputs.Length > 0 {
                RegressionFamily.InputFeatures(t, inputs)
            } else {
                nil
            }
        } else {
            nil
        }
        let trainingDigest = FamilyIdentity.RegressionTraining(values, y, extra, texts)
        for i in 0 ... values.Length {
            OperationScope.Check()
            values[i] = Unit64Of(values[i])
        }
        let names = if inputs.Length > 0 {
            inputs
        } else {
            nil
        }
        let family = RegressionFamily.Fit(
            name,
            featureTag ?? TextTag,
            values,
            y,
            form,
            seed,
            split,
            folds,
            repeats,
            alphas,
            extra,
            names,
            gammas,
            scales,
            minimumReportRows: minimumReportRows,
            calibrationErrorBar: calibrationErrorBar
        )
        family.Report["training_sha256"] = trainingDigest
        family.Report["embedding_profile"] = FamilyIdentity.EmbeddingProfile(Profile)
        if fromTextIndex {
            if let identity = indexReaderIdentity {
                family.Report["reader_identity"] = identity.ToJson()
            }
        } else if anyReaderText {
            if let identity = ActualReaderIdentity() {
                family.Report["reader_identity"] = identity.ToJson()
            }
        }
        family.MarkFitted()
        family.Report["source"] = source
        CommitFamily(family)
        let report = PublicReport(family.Report)
        report["identity"] = family.Identity
        return report
    }

    // The residual Choice family over the generic head.
    private func RegressionGrid(body JsonObject, key string)[]?float64 {
        if !body.ContainsKey(key) {
            return nil
        }
        guard let values = Js.Vector64(body[key]) else {
            throw ContractError("family_grid", "$key must contain 1..32 finite positive values")
        }
        if values.Length < 1 || values.Length > 32 {
            throw ContractError("family_grid", "$key must contain 1..32 finite positive values")
        }
        for value in values {
            if !Double.IsFinite(value) || value <= 0 {
                throw ContractError("family_grid", "$key must contain 1..32 finite positive values")
            }
        }
        return values
    }

    private func FitResidual(
        name string,
        tag VectorTag,
        rows[][]float64,
        target[]int32,
        labels[]string,
        optionVectors[][]float32,
        question[]float32,
        seed int64,
        split FamilySplit?,
        groups[]?string,
        folds int32,
        maxEpochs int32,
        weights[]?float64,
        weightReport JsonNode?,
        minimumReportRows int32,
        calibrationErrorBar float64,
        fitOptions FitOptions?
    ) IChoiceFamily {
        let states = [rows.Length][]float32
        for i in 0 ... rows.Length {
            let r = [rows[i].Length]float32
            for j in 0 ... r.Length {
                r[j] = float32(rows[i][j])
            }
            states[i] = r
        }
        let balanced = Js.Str(weightReport) == "balanced"
        var classWeights Dictionary[int32, float64]? = nil
        if let weightMap = Js.Obj(weightReport) {
            let byClass = Dictionary[int32, float64]()
            for kv in weightMap {
                byClass[int32(Array.IndexOf(labels, kv.Key))] = Js.Num(kv.Value)!!
            }
            classWeights = byClass
        }
        return ResidualChoiceFamily.FitWeighted(
            name,
            tag,
            inferenceHead,
            question,
            states,
            target,
            labels,
            optionVectors,
            seed,
            split,
            groups,
            folds,
            maxEpochs,
            balanced,
            classWeights,
            4,
            OperationScope.Token,
            minimumReportRows,
            calibrationErrorBar,
            fitOptions,
            weights
        )
    }

    private func PublicReport(report JsonObject) JsonObject {
        return Js.Clone(report)!!.AsObject()
    }

    private func Single(v StateValue)[]float32 {
        if v.Plural || v.Rows.Length != 1 {
            throw ContractError("family_examples", "Use single-vector states")
        }
        return v.Rows[0]
    }

    // Returns the text when `node` is a plain string or a single-key `{"text": "..."}` object
    // with no sibling vector/tag/media keys, so it can be safely batched into one Embed call.
    private func TryDirectText(node JsonNode?) string? {
        if let text = Js.Str(node) {
            return text
        }
        if let obj = Js.Obj(node) {
            if obj.Count == 1 && obj.ContainsKey("text") {
                return Js.Str(obj["text"])
            }
        }
        return nil
    }

    private func InputText(node JsonNode?) string? {
        if let text = Js.Str(node) {
            return text
        }
        if let obj = Js.Obj(node) {
            return Js.Str(Js.Get(obj, "text"))
        }
        return nil
    }

    private func ToDouble(v[]float32)[]float64 {
        let r = [v.Length]float64
        for i in 0 ... v.Length {
            r[i] = float64(v[i])
        }
        return r
    }

    private func Unit64Of(v[]float64)[]float64 {
        var sum = 0.0
        for x in v {
            sum += x * x
        }
        let n = Math.Max(Math.Sqrt(sum), 1e-12)
        let r = [v.Length]float64
        for i in 0 ... v.Length {
            r[i] = v[i] / n
        }
        return r
    }

    // Parses a caller `{train, selection, report}` split of row indices; nil when absent.
    private func SplitOf(node JsonNode?, count int32, strict bool) FamilySplit? {
        if node == nil || Js.IsNull(node) {
            return nil
        }
        guard let o = Js.Obj(node) else {
            throw ContractError("family_split", "Split must map train/selection/report to row indices")
        }
        for kv in o {
            if strict && kv.Key != "train" && kv.Key != "selection" && kv.Key != "report" {
                throw ContractError("family_split", "Split must map train/selection/report to row indices")
            }
        }
        let parts = [3][]int32
        let keys = []string{"train", "selection", "report"}
        for k in 0 ... 3 {
            let list = List[int32]()
            if let items = Js.Arr(Js.Get(o, keys[k])) {
                for item in items {
                    let v = Js.Num(item)
                    if v == nil || v != Math.Floor(v) {
                        throw ContractError("family_split", "Split must map train/selection/report to row indices")
                    }
                    if v < 0 || v >= float64(count) {
                        throw ContractError("family_split", "Split indices are out of range")
                    }
                    list.Add(int32(v))
                }
            } else if o.ContainsKey(keys[k]) {
                throw ContractError("family_split", "Split must map train/selection/report to row indices")
            }
            parts[k] = list.ToArray()
        }
        return FamilySplit(parts[0], parts[1], parts[2])
    }

    // ---- Prepared questions --------------------------------------------------------------------------------

    // Registers a Choice, Score, Noul or IndexApply question; returns its reusable `question_ref` handle.
    public func RegisterQuestion(
        question JsonObject,
        cancellationToken CancellationToken = default(CancellationToken)
    ) string {
        using let operation = OperationScope.Enter(cancellationToken)
        let kind = Js.Str(Js.Get(question, "type")) ?? "Choice"
        if kind != "Choice" && kind != "Score" && kind != "Noul" && kind != "IndexApply" {
            throw ContractError("prewarm_type", "This type has no option prewarm handle")
        }
        RequireReaderMatch(question)
        let reads = List[bool]()
        let normalized = ReadQuestion(question, Revision, reads)
        while true {
            let snapshot = Registry()
            var localCache Dictionary[string, IChoiceScorer]
            lock snapshot.CacheGate {
                localCache = Dictionary[string, IChoiceScorer](snapshot.Cache)
            }
            var source = normalized
            var questionReader = if reads.Count > 0 {
                ActualReaderIdentity()
            } else {
                nil
            }
            if let reference = Js.Str(Js.Get(normalized, "question_ref")) {
                if !snapshot.Questions.ContainsKey(reference) {
                    throw ContractError("question_handle", "Missing or stale question handle", 404)
                }
                CheckReferenceOverrides(normalized, true)
                let overrides = normalized.DeepClone().AsObject()
                // Streaming routes supply IndexApply; keep the referenced definition's actual type.
                overrides.Remove("type")
                source = Merge(snapshot.Questions[reference].Definition, overrides)
                questionReader = snapshot.Questions[reference].ReaderIdentity
            }
            RequireReaderMatch(source)
            let r = Resolve(source, Js.Str(Js.Get(source, "type")) ?? "Choice", snapshot, localCache)
            guard let definition = Js.Clone(source) as JsonObject else {
                throw ContractError("question_shape", "Each question must be an object")
            }
            definition.Remove("question_ref")
            definition.Remove("threshold")
            let handle = if let identity = questionReader {
                let key = JsonArray()
                Js.Add(key, Js.Clone(definition))
                Js.Add(key, identity.ToJson())
                CanonicalJson.Sha256(key)
            } else {
                CanonicalJson.Sha256(definition)
            }
            lock gate {
                OperationScope.Check()
                if !Object.ReferenceEquals(registry, snapshot) {
                    continue
                }
                lock snapshot.CacheGate {
                    for kv in localCache {
                        if !snapshot.Cache.ContainsKey(kv.Key) {
                            if snapshot.Cache.Count >= PreparedCapacity {
                                snapshot.Cache.Remove(snapshot.Cache.Keys.First())
                            }
                            snapshot.Cache[kv.Key] = kv.Value
                        }
                    }
                    prepared = Dictionary[string, IChoiceScorer](snapshot.Cache)
                }
                let registered = RegisteredQuestion(definition, r.Scorer, r.Labels, r.Question)
                registered.ReaderIdentity = questionReader
                questions[handle] = registered
                questionVersion += 1
                PublishRegistry()
                return handle
            }
        }
    }

    public func Question(handle string) RegisteredQuestion? {
        lock gate {
            if questions.TryGetValue(handle, out let q) {
                var scorer = q.Scorer
                let name = Js.Str(Js.Get(q.Definition, "family")) ?? ""
                let registered = families.GetValueOrDefault(name)
                if (
                    scorer is PreparedQuestion && Object.ReferenceEquals(
                        (scorer as PreparedQuestion)!!.Head,
                        inferenceHead
                    )
                ) ||
                    (scorer is ResidualQuestion && registered != nil && FamilySnapshot.IsBuiltin(registered)) {
                    scorer = RegistryScorerView(scorer)
                }
                let result = RegisteredQuestion(
                    (Js.Clone(q.Definition) as JsonObject)!!,
                    scorer,
                    q.Labels.ToArray(),
                    q.Question.ToArray()
                )
                result.ReaderIdentity = q.ReaderIdentity
                return result
            }
            return nil
        }
    }

    // Resolves against the captured generation, or under the gate for writer-side operations.
    private func Resolve(
        question JsonObject,
        kind string,
        snapshot DecisionRegistry? = nil,
        cache Dictionary[string, IChoiceScorer]? = nil
    ) ResolvedQuestion {
        let name = Js.Str(Js.Get(question, "family")) ?? ""
        var entry IFamily? = nil
        let entries = if let s = snapshot {
            s.Families
        } else {
            families
        }
        if entries.TryGetValue(name, out let f) {
            entry = f
        }
        var knownIdentity string? = nil
        if let s = snapshot, let e = entry {
            if s.Identities.TryGetValue(e, out let identity) {
                knownIdentity = identity
            }
        }
        let r = Prepare(question, kind, entry, cache, knownIdentity, true, snapshot)
        let calibrationKind = if kind == "IndexApply" {
            "Choice"
        } else {
            kind
        }
        let legacy = if let s = snapshot {
            SnapshotCalibration(s, name, calibrationKind)
        } else {
            Calibration(name, calibrationKind)
        }
        if AllowUnboundCalibration && r.Scorer is PreparedQuestion && legacy != nil {
            r.LegacyUnbound = true
        }
        if r.Calibrated {
            r.BaselineAllowed = BaselineCalibrationMatches(question, r, entry, snapshot)
            if let cf = entry as IChoiceFamily {
                r.BaselineInputKind = Js.Str(cf.Report["calibration_input_kind"]) ?? ""
            }
        }
        if question.ContainsKey("calibration_purpose") {
            r.BaselineAllowed = false
        }
        if (kind == "Choice" || kind == "IndexApply") && !question.ContainsKey("calibration_purpose") {
            let records = if let s = snapshot {
                s.Scoped
            } else {
                scopedCalibrations
            }
            if records.TryGetValue(ScopedKey(name), out let record) &&
                record.Binding == CurrentBinding(name, snapshot) &&
                record.Scope == CalibrationScope(question, r, snapshot) {
                r.Scoped = record
            }
        }
        return r
    }

    private func BaselineCalibrationMatches(
        question JsonObject,
        r ResolvedQuestion,
        family IFamily?,
        snapshot DecisionRegistry? = nil
    ) bool {
        guard let cf = family as IChoiceFamily else {
            return false
        }
        if !FamilySnapshot.IsBuiltin(cf) ||
            FamilyProvenance(family) != "fitted" ||
            r.Scorer is PreparedQuestion ||
            r.Labels.Length != cf.Labels.Length {
            return false
        }
        let report = cf.Report
        let minimumRows = Js.Int(report["calibration_minimum_report_rows"]) ?? 500
        let errorBar = Js.Num(report["calibration_error_bar"]) ?? 0.05
        let splits = Js.Arr(report["split_counts"])
        let interval = Js.Vector64(report["report_ece_ci95"])
        if minimumRows < 1 || !Double.IsFinite(errorBar) || errorBar < 0 || errorBar > 1 || Js.Bool(
            report["calibrated"]
        ) != true ||
            splits == nil ||
            splits.Count != 3 ||
            (Js.Int(splits[2]) ?? -1) < minimumRows ||
            interval == nil ||
            interval.Length != 2 ||
            !VectorMath.IsFinite64(interval) || interval[0] < 0 || interval[1] < interval[0] || interval[1] > errorBar {
            return false
        }
        var definition = question
        if let handle = Js.Str(Js.Get(question, "question_ref")) {
            let entries = if let s = snapshot {
                s.Questions
            } else {
                questions
            }
            definition = entries[handle].Definition
        }
        let options = Js.Arr(definition["options"])
        if options == nil || options.Count != cf.Labels.Length {
            return false
        }
        for i in 0 ... r.Labels.Length {
            if r.Labels[i] != cf.Labels[i] {
                return false
            }
            let option = Js.Obj(options[i])
            if option == nil {
                return false
            }
            let vector = Js.Vector(option["vector"])
            if vector == nil || !vector.SequenceEqual(cf.OptionVectors[i]) {
                return false
            }
        }
        if let residual = cf as ResidualChoiceFamily {
            if !r.Question.SequenceEqual(residual.Question) {
                return false
            }
        }
        return true
    }

    private func FamilyProvenance(family IFamily?) string {
        guard let entry = family else {
            return "generic"
        }
        if let linear = entry as LinearChoiceFamily {
            return linear.Provenance
        }
        if let residual = entry as ResidualChoiceFamily {
            return residual.Provenance
        }
        if let regression = entry as RegressionFamily {
            return regression.Provenance
        }
        if let pointwise = entry as PointwiseFamily {
            return pointwise.Provenance
        }
        return "custom"
    }

    private func ApplyFamilyMetadata(row JsonObject, family IFamily) {
        ApplyFamilyIdentity(row, IdentityOf(family), FamilyProvenance(family))
    }

    private func IdentityOf(family IFamily?) string? {
        guard let entry = family else {
            return nil
        }
        lock gate {
            if familyIdentities.TryGetValue(entry, out let identity) {
                return identity
            }
        }
        return entry.Identity
    }

    private func SnapshotIdentity(snapshot DecisionRegistry, family IFamily) string? {
        if snapshot.Identities.TryGetValue(family, out let identity) {
            return identity
        }
        return family.Identity
    }

    private func ApplyFamilyIdentity(row JsonObject, identity string?, provenance string) {
        row["family_identity"] = identity
        row["family_provenance"] = provenance
        row["scorer_type"] = "family"
        row["scorer_identity"] = identity
    }

    private func ApplyResolvedMetadata(row JsonObject, resolved ResolvedQuestion) {
        row["family_identity"] = resolved.FamilyIdentity
        row["family_provenance"] = resolved.FamilyProvenance
        row["scorer_type"] = resolved.ScorerType
        row["scorer_identity"] = resolved.ScorerIdentity
        if resolved.LegacyUnbound {
            row["calibration_warning"] = "unbound legacy temperature"
        }
    }

    private func RequireFamilyScorer(question JsonObject) bool {
        if !question.ContainsKey("require_family_scorer") {
            return false
        }
        guard let required = Js.Bool(question["require_family_scorer"]) else {
            throw ContractError("scorer_requirement", "require_family_scorer must be a boolean")
        }
        return required
    }

    private func RequireReaderMatch(question JsonObject) bool {
        if !question.ContainsKey("require_reader_match") {
            return false
        }
        guard let required = Js.Bool(question["require_reader_match"]) else {
            throw ContractError("reader_match", "require_reader_match must be a boolean")
        }
        return required
    }

    private func CheckReferenceOverrides(question JsonObject, streaming bool) {
        for key in question.Select(kv -> kv.Key) {
            if key != "question_ref" &&
                key != "threshold" &&
                key != "row_cap" &&
                key != "batch_size" &&
                key != "require_family_scorer" &&
                key != "require_reader_match" &&
                !(streaming && key == "type" && Js.Str(question["type"]) == "IndexApply") {
                throw ContractError("prewarm_override", "Re-register changed options or instructions")
            }
        }
    }

    private func ValidateReaderMatch(
        node JsonNode?,
        requestFamily string?,
        values StateValue,
        index IndexEntry?,
        snapshot DecisionRegistry,
        streaming bool = false
    ) {
        guard let original = Js.Obj(node) else {
            return
        }
        if !original.ContainsKey("require_reader_match") {
            if let reference = Js.Str(Js.Get(original, "question_ref")) {
                if snapshot.Questions.TryGetValue(reference, out let registered) {
                    if !registered.Definition.ContainsKey("require_reader_match") {
                        return
                    }
                }
            } else {
                return
            }
        }
        var question = original
        if let reference = Js.Str(Js.Get(original, "question_ref")) {
            if !snapshot.Questions.TryGetValue(reference, out let registered) {
                throw ContractError("question_handle", "Missing or stale question handle", 404)
            }
            CheckReferenceOverrides(original, streaming)
            question = Merge(registered.Definition, original)
        }
        if Js.Str(Js.Get(question, "family")) == nil {
            if let family = requestFamily {
                if family.Length > 0 {
                    question = Merge(question, JsonObject())
                    question["family"] = family
                }
            }
        }
        if !RequireReaderMatch(question) {
            return
        }
        if values.InputKind != "text" {
            return
        }
        let familyName = Js.Str(Js.Get(question, "family")) ?? ""
        if familyName.Length == 0 || !snapshot.Families.TryGetValue(familyName, out let family) {
            throw ContractError(
                "reader_identity_missing",
                "require_reader_match needs a registered family reader identity"
            )
        }
        let stateReader = if let sourceIndex = index {
            sourceIndex.ReaderIdentity
        } else {
            values.ReaderIdentity
        }
        guard let actual = stateReader else {
            throw ContractError("reader_identity_missing", "Text state reader identity is unavailable")
        }
        if Js.IsNull(family.Report["reader_identity"]) {
            throw ContractError("reader_identity_missing", "Family reader identity is unavailable")
        }
        if !actual.Complete || FamilyIdentity.HasIncompleteReaderIdentity(family.Report) {
            throw ContractError(
                "reader_identity_incomplete",
                "require_reader_match needs complete family and text-state reader identities"
            )
        }
        if CanonicalJson.Serialize(family.Report["reader_identity"]) !=
        CanonicalJson.Serialize(actual.ToJson()) {
            throw ContractError("reader_identity_mismatch", "Text state was read by a different reader than the family")
        }
    }

    private func Resolved(
        scorer IChoiceScorer,
        labels[]string,
        question[]float32,
        temperature float64,
        calibrated bool,
        entry IFamily?,
        kind string,
        knownIdentity string?
    ) ResolvedQuestion {
        let identity = knownIdentity ?? IdentityOf(entry)
        let generic = scorer is PreparedQuestion
        let scorerIdentity = if generic {
            let content = JsonObject()
            content["format"] = "hyperplane-generic-scorer-v1"
            let head = (scorer as PreparedQuestion)!!.Head
            content["configuration"] = if Object.ReferenceEquals(head, inferenceHead) {
                genericConfiguration
            } else {
                CalculateGenericConfiguration(head)
            }
            content["temperature"] = temperature
            Hashing.Sha256Hex(CanonicalJson.Serialize(content))
        } else if kind == "Noul" && identity != nil {
            let content = JsonObject()
            content["format"] = "hyperplane-family-noul-scorer-v1"
            content["family_identity"] = identity
            content["temperature"] = temperature
            content["choice_temperature"] = GenericTemperature
            Hashing.Sha256Hex(CanonicalJson.Serialize(content))
        } else {
            identity
        }
        return ResolvedQuestion(
            scorer,
            labels,
            question,
            temperature,
            calibrated,
            identity,
            FamilyProvenance(entry),
            scorerIdentity,
            if generic {
                "generic"
            } else {
                "family"
            }
        )
    }

    private func Prepare(
        question JsonObject,
        kind string,
        entry IFamily?,
        cache Dictionary[string, IChoiceScorer]?,
        knownIdentity string? = nil,
        enforceRequirement bool = true,
        snapshot DecisionRegistry? = nil
    ) ResolvedQuestion {
        if entry is PointwiseFamily {
            throw ContractError("family_kind", "A pointwise family answers Rank questions")
        }
        let name = Js.Str(Js.Get(question, "family")) ?? ""
        let requireFamily = RequireFamilyScorer(question) && enforceRequirement
        let target = if let c = cache {
            c
        } else if let s = snapshot {
            s.Cache
        } else {
            prepared
        }
        let calibrationKind = if kind == "IndexApply" {
            "Choice"
        } else {
            kind
        }
        let choiceFamily = entry as IChoiceFamily
        let familyCalibrated = if let cf = choiceFamily {
            cf.Calibrated && (kind == "Choice" || kind == "IndexApply")
        } else {
            false
        }
        if let handle = Js.Str(Js.Get(question, "question_ref")) {
            let entries = if let s = snapshot {
                s.Questions
            } else {
                questions
            }
            if !entries.ContainsKey(handle) {
                throw ContractError("question_handle", "Missing or stale question handle", 404)
            }
            let registered = entries[handle]
            if requireFamily && registered.Scorer is PreparedQuestion {
                throw ContractError(
                    "scorer_unavailable",
                    "A family scorer is required but this question uses the generic scorer"
                )
            }
            if let cf = choiceFamily {
                if !(registered.Scorer is PreparedQuestion) {
                    return Resolved(
                        registered.Scorer,
                        registered.Labels,
                        registered.Question,
                        cf.Temperature,
                        familyCalibrated,
                        entry,
                        kind,
                        knownIdentity
                    )
                }
            }
            return Resolved(
                registered.Scorer,
                registered.Labels,
                registered.Question,
                TemperatureFor(name, calibrationKind, snapshot),
                false,
                entry,
                kind,
                knownIdentity
            )
        }
        let options = Js.Arr(Js.Get(question, "options")) ?? JsonArray()
        if options.Count < 1 || options.Count > 256 {
            throw ContractError("option_limit", "Provide 1..256 options")
        }
        let instruction = if question.ContainsKey("instructions_vec") {
            question["instructions_vec"]
        } else if question.ContainsKey("instructions") {
            question["instructions"]
        } else {
            JsonValue.Create("What is the topic?")
        }
        let q = One(instruction, "instructions", "Instructions must be one vector")
        let vectors = [options.Count][]float32
        let labels = [options.Count]string
        for i in 0 ... options.Count {
            let option = options[i]
            if let o = Js.Obj(option) {
                let source = if o.ContainsKey("vector") {
                    o["vector"]
                } else {
                    Js.Get(o, "label")
                }
                vectors[i] = One(source, "options", "Each option must be one vector")
                labels[i] = if o.ContainsKey("label") {
                    IdText(o["label"])
                } else {
                    "$i"
                }
            } else {
                vectors[i] = One(option, "options", "Each option must be one vector")
                labels[i] = Js.Str(option) ?? "$i"
            }
        }
        if HashSet[string](labels).Count != labels.Length || labels.Contains("none") {
            throw ContractError("option_labels", "Option labels must be distinct and cannot be none")
        }
        if let e = entry {
            guard let cf = choiceFamily else {
                throw ContractError("family_kind", "A regression family answers Score questions")
            }
            for i in 0 ... labels.Length {
                let at = Array.IndexOf(cf.Labels, labels[i])
                if at < 0 {
                    throw ContractError("family_options", "Options must belong to the named family")
                }
                let registered = cf.OptionVectors[at]
                for j in 0 ... Dimensions {
                    if Math.Abs(float64(vectors[i][j]) - float64(registered[j])) > 1e-6 + 1e-5 * Math.Abs(
                        float64(registered[j])
                    ) {
                        throw ContractError("family_options", "Re-register changed family option vectors")
                    }
                }
            }
        }
        let keyBytes = List[byte](Encoding.UTF8.GetBytes(name))
        keyBytes.AddRange(Encoding.UTF8.GetBytes(CanonicalJson.Serialize(Js.FromStrings(labels))))
        keyBytes.AddRange(Hashing.Float32Bytes([][]float32{q}))
        keyBytes.AddRange(Hashing.Float32Bytes(vectors))
        let key = Hashing.Sha256Hex(keyBytes.ToArray())
        var existing IChoiceScorer? = nil
        if let s = snapshot {
            lock s.CacheGate {
                if target.TryGetValue(key, out let found) {
                    existing = found
                }
            }
        } else if target.TryGetValue(key, out let found) {
            existing = found
        }
        if existing == nil {
            var scorer IChoiceScorer? = nil
            if let cf = choiceFamily {
                if labels.Length != 2 || !cf.K2Fallback {
                    if FamilySnapshot.IsBuiltin(cf) {
                        scorer = cf.Bind(q, labels, vectors)
                    } else {
                        let optionCopies = [vectors.Length][]float32
                        for i in 0 ... vectors.Length {
                            optionCopies[i] = vectors[i].ToArray()
                        }
                        using let adapterLock = OperationScope.Acquire(cf)
                        scorer = cf.Bind(q.ToArray(), labels.ToArray(), optionCopies)
                    }
                }
            }
            if requireFamily && (scorer == nil || scorer is PreparedQuestion) {
                throw ContractError(
                    "scorer_unavailable",
                    "A family scorer is required but this question uses the generic scorer"
                )
            }
            OperationScope.Check()
            let built = scorer ?? PreparedQuestion(inferenceHead, q, vectors)
            if let s = snapshot {
                lock s.CacheGate {
                    OperationScope.Check()
                    if target.TryGetValue(key, out let found) {
                        existing = found
                    } else {
                        if target.Count >= PreparedCapacity {
                            target.Remove(target.Keys.First())
                        }
                        target[key] = built
                        existing = built
                        Interlocked.Increment(&PrewarmCount)
                    }
                }
            } else {
                if target.Count >= PreparedCapacity {
                    target.Remove(target.Keys.First())
                }
                target[key] = built
                existing = built
                Interlocked.Increment(&PrewarmCount)
            }
        }
        let result = existing!!
        if requireFamily && result is PreparedQuestion {
            throw ContractError(
                "scorer_unavailable",
                "A family scorer is required but this question uses the generic scorer"
            )
        }
        if let cf = choiceFamily {
            if !(result is PreparedQuestion) {
                return Resolved(result, labels, q, cf.Temperature, familyCalibrated, entry, kind, knownIdentity)
            }
        }
        return Resolved(
            result,
            labels,
            q,
            TemperatureFor(name, calibrationKind, snapshot),
            false,
            entry,
            kind,
            knownIdentity
        )
    }

    // ---- Index apply ---------------------------------------------------------------------------------------

    // Validates an IndexApply question over index `handle` and returns NDJSON lines `{offset, rows}`.
    public func StreamIndex(
        handle string,
        question JsonObject,
        cancellationToken CancellationToken = default(CancellationToken)
    ) IEnumerable[string] {
        using let operation = OperationScope.Enter(cancellationToken)
        let snapshot = Registry()
        let index = SnapshotIndex(snapshot, handle)
        let reads = List[bool]()
        var q = ReadQuestion(question, Revision, reads)
        var reader = if reads.Count > 0 {
            ActualReaderIdentity()
        } else {
            index.ReaderIdentity
        }
        if let reference = Js.Str(Js.Get(question, "question_ref")) {
            if !snapshot.Questions.ContainsKey(reference) {
                throw ContractError("question_handle", "Missing question handle", 404)
            }
            CheckReferenceOverrides(question, true)
            if let identity = snapshot.Questions[reference].ReaderIdentity {
                reader = identity
            }
            q = Merge(snapshot.Questions[reference].Definition, question)
        }
        let requireFamily = RequireFamilyScorer(q)
        let cap = StreamInt(q, "row_cap", index.Vectors.Length, 0, 1000000)
        let batch = StreamInt(q, "batch_size", 65536, 1, 65536)
        let threshold = Threshold(q)
        let state = StateValue(index.Vectors, true)
        state.InputKind = index.InputKind
        ValidateReaderMatch(question, nil, state, index, snapshot, true)
        let rows = index.Vectors.Take(Math.Min(cap, index.Vectors.Length)).ToArray()
        if let family = snapshot.Families.GetValueOrDefault(Js.Str(Js.Get(q, "family")) ?? "") as IFamily {
            CheckFamilyFeatures(family, index.Tag)
        }
        if let family = snapshot.Families.GetValueOrDefault(Js.Str(Js.Get(q, "family")) ?? "") as IRegressionFamily {
            if requireFamily {
                throw ContractError("scorer_requirement", "require_family_scorer applies to option scoring only")
            }
            if family.TextOnly {
                throw ContractError("family_state", "This family answers from text; index rows carry vectors only")
            }
            return RegressionLines(
                family,
                rows,
                index.Ids,
                batch,
                OperationScope.Token,
                SnapshotIdentity(snapshot, family),
                reader
            )
        }
        let r = Resolve(q, "IndexApply", snapshot)
        if let cf = snapshot.Families.GetValueOrDefault(Js.Str(Js.Get(q, "family")) ?? "") as IChoiceFamily {
            if cf.Fields {
                throw ContractError("family_state", "Multi-vector families cannot consume single-vector index rows")
            }
        }
        let familyName = Js.Str(Js.Get(q, "family")) ?? ""
        let entry = snapshot.Families.GetValueOrDefault(familyName) as IFamily
        return ChoiceLines(
            r,
            rows,
            index.Ids,
            batch,
            threshold,
            index.Tag,
            index.InputKind,
            OperationScope.Token,
            familyName,
            entry,
            reader
        )
    }

    private func RegressionLines(
        family IRegressionFamily,
        rows[][]float32,
        ids[]string,
        batch int32,
        cancellationToken CancellationToken,
        identity string?,
        reader ReaderIdentity?
    ) sequence[string] {
        cancellationToken.ThrowIfCancellationRequested()
        let provenance = FamilyProvenance(family)
        var offset = 0
        while offset < rows.Length {
            using let operation = OperationScope.Enter(cancellationToken)
            OperationScope.Check()
            let count = Math.Min(batch, rows.Length - offset)
            let batchRows = rows.Skip(offset).Take(count).ToArray()
            let safeRows = if FamilySnapshot.IsBuiltin(family) {
                batchRows
            } else {
                CopyRows(batchRows)
            }
            let answers = family.AnswersWithCancellation(safeRows, nil, cancellationToken)
            let list = JsonArray()
            for i in 0 ... answers.Length {
                ApplyFamilyIdentity(answers[i], identity, provenance)
                if let actual = reader {
                    answers[i]["reader_identity"] = actual.ToJson()
                }
                answers[i]["id"] = ids[offset + i]
                Js.Add(list, answers[i])
            }
            OperationScope.Check()
            let line = Line(offset, list)
            operation.Dispose()
            yield line
            offset += batch
        }
    }

    private func ChoiceLines(
        r ResolvedQuestion,
        rows[][]float32,
        ids[]string,
        batch int32,
        threshold float64?,
        tag VectorTag?,
        inputKind string,
        cancellationToken CancellationToken,
        familyName string,
        entry IFamily?,
        reader ReaderIdentity?
    ) sequence[string] {
        cancellationToken.ThrowIfCancellationRequested()
        let applicable = ApplicableScoped(r, tag, inputKind)
        let logitLen = r.Labels.Length + 1
        let logitsBuf = [logitLen]float64
        let probsBuf = [logitLen]float64
        let prepared = r.Scorer as PreparedQuestion
        var offset = 0
        while offset < rows.Length {
            using let operation = OperationScope.Enter(cancellationToken)
            OperationScope.Check()
            let count = Math.Min(batch, rows.Length - offset)
            let list = JsonArray()
            let events = if diagnostics != nil && offset == 0 {
                List[DecisionDiagnostic]()
            } else {
                nil
            }
            for i in 0 ... count {
                OperationScope.Check()
                let logits = if let pq = prepared {
                    pq.LogitsInto(rows[offset + i], logitsBuf)
                    logitsBuf
                } else {
                    RowLogits(r.Scorer, rows[offset + i], logitLen, normalized: true)
                }
                let row = ChoiceAnswerWithScoped(r, logits, applicable, inputKind, threshold, probsBuf)
                if let actual = reader {
                    row["reader_identity"] = actual.ToJson()
                }
                if offset == 0 && i == 0 {
                    Served(events, familyName, entry, r, row)
                }
                row["id"] = ids[offset + i]
                Js.Add(list, row)
            }
            let line = Line(offset, list)
            operation.Dispose()
            if let pending = events {
                for item in pending {
                    Notify(item)
                }
            }
            yield line
            offset += batch
        }
    }

    private func Line(offset int32, rows JsonArray) string {
        let o = JsonObject()
        o["offset"] = offset
        o["rows"] = rows
        return Js.Write(o) + "\n"
    }

    // The generic head expects unit-norm rows; family scorers handle their own input semantics.
    private func RowLogits(
        scorer IChoiceScorer,
        row[]float32,
        expectedLength int32 = -1,
        normalized bool = false
    )[]float64 {
        if scorer is PreparedQuestion {
            return scorer.Logits(
                if normalized {
                    row
                } else {
                    VectorMath.Normalize(row)
                }
            )
        }
        if scorer is LinearChoiceScorer || scorer is ResidualQuestion {
            return scorer.Logits(row)
        }
        let logits = scorer.Logits(row.ToArray())
        if expectedLength > 0 {
            CheckCustomLogits(logits, expectedLength)
        }
        return logits
    }

    private func CheckCustomLogits(logits[]float64, expectedLength int32) {
        if logits.Length != expectedLength || !VectorMath.IsFinite64(logits) {
            throw ContractError("family_scorer", "Custom scorer returned invalid logits")
        }
    }

    private func CopyRows(rows[][]float32)[][]float32 {
        let copy = [rows.Length][]float32
        for i in 0 ... rows.Length {
            OperationScope.Check()
            copy[i] = rows[i].ToArray()
        }
        return copy
    }

    private func ScopedProbabilities(logits[]float64, r ResolvedQuestion, record ScopedCalibration)[]float64 {
        let p = Prob.Softmax(
            logits,
            if record.Method == "temperature" {
                record.Temperature
            } else {
                r.Temperature
            }
        )
        if record.Method == "platt" {
            let score = logits[1] - logits[0]
            let model = if let c = record.Center, let ci = record.CenteredIntercept {
                PlattModel.Centered(record.Slope, record.Intercept, c, ci)
            } else {
                PlattModel(record.Slope, record.Intercept)
            }
            let positive = model.Probability(score)
            let mass = 1.0 - p[2]
            p[0] = mass * (1.0 - positive)
            p[1] = mass * positive
        }
        return p
    }

    private func ApplicableScoped(r ResolvedQuestion, tag VectorTag?, inputKind string) ScopedCalibration? {
        if let record = r.Scoped {
            if record.StateTag == StateTagKey(tag, inputKind) {
                return record
            }
        }
        return nil
    }

    private func ChoiceAnswer(
        r ResolvedQuestion,
        logits[]float64,
        tag VectorTag?,
        inputKind string,
        threshold float64?
    ) JsonObject {
        return ChoiceAnswerWithScoped(r, logits, ApplicableScoped(r, tag, inputKind), inputKind, threshold)
    }

    private func ChoiceAnswerWithScoped(
        r ResolvedQuestion,
        logits[]float64,
        applicable ScopedCalibration?,
        inputKind string,
        threshold float64?,
        probsBuf[]?float64 = nil
    ) JsonObject {
        var p[]float64
        if let record = applicable {
            p = ScopedProbabilities(logits, r, record)
        } else if let buf = probsBuf {
            Prob.SoftmaxInto(logits, r.Temperature, buf)
            p = buf
        } else {
            p = Prob.Softmax(logits, r.Temperature)
        }
        let row = Answer(
            p,
            r.Labels,
            if let record = applicable {
                record.Calibrated
            } else {
                r.Calibrated && r.BaselineAllowed && r.BaselineInputKind == inputKind
            },
            if let record = applicable {
                threshold ?? record.Threshold
            } else {
                threshold
            }
        )
        ApplyResolvedMetadata(row, r)
        if let record = applicable {
            row["scorer_identity"] = record.ScorerIdentity
            row["calibration_method"] = record.Method
            row["calibration_threshold"] = if let t = threshold {
                t
            } else {
                record.Threshold
            }
            row.Remove("calibration_warning")
        }
        return row
    }

    // ---- Decide --------------------------------------------------------------------------------------------

    public func DecideBatch(
        states JsonNode?,
        questions JsonNode?,
        epsilon[]?float64 = nil,
        rng Rng? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        return Outcomes.DecideBatch(states, questions, epsilon, rng, OperationScope.Token)
    }

    // Answers the named questions in `request` about its `state`.
    public func Decide(request JsonNode?, cancellationToken CancellationToken = default(CancellationToken)) JsonObject {
        return DecideCore(request, nil, cancellationToken)
    }

    // Answers a registered question named "q" using an untagged numeric state.
    public func Decide(
        state[]?float32,
        questionRef string,
        cancellationToken CancellationToken = default(CancellationToken)
    ) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        guard let vector = state else {
            throw ContractError("invalid_vector", "Expected finite $Dimensions-dimensional vectors")
        }
        if vector.Length != Dimensions || !VectorMath.IsFinite(vector) {
            throw ContractError("invalid_vector", "Expected finite $Dimensions-dimensional vectors")
        }
        if VectorMath.Norm(vector) <= 1e-12 {
            throw ContractError("zero_vector", "Zero vectors are not valid embeddings")
        }
        let question = JsonObject()
        question["question_ref"] = questionRef
        let named = JsonObject()
        named["q"] = question
        let request = JsonObject()
        request["questions"] = named
        return DecideCore(request, vector.ToArray(), OperationScope.Token)
    }

    // Bound retained JSON by both node count and string/key length, without serializing caller data.
    private func Cacheable(root JsonNode?) bool {
        let pending = List[JsonNode?]{root}
        let depths = List[int32]{0}
        var count = 0
        var characters = 0
        while pending.Count > 0 {
            OperationScope.Check()
            let last = pending.Count - 1
            let node = pending[last]
            let depth = depths[last]
            pending.RemoveAt(last)
            depths.RemoveAt(last)
            count += 1
            if count > 32768 || depth > 64 {
                return false
            }
            if let obj = Js.Obj(node) {
                for kv in obj {
                    characters += kv.Key.Length
                    pending.Add(kv.Value)
                    depths.Add(depth + 1)
                    if pending.Count + count > 32768 || characters > InlineCharacterCapacity {
                        return false
                    }
                }
            } else if let array = Js.Arr(node) {
                if array.Count + pending.Count + count > 32768 {
                    return false
                }
                for item in array {
                    pending.Add(item)
                    depths.Add(depth + 1)
                }
            } else if Js.Kind(node) == JsonValueKind.String {
                characters += Js.Str(node)!!.Length
            } else if Js.Kind(node) == JsonValueKind.Number {
                if node!!.AsValue().TryGetValue[JsonElement](out let number) {
                    characters += number.GetRawText().Length
                }
            }
            if characters > InlineCharacterCapacity {
                return false
            }
        }
        return true
    }

    private func FindInlinePlan(plans[]InlinePlan, input JsonObject, family string?) InlinePlan? {
        for item in plans {
            OperationScope.Check()
            if item.RequestFamily == family && SameContent(item.Input, input) {
                return item
            }
        }
        return nil
    }

    // Publish immutable snapshots; comparisons and retries never hold the prepared-scorer gate.
    private func PublishInlinePlan(snapshot DecisionRegistry, plan InlinePlan) {
        while true {
            OperationScope.Check()
            let plans = Volatile.Read(in snapshot.InlinePlans)
            if FindInlinePlan(plans, plan.Input, plan.RequestFamily) != nil {
                return
            }
            let retained = Math.Min(plans.Length, 3)
            let next = [retained + 1]InlinePlan
            Array.Copy(plans, plans.Length - retained, next, 0, retained)
            next[retained] = plan
            OperationProbe.Reach("inline-plan-publish")
            OperationScope.Check()
            let previous = Interlocked.CompareExchange(ref snapshot.InlinePlans, next, plans)
            if Object.ReferenceEquals(previous, plans) {
                return
            }
        }
    }

    // Single-pass structural equality preserving signed-zero distinctions, exact numeric values,
    // and JsonObject PropertyNameCaseInsensitive semantics without allocating traversal buffers.
    private func SameContent(a JsonNode?, b JsonNode?) bool {
        OperationProbe.Reach("inline-plan-compare")
        OperationScope.Check()
        var visited = 0
        return SameContentNode(a, b, 0, ref visited)
    }

    private func SameContentNode(a JsonNode?, b JsonNode?, depth int32, ref visited int32) bool {
        visited += 1
        if (visited & 127) == 0 {
            OperationScope.Check()
        }
        if a == nil || b == nil {
            return a == nil && b == nil
        }
        if depth > 512 {
            return false
        }
        let kindA = a.GetValueKind()
        if kindA != b.GetValueKind() {
            return false
        }
        switch kindA {
            case JsonValueKind.True {
                return true
            }
            case JsonValueKind.False {
                return true
            }
            case JsonValueKind.Null {
                return true
            }
            case JsonValueKind.String {
                let sa = Js.Str(a)
                let sb = Js.Str(b)
                return sa != nil && sb != nil && String.Equals(sa, sb, StringComparison.Ordinal)
            }
            case JsonValueKind.Number {
                return SameNumber(a.AsValue(), b.AsValue())
            }
            case JsonValueKind.Array {
                let arrA = a.AsArray()
                let arrB = b.AsArray()
                let count = arrA.Count
                if count != arrB.Count {
                    return false
                }
                for j in 0 ... count {
                    let itemA = arrA[j]
                    let itemB = arrB[j]
                    if let va = itemA as JsonValue, let vb = itemB as JsonValue {
                        // Only fast-path typed CLR float32/float64 JsonValues; JsonElement-backed values
                        // coerce via TryGetSingle/TryGetDouble and could round distinct parsed numbers.
                        if !va.TryGetValue[JsonElement](out let ea) && !vb.TryGetValue[JsonElement](out let eb) {
                            visited += 1
                            if (visited & 127) == 0 {
                                OperationScope.Check()
                            }
                            if va.TryGetValue[float32](out let fa) && vb.TryGetValue[float32](out let fb) {
                                if Single.IsFinite(fa) && Single.IsFinite(fb) {
                                    if BitConverter.SingleToInt32Bits(fa) != BitConverter.SingleToInt32Bits(fb) {
                                        return false
                                    }
                                    continue
                                }
                            } else if va.TryGetValue[float64](out let da) && vb.TryGetValue[float64](out let db) {
                                if Double.IsFinite(da) && Double.IsFinite(db) {
                                    if BitConverter.DoubleToInt64Bits(da) != BitConverter.DoubleToInt64Bits(db) {
                                        return false
                                    }
                                    continue
                                }
                            }
                        }
                    }
                    if !SameContentNode(itemA, itemB, depth + 1, ref visited) {
                        return false
                    }
                }
                return true
            }
            case JsonValueKind.Object {
                let objA = a.AsObject()
                let objB = b.AsObject()
                if objA.Count != objB.Count {
                    return false
                }
                let ciA = objA.Options?.PropertyNameCaseInsensitive ?? false
                let ciB = objB.Options?.PropertyNameCaseInsensitive ?? false
                if ciA != ciB {
                    return false
                }
                let exactKeys = if ciA {
                    HashSet[string](objB.Select(kv -> kv.Key), StringComparer.Ordinal)
                } else {
                    nil
                }
                for kv in objA {
                    if !objB.TryGetPropertyValue(kv.Key, out let otherVal) ||
                        (exactKeys != nil && !exactKeys.Contains(kv.Key)) {
                        return false
                    }
                    if !SameContentNode(kv.Value, otherVal, depth + 1, ref visited) {
                        return false
                    }
                }
                return true
            }
            default {
                return JsonNode.DeepEquals(a, b)
            }
        }
    }

    private func SameNumber(va JsonValue, vb JsonValue) bool {
        if !va.TryGetValue[JsonElement](out let ea) && !vb.TryGetValue[JsonElement](out let eb) {
            if va.TryGetValue[float32](out let fa) && vb.TryGetValue[float32](out let fb) {
                if Single.IsFinite(fa) && Single.IsFinite(fb) {
                    return BitConverter.SingleToInt32Bits(fa) == BitConverter.SingleToInt32Bits(fb)
                }
            }
            if va.TryGetValue[float64](out let da) && vb.TryGetValue[float64](out let db) {
                if Double.IsFinite(da) && Double.IsFinite(db) {
                    return BitConverter.DoubleToInt64Bits(da) == BitConverter.DoubleToInt64Bits(db)
                }
            }
            if va.TryGetValue[int32](out let ia) && vb.TryGetValue[int32](out let ib) {
                return ia == ib
            }
            if va.TryGetValue[int64](out let la) && vb.TryGetValue[int64](out let lb) {
                return la == lb
            }
        }
        try {
            if !JsonNode.DeepEquals(va, vb) {
                return false
            }
            let na = Js.Num(va)
            let nb = Js.Num(vb)
            if na == nil || nb == nil {
                return false
            }
            return BitConverter.DoubleToInt64Bits(na) == BitConverter.DoubleToInt64Bits(nb)
        } catch (Exception) {
            return false
        }
    }

    private func CheckExclusiveStateKeys(o JsonObject) {
        var kinds = 0
        if o.ContainsKey("text") {
            kinds += 1
        }
        if o.ContainsKey("texts") {
            kinds += 1
        }
        if o.ContainsKey("vector") {
            kinds += 1
        }
        if o.ContainsKey("vectors") {
            kinds += 1
        }
        if o.ContainsKey("index_ref") {
            kinds += 1
        }
        if kinds > 1 {
            throw ContractError("state_shape", "Provide one kind of state")
        }
    }

    private func DecideCore(request JsonNode?, typedState[]?float32, cancellationToken CancellationToken) JsonObject {
        using let operation = OperationScope.Enter(cancellationToken)
        let snapshot = Registry()
        guard let body = Js.Obj(request) else {
            throw ContractError("request_shape", "Provide state and named questions")
        }
        guard let named = Js.Obj(Js.Get(body, "questions")) else {
            throw ContractError("request_shape", "Provide state and named questions")
        }
        if named.Count < 1 || named.Count > 32 {
            throw ContractError("question_limit", "Provide 1..32 questions")
        }
        var revision = Revision
        let model = Js.Get(body, "model")
        if let id = Js.Str(model) {
            if id != ModelId {
                throw ContractError("embedder_revision", "Unknown model; use $ModelId")
            }
        } else if let m = Js.Obj(model) {
            if m.ContainsKey("id") && Js.Str(m["id"]) != ModelId {
                throw ContractError("embedder_revision", "Unsupported reader; re-embed with the pinned profile")
            }
            if m.ContainsKey("revision") {
                revision = Js.Str(m["revision"]) ?? ""
            }
        }
        let state = Js.Get(body, "state")
        let stateObject = Js.Obj(state)
        if let so = stateObject {
            if so.ContainsKey("images") || so.ContainsKey("audios") || so.ContainsKey("image") || so.ContainsKey(
                "audio"
            ) {
                throw ContractError("media_unsupported", "This service embeds text only; send vectors for media")
            }
            CheckExclusiveStateKeys(so)
        }
        for kv in named {
            if let q = Js.Obj(kv.Value) {
                if Js.Str(Js.Get(q, "type")) == "nearest_outcome" {
                    if revision != Revision {
                        throw ContractError("embedder_revision", "Outcome stores require the pinned reader revision")
                    }
                    let states = JsonArray()
                    Js.Add(states, Js.Clone(state))
                    let batch = Outcomes.DecideBatch(states, named)
                    guard let first = Js.Clone(Js.Arr(batch["results"])!![0]) as JsonObject else {
                        throw ContractError("outcome_request", "Outcome service returned no result")
                    }
                    first["model"] = Model()
                    first["index_ref"] = nil
                    return first
                }
            }
        }
        var index IndexEntry? = nil
        if let so = stateObject {
            if so.ContainsKey("index_ref") {
                index = SnapshotIndex(snapshot, Js.Str(so["index_ref"]))
            }
        }
        var texts[]?string = nil
        if index == nil {
            if let s = Js.Str(state) {
                texts = []string{s}
            } else if let so = stateObject {
                if let t = Js.Str(Js.Get(so, "text")) {
                    texts = []string{t}
                } else if let list = Js.Arr(Js.Get(so, "texts")) {
                    if list.Count < 1 || list.Count > 512 {
                        throw ContractError("state_texts", "Provide 1..512 texts")
                    }
                    let parsed = [list.Count]string
                    for i in 0 ... list.Count {
                        guard let item = Js.Str(list[i]) else {
                            throw ContractError("state_texts", "Provide 1..512 texts")
                        }
                        parsed[i] = item
                    }
                    texts = parsed
                }
            }
        }
        let values = if let vector = typedState {
            StateValue([][]float32{vector}, false)
        } else if let ix = index {
            let stateValue = StateValue(ix.Vectors, true)
            stateValue.SetTag(ix.Tag)
            stateValue.InputKind = ix.InputKind
            stateValue
        } else {
            VectorForFeatures(state, revision, 512, OperationScope.Token, nil, true)
        }
        let family = Js.Str(Js.Get(body, "family"))
        let answers = JsonObject()
        let events = if diagnostics != nil {
            List[DecisionDiagnostic]()
        } else {
            nil
        }
        let normalized = Dictionary[string, JsonNode?]()
        let cachedPlans = Dictionary[string, InlinePlan]()
        let candidates = Dictionary[string, JsonObject]()
        let questionReaders = Dictionary[string, ReaderIdentity]()
        for kv in named {
            normalized[kv.Key] = if let q = Js.Obj(kv.Value) {
                var hit InlinePlan? = nil
                var eligible = false
                if Dimensions <= 2048 && (family == nil || family.Length <= InlineCharacterCapacity) {
                    if let reference = Js.Str(Js.Get(q, "question_ref")) {
                        if snapshot.Questions.TryGetValue(reference, out let registered) {
                            if let options = Js.Arr(registered.Definition["options"]) && options.Count <= 16 {
                                eligible = true
                            }
                        }
                    } else if !q.ContainsKey("question_ref") && (Js.Str(Js.Get(q, "type")) ?? "Choice") == "Choice" {
                        if let options = Js.Arr(q["options"]) && options.Count <= 16 {
                            eligible = true
                            for option in options {
                                if let item = Js.Obj(option) {
                                    if item.ContainsKey("label") && Js.Str(item["label"]) == nil {
                                        eligible = false
                                        break
                                    }
                                }
                            }
                        }
                    }
                    if eligible {
                        let plans = Volatile.Read(in snapshot.InlinePlans)
                        hit = FindInlinePlan(plans, q, family)
                    }
                }
                if let found = hit {
                    cachedPlans[kv.Key] = found
                    if let reference = Js.Str(Js.Get(q, "question_ref")) {
                        if snapshot.Questions.TryGetValue(reference, out let registered) {
                            if let identity = registered.ReaderIdentity {
                                questionReaders[kv.Key] = identity
                            }
                        }
                    }
                    found.Question as JsonNode
                } else {
                    let kind = Js.Str(Js.Get(q, "type"))
                    if kind == "PopulationShift" || kind == "SetMembership" {
                        CheckSpaceRows(values.Rows.Length)
                    }
                    let reads = List[bool]()
                    let result = ReadQuestion(q, revision, reads)
                    var reader = if reads.Count > 0 {
                        ActualReaderIdentity()
                    } else {
                        nil
                    }
                    if let handle = Js.Str(Js.Get(q, "question_ref")) {
                        if snapshot.Questions.TryGetValue(handle, out let registered) {
                            reader = registered.ReaderIdentity
                        }
                    }
                    if let identity = reader {
                        questionReaders[kv.Key] = identity
                    }
                    if reads.Count == 0 && eligible && Cacheable(q) && Cacheable(result) {
                        candidates[kv.Key] = q.DeepClone().AsObject()
                    }
                    result
                }
            } else {
                Js.Clone(kv.Value)
            }
        }
        for kv in normalized {
            OperationScope.Check()
            var plan InlinePlan? = nil
            if cachedPlans.TryGetValue(kv.Key, out let cached) {
                if let original = Js.Obj(named[kv.Key]) {
                    if Js.Str(Js.Get(original, "question_ref")) != nil {
                        CheckReferenceOverrides(original, false)
                    }
                }
                plan = cached
            }
            if candidates.TryGetValue(kv.Key, out let input) {
                let (q, kind, threshold, entry, resolved) = PlanQuestion(kv.Value, family, snapshot)
                plan = InlinePlan(input, family, q, kind, threshold, entry, resolved)
            }
            ValidateReaderMatch(named[kv.Key], family, values, index, snapshot)
            let answer = AnswerQuestion(kv.Value, family, values, index, texts, revision, snapshot, events, plan)
            if plan != nil && candidates.ContainsKey(kv.Key) &&
                (plan.Entry == nil || FamilySnapshot.IsBuiltin(plan.Entry)) &&
                Cacheable(plan.Question) {
                PublishInlinePlan(snapshot, plan)
            }
            ApplyTextInformation(answer, values)
            var reader = if values.EmbeddingRows != nil {
                values.ReaderIdentity
            } else {
                index?.ReaderIdentity
            }
            if questionReaders.TryGetValue(kv.Key, out let questionReader) {
                reader = questionReader
            }
            if let identity = reader {
                answer["reader_identity"] = identity.ToJson()
            }
            answers[kv.Key] = answer
        }
        let onDemand = index == nil &&
            (
            Js.Str(state) != nil ||
                (stateObject != nil && (stateObject.ContainsKey("text") || stateObject.ContainsKey("texts")))
        )
        let tag = if let featureTag = values.Tag {
            featureTag
        } else if onDemand {
            TextTag
        } else {
            VectorTag(Profile.Id, Profile.Revision, "untagged", Dimensions)
        }
        let response = JsonObject()
        response["answers"] = answers
        response["vector"] = if onDemand {
            if values.Plural {
                Js.FromMatrix(values.Rows) as JsonNode
            } else {
                Js.FromVector(values.Rows[0]) as JsonNode
            }
        } else {
            nil
        }
        response["vector_tag"] = tag.ToJson()
        response["model"] = Model()
        response["index_ref"] = if let ix = index {
            JsonValue.Create(ix.Handle) as JsonNode
        } else {
            nil
        }
        OperationScope.Check()
        if let pending = events {
            for item in pending {
                Notify(item)
            }
        }
        return response
    }

    private func ApplyTextInformation(answer JsonObject, values StateValue) {
        guard let rows = values.EmbeddingRows else {
            return
        }
        if values.Plural {
            if let resultRows = Js.Arr(answer["rows"]) {
                for i in 0 ... Math.Min(rows.Length, resultRows.Count) {
                    if let row = Js.Obj(resultRows[i]) {
                        ApplyRowInformation(row, rows[i])
                    }
                }
            }
            var any = false
            var known = true
            for row in rows {
                if let info = row.Info, let truncated = info.Truncated {
                    any = any || truncated
                } else {
                    known = false
                }
            }
            if any || known {
                answer["truncated"] = any
            }
        } else if rows.Length == 1 {
            ApplyRowInformation(answer, rows[0])
        }
    }

    private func ApplyRowInformation(answer JsonObject, row EmbeddingRow) {
        if let info = row.Info {
            if let count = info.TokenCount {
                answer["token_count"] = count
            }
            if let truncated = info.Truncated {
                answer["truncated"] = truncated
            }
        }
    }

    private func PlanQuestion(node JsonNode?, requestFamily string?, snapshot DecisionRegistry)(
        JsonObject,
        string,
        float64?,
        IFamily?,
        ResolvedQuestion?
    ) {
        guard let original = Js.Obj(node) else {
            throw ContractError("question_shape", "Each question must be an object")
        }
        var question = original
        if let handle = Js.Str(Js.Get(original, "question_ref")) {
            if !snapshot.Questions.ContainsKey(handle) {
                throw ContractError("question_handle", "Missing or stale question handle", 404)
            }
            CheckReferenceOverrides(original, false)
            question = Merge(snapshot.Questions[handle].Definition, original)
        }
        if !question.ContainsKey("family") {
            if let rf = requestFamily {
                if rf.Length > 0 {
                    question = Merge(question, JsonObject())
                    question["family"] = rf
                }
            }
        }
        RequireReaderMatch(question)
        let kind = Js.Str(Js.Get(question, "type")) ?? "Choice"
        let threshold = Threshold(question)
        let familyName = Js.Str(Js.Get(question, "family")) ?? (requestFamily ?? "")
        var entry IFamily? = nil
        if snapshot.Families.TryGetValue(familyName, out let found) {
            entry = found
        }
        let requireFamily = RequireFamilyScorer(question)
        if entry is PointwiseFamily && kind != "Rank" {
            throw ContractError("family_kind", "A pointwise family answers Rank questions")
        }
        if requireFamily &&
            (
            entry is IRegressionFamily ||
                (kind != "Choice" && kind != "Score" && kind != "Noul" && kind != "IndexApply" && kind != "Rank")
        ) {
            throw ContractError("scorer_requirement", "require_family_scorer applies to option scoring only")
        }
        var resolved ResolvedQuestion? = nil
        if kind == "Choice" || kind == "Score" || kind == "Noul" || kind == "IndexApply" {
            if !(entry is IRegressionFamily) {
                resolved = Resolve(question, kind, snapshot)
            }
        } else if kind != "NearestReference" && kind != "PopulationShift" && kind != "SetMembership" && kind != "Rank" {
            throw ContractError("question_type", "Unsupported question type $kind")
        }
        return (question, kind, threshold, entry, resolved)
    }

    private func RankPointwise(
        question JsonObject,
        family PointwiseFamily,
        values StateValue,
        index IndexEntry?,
        snapshot DecisionRegistry
    ) JsonObject {
        for kv in question {
            if kv.Key != "type" &&
                kv.Key != "family" &&
                kv.Key != "context" &&
                kv.Key != "ids" &&
                kv.Key != "require_family_scorer" &&
                kv.Key != "require_reader_match" {
                throw ContractError("rank_question", "Unsupported Rank field '${kv.Key}'")
            }
        }
        if !values.Plural || values.Rows.Length > 512 || values.InputKind != "vector" {
            throw ContractError("rank_candidates", "Rank needs 1..512 candidate rows")
        }
        let featureTag = if family.Tag.Representation == "features" {
            family.Tag
        } else {
            nil
        }
        let context = VectorForFeatures(question["context"], nil, 1, OperationScope.Token, featureTag)
        CheckFamilyFeatures(family, context.Tag)
        if context.Plural || context.InputKind != "vector" {
            throw ContractError("rank_context", "Rank context must be one numeric vector")
        }
        let ids = [values.Rows.Length]string
        if let ix = index {
            if question.ContainsKey("ids") {
                throw ContractError("rank_candidates", "Index candidates use their registered identities")
            }
            Array.Copy(ix.Ids, ids, ids.Length)
        } else {
            guard let supplied = Js.Arr(question["ids"]) else {
                throw ContractError("rank_candidates", "Inline candidates need one distinct string id per row")
            }
            if supplied.Count != ids.Length {
                throw ContractError("rank_candidates", "Inline candidate ids must match the rows")
            }
            for i in 0 ... ids.Length {
                ids[i] = Js.Str(supplied[i]) ?? throw ContractError("rank_candidates", "Candidate ids must be strings")
            }
        }
        let seen = HashSet[string](StringComparer.Ordinal)
        for i in 0 ... ids.Length {
            OperationScope.Check()
            if ids[i].Length == 0 || ids[i].Length > 256 || !seen.Add(ids[i]) {
                throw ContractError(
                    "rank_candidates",
                    "Candidate ids must be distinct nonempty strings of at most 256 characters"
                )
            }
        }
        let (normContext, contextScore) = family.PrepareContext(context.Rows[0])
        let candidateNormalized = index != nil
        let ranked = List[PointwiseRankItem](ids.Length)
        for i in 0 ... ids.Length {
            OperationScope.Check()
            let probability = family.PreparedProbability(normContext, contextScore, values.Rows[i], candidateNormalized)
            ranked.Add(PointwiseRankItem(ids[i], probability))
        }
        let ordered = ranked
            .OrderByDescending(item -> item.Probability)
            .ThenBy(item -> item.Id, StringComparer.Ordinal)
            .ToArray()
        var total = 0.0
        for item in ordered {
            total += item.Probability
        }
        let snapshotId = SnapshotIdentity(snapshot, family)
        let calibrated = family.RawCalibrated &&
            family.Provenance == "fitted" &&
            family.VerifiedIdentity != nil &&
            family.VerifiedIdentity == snapshotId
        let resultRows = JsonArray()
        for item in ordered {
            OperationScope.Check()
            let row = JsonObject()
            row["id"] = item.Id
            row["probability"] = item.Probability
            row["calibrated"] = calibrated
            row["rank_weight"] = if total > 0 {
                item.Probability / total
            } else {
                1.0 / float64(ordered.Length)
            }
            Js.Add(resultRows, row)
        }
        let result = JsonObject()
        result["rows"] = resultRows
        result["calibrated"] = calibrated
        result["rank_weight_scope"] = "normalized pointwise scores; not a posterior"
        ApplyFamilyIdentity(result, snapshotId, FamilyProvenance(family))
        return result
    }

    private func AnswerQuestion(
        node JsonNode?,
        requestFamily string?,
        values StateValue,
        index IndexEntry?,
        texts[]?string,
        revision string,
        snapshot DecisionRegistry,
        events List[DecisionDiagnostic]?,
        cached InlinePlan? = nil
    ) JsonObject {
        OperationScope.Check()
        let (question, kind, threshold, entry, resolved) = if let plan = cached {
            (plan.Question, plan.Kind, plan.Threshold, plan.Entry, plan.Resolved)
        } else {
            PlanQuestion(node, requestFamily, snapshot)
        }
        if let family = entry {
            CheckFamilyFeatures(family, values.Tag)
        }
        if kind == "Rank" {
            let family = entry as PointwiseFamily ??
                throw ContractError("family_kind", "Rank requires an existing pointwise family")
            return RankPointwise(question, family, values, index, snapshot)
        }
        switch kind {
            case "NearestReference" {
                return NearestReference(question, values, threshold, snapshot)
            }
            case "PopulationShift" {
                CheckSpaceRows(values.Rows.Length)
                return PopulationShift(question, values, revision)
            }
            case "SetMembership" {
                CheckSpaceRows(values.Rows.Length)
                return SetMembership(question, values, threshold)
            }
            default { }
        }
        if let regress = entry as IRegressionFamily {
            if kind != "Score" && kind != "IndexApply" {
                throw ContractError("family_kind", "A regression family answers Score questions")
            }
            if values.Rows.Length > 512 {
                throw ContractError("stream_required", "Use /index-apply for responses above 512 rows", 413)
            }
            let rows = RegressionAnswersSnapshot(regress, values.Rows, texts, snapshot)
            if !values.Plural {
                return rows[0]
            }
            if rows.Length > 512 {
                throw ContractError("stream_required", "Use /index-apply for responses above 512 rows", 413)
            }
            let list = JsonArray()
            for i in 0 ... rows.Length {
                rows[i]["id"] = if let ix = index {
                    JsonValue.Create(ix.Ids[i]) as JsonNode
                } else {
                    JsonValue.Create(i) as JsonNode
                }
                Js.Add(list, rows[i])
            }
            let wrapped = JsonObject()
            wrapped["rows"] = list
            ApplyFamilyIdentity(wrapped, SnapshotIdentity(snapshot, regress), FamilyProvenance(regress))
            return wrapped
        }
        let r = resolved!!
        let choiceFamily = entry as IChoiceFamily
        if kind == "IndexApply" {
            if let cf = choiceFamily {
                if cf.Fields {
                    throw ContractError("family_state", "Multi-vector families cannot consume single-vector index rows")
                }
            }
            if !values.Plural {
                throw ContractError("index_input", "IndexApply requires multiple rows")
            }
            let cap = StreamInt(question, "row_cap", values.Rows.Length, 0, 1000000)
            let batch = StreamInt(question, "batch_size", 65536, 1, 65536)
            if cap > 512 {
                throw ContractError("stream_required", "Use /index-apply for responses above 512 rows", 413)
            }
            let list = JsonArray()
            let count = Math.Min(cap, values.Rows.Length)
            let applicable = ApplicableScoped(r, values.Tag, values.InputKind)
            let normalizedRows = index != nil
            let logitLen = r.Labels.Length + 1
            let logitsBuf = [logitLen]float64
            let probsBuf = [logitLen]float64
            let prepared = if normalizedRows {
                r.Scorer as PreparedQuestion
            } else {
                nil
            }
            for i in 0 ... count {
                let logits = if let pq = prepared {
                    pq.LogitsInto(values.Rows[i], logitsBuf)
                    logitsBuf
                } else {
                    RowLogits(r.Scorer, values.Rows[i], logitLen, normalized: normalizedRows)
                }
                let row = ChoiceAnswerWithScoped(r, logits, applicable, values.InputKind, threshold, probsBuf)
                if i == 0 {
                    Served(events, Js.Str(Js.Get(question, "family")) ?? "", entry, r, row)
                }
                row["id"] = if let ix = index {
                    JsonValue.Create(ix.Ids[i]) as JsonNode
                } else {
                    JsonValue.Create(i) as JsonNode
                }
                Js.Add(list, row)
            }
            let result = JsonObject()
            result["rows"] = list
            result["batches"] = (count + batch - 1) / batch
            ApplyResolvedMetadata(result, r)
            return result
        }
        var fieldScorer IFieldChoiceScorer? = nil
        if values.Plural {
            if let cf = choiceFamily {
                if !cf.Fields {
                    throw ContractError("family_state", "This family was registered with single-vector states")
                }
                if index != nil {
                    throw ContractError("family_state", "Multi-vector families cannot consume single-vector index rows")
                }
                guard let fs = r.Scorer as IFieldChoiceScorer else {
                    throw ContractError("family_scorer", "Multi-vector families require an IFieldChoiceScorer")
                }
                fieldScorer = fs
            } else {
                throw ContractError(
                    "unsupported_input",
                    "$kind answers one item; ask an IndexApply question to answer each row of a plural state, or name a registered field family for one multi-field item"
                )
            }
        } else if let cf = choiceFamily {
            if cf.Fields {
                throw ContractError("family_state", "This family requires multi-vector states")
            }
        }
        let logits = if let fs = fieldScorer {
            let fieldLogits = fs.FieldLogits(CopyRows(values.Rows))
            CheckCustomLogits(fieldLogits, r.Labels.Length + 1)
            fieldLogits
        } else {
            RowLogits(r.Scorer, values.Rows[0], r.Labels.Length + 1)
        }
        OperationScope.Check()
        let k = logits.Length - 1
        var p[]?float64 = nil
        let answer = if kind == "Choice" {
            ChoiceAnswer(r, logits, values.Tag, values.InputKind, threshold)
        } else {
            let probs = if kind == "Noul" {
                let opts = [k]float64
                Array.Copy(logits, 0, opts, 0, k)
                let none = Prob.Sigmoid((logits[k] - Prob.LogSumExp(opts)) / r.Temperature)
                let inScope = Prob.Softmax(opts, GenericTemperature)
                let noul = [k + 1]float64
                for i in 0 ... k {
                    noul[i] = inScope[i] * (1.0 - none)
                }
                noul[k] = none
                noul
            } else {
                Prob.Softmax(logits, r.Temperature)
            }
            p = probs
            let result = Answer(probs, r.Labels, r.Calibrated, threshold)
            ApplyResolvedMetadata(result, r)
            result
        }
        if kind == "Score" {
            let probs = p!!
            var scores = [k]float64
            for i in 0 ... k {
                scores[i] = float64(i)
            }
            if question.ContainsKey("scores") {
                let given = Js.Vector64(question["scores"])
                if given == nil || given.Length != k || !VectorMath.IsFinite64(given) {
                    throw ContractError("rubric", "Finite scores must match ordered rubric")
                }
                scores = given
            }
            var mass = 0.0
            var total = 0.0
            for i in 0 ... k {
                mass += probs[i]
                total += probs[i] * scores[i]
            }
            answer["expected_score"] = if mass != 0 {
                JsonValue.Create(total / mass) as JsonNode
            } else {
                nil
            }
            answer["score_conditioned_on_not_none"] = true
        }
        if kind == "Noul" {
            answer["answer"] = if p!![k] >= (threshold ?? 0.5) {
                "none"
            } else {
                "in_scope"
            }
        }
        Served(events, Js.Str(Js.Get(question, "family")) ?? "", entry, r, answer)
        return answer
    }

    private func NearestReference(
        question JsonObject,
        values StateValue,
        threshold float64?,
        snapshot DecisionRegistry
    ) JsonObject {
        let store = SnapshotIndex(snapshot, Js.Str(Js.Get(question, "index_ref")))
        CheckFeatureTags(store.Tag, values.Tag)
        guard let outcomes = store.Outcomes else {
            throw ContractError("nearest_input", "NearestReference needs one vector and labeled store")
        }
        if values.Plural {
            throw ContractError("nearest_input", "NearestReference needs one vector and labeled store")
        }
        let x = VectorMath.Normalize(values.Rows[0])
        let n = store.Vectors.Length
        let scores = [n]float64
        for i in 0 ... n {
            OperationScope.Check()
            scores[i] = VectorMath.Dot(x, store.Vectors[i])
        }
        let parsedOutcomes = if let cached = Volatile.Read(in store.CachedOutcomeLabels) {
            cached
        } else {
            let (d, rl) = OutcomeLabels(outcomes)
            let created = CachedIndexOutcomes(d, rl)
            Volatile.Write(ref store.CachedOutcomeLabels, created)
            created
        }
        let distinct = parsedOutcomes.Distinct
        let referenceLabel = parsedOutcomes.ReferenceLabel
        if distinct.Length < 2 {
            throw ContractError("nearest_labels", "Need at least two reference outcomes")
        }
        let nearest = SpaceOps.Nearest(scores, referenceLabel, distinct)
        let familyName = Js.Str(Js.Get(question, "family")) ?? ""
        let t = TemperatureFor(familyName, "NearestReference", snapshot)
        let probability = Prob.Sigmoid(nearest.Margin / t)
        let k = if question.ContainsKey("k") {
            Js.Int(question["k"]) ?? -1
        } else {
            5
        }
        if k < 1 || k > 100 || (question.ContainsKey("k") && Js.Num(question["k"]) != float64(k)) {
            throw ContractError("nearest_k", "Reference count must be in 1..100")
        }
        // Bounded min-heap of size `take <= 100` keeping the top-k largest (score, index) pairs.
        let take = Math.Min(k, n)
        let heapScore = [take]float64
        let heapIdx = [take]int32
        var heapSize = 0
        for i in 0 ... n {
            if (i & 255) == 0 {
                OperationScope.Check()
            }
            let sc = scores[i]
            if heapSize < take {
                heapScore[heapSize] = sc
                heapIdx[heapSize] = i
                SiftUpMin(heapScore, heapIdx, heapSize)
                heapSize += 1
            } else if sc > heapScore[0] || (sc == heapScore[0] && i > heapIdx[0]) {
                heapScore[0] = sc
                heapIdx[0] = i
                SiftDownMin(heapScore, heapIdx, 0, heapSize)
            }
        }
        var end = heapSize - 1
        while end > 0 {
            let ts = heapScore[0]
            heapScore[0] = heapScore[end]
            heapScore[end] = ts
            let ti = heapIdx[0]
            heapIdx[0] = heapIdx[end]
            heapIdx[end] = ti
            SiftDownMin(heapScore, heapIdx, 0, end)
            end -= 1
        }
        let evidence = JsonArray()
        for i in 0 ... heapSize {
            Js.Add(evidence, store.Ids[heapIdx[i]])
        }
        let label = nearest.Label
        let result = JsonObject()
        result["answer"] = if threshold == nil || probability >= threshold {
            label
        } else {
            "none"
        }
        let probabilities = JsonObject()
        probabilities[label] = probability
        probabilities["none"] = 1.0 - probability
        result["probabilities"] = probabilities
        result["confidence"] = probability
        result["calibrated"] = false
        if AllowUnboundCalibration && SnapshotCalibration(snapshot, familyName, "NearestReference") != nil {
            result["calibration_warning"] = "unbound legacy temperature"
        }
        result["evidence_ids"] = evidence
        result["margin"] = nearest.Margin
        result["none_semantics"] = "cannot affirm nearest outcome; not calibrated corpus-wide OOD"
        if let identity = store.ReaderIdentity {
            result["reader_identity"] = identity.ToJson()
        }
        return result
    }

    // Distinct outcome labels (numeric order when every outcome is a number, ordinal otherwise) and each row's label index.
    private func SiftUpMin(scores[]float64, indices[]int32, index int32) {
        var i = index
        while i > 0 {
            let parent = (i - 1) >> 1
            if scores[i] < scores[parent] || (scores[i] == scores[parent] && indices[i] < indices[parent]) {
                let ts = scores[i]
                scores[i] = scores[parent]
                scores[parent] = ts
                let ti = indices[i]
                indices[i] = indices[parent]
                indices[parent] = ti
                i = parent
            } else {
                break
            }
        }
    }

    private func SiftDownMin(scores[]float64, indices[]int32, index int32, size int32) {
        var i = index
        while true {
            let left = (i << 1) + 1
            if left >= size {
                break
            }
            let right = left + 1
            var smallest = left
            if right < size &&
                (scores[right] < scores[left] || (scores[right] == scores[left] && indices[right] < indices[left])) {
                smallest = right
            }
            if scores[smallest] < scores[i] || (scores[smallest] == scores[i] && indices[smallest] < indices[i]) {
                let ts = scores[i]
                scores[i] = scores[smallest]
                scores[smallest] = ts
                let ti = indices[i]
                indices[i] = indices[smallest]
                indices[smallest] = ti
                i = smallest
            } else {
                break
            }
        }
    }

    private func OutcomeLabels(outcomes JsonArray)([]string, []int32) {
        let n = outcomes.Count
        let text = [n]string
        var numeric = true
        let numbers = [n]float64
        for i in 0 ... n {
            OperationScope.Check()
            text[i] = IdText(outcomes[i])
            if text[i] == "none" {
                throw ContractError("nearest_labels", "Outcome labels cannot be 'none'")
            }
            if let v = Js.Num(outcomes[i]) {
                numbers[i] = v
            } else {
                numeric = false
            }
        }
        let distinct = List[int32]()
        let seen = HashSet[string]()
        for i in 0 ... n {
            OperationScope.Check()
            if seen.Add(text[i]) {
                distinct.Add(i)
            }
        }
        distinct.Sort(
            (a, b) -> if numeric {
                numbers[a].CompareTo(numbers[b])
            } else {
                String.CompareOrdinal(text[a], text[b])
            }
        )
        let labels = distinct.Select(i -> text[i]).ToArray()
        let position = Dictionary[string, int32]()
        for i in 0 ... labels.Length {
            position[labels[i]] = i
        }
        let reference = [n]int32
        for i in 0 ... n {
            OperationScope.Check()
            reference[i] = position[text[i]]
        }
        return (labels, reference)
    }

    private func PopulationShift(question JsonObject, values StateValue, revision string) JsonObject {
        if !question.ContainsKey("batch_b") {
            throw ContractError("population_input", "Provide two populations")
        }
        let other = Vector(question["batch_b"], revision)
        CheckFeatureTags(values.Tag, other.Tag)
        if !values.Plural || !other.Plural || values.Rows.Length < 2 || other.Rows.Length < 2 {
            throw ContractError("population_input", "Provide two populations")
        }
        let bandwidth = if question.ContainsKey("bandwidth") {
            Js.Num(question["bandwidth"]) ?? Double.NaN
        } else {
            1.0
        }
        if !Double.IsFinite(bandwidth) || bandwidth <= 0 {
            throw ContractError("population_input", "Bandwidth must be positive and finite")
        }
        var shift ShiftResult
        try {
            shift = SpaceOps.PopulationShift(values.Rows, other.Rows, bandwidth, 200)
        } catch (e ArgumentException) {
            throw ContractError("population_input", e.Message)
        }
        let result = JsonObject()
        result["shifted"] = shift.Shifted
        result["p_value"] = shift.PValue
        result["effect_size"] = shift.EffectSize
        result["test"] = shift.Test
        result["answer"] = shift.Shifted
        result["probabilities"] = nil
        result["confidence"] = nil
        result["calibrated"] = false
        result["p_value_is_posterior"] = false
        return result
    }

    private func SetMembership(question JsonObject, values StateValue, threshold float64?) JsonObject {
        let result = JsonObject()
        if question.ContainsKey("members") {
            let members = Vector(question["members"])
            CheckFeatureTags(values.Tag, members.Tag)
            if values.Plural || !members.Plural {
                throw ContractError("set_input", "Provide candidate and members")
            }
            if threshold != nil {
                throw ContractError("threshold", "Geometric membership has no probability threshold")
            }
            let m = SpaceOps.Membership(values.Rows[0], members.Rows)
            result["answer"] = m.IsMember
            result["distance"] = m.Distance
            result["reference_cutoff"] = m.ReferenceCutoff
            result["probabilities"] = nil
            result["confidence"] = nil
            result["calibrated"] = false
            result["experimental"] = true
            result["scope"] = "geometric k-NN density; not a posterior"
            return result
        }
        if !values.Plural || values.Rows.Length < 2 {
            throw ContractError("set_input", "Odd-one-out requires multiple vectors")
        }
        let method = Js.Str(Js.Get(question, "method")) ?? "centroid"
        if question.ContainsKey("method") && Js.Str(question["method"]) == nil {
            throw ContractError("set_input", "Use centroid or knn5")
        }
        if method == "knn5" {
            if threshold != nil {
                throw ContractError("threshold", "Density ranking has no probability threshold")
            }
            let count = if question.ContainsKey("outliers") {
                Js.Int(question["outliers"]) ?? 0
            } else {
                1
            }
            if count < 1 ||
                count >= values.Rows.Length ||
                (question.ContainsKey("outliers") && Js.Num(question["outliers"]) != float64(count)) {
                throw ContractError("set_input", "Outlier count must be in 1..row_count-1")
            }
            let scores = SpaceOps.KnnOutlierScores(values.Rows)
            let order = List[int32](Enumerable.Range(0, scores.Length))
            order.Sort(
                (a, b) -> {
                    let c = scores[b].CompareTo(scores[a])
                    return if c != 0 {
                        c
                    } else {
                        b.CompareTo(a)
                    }
                }
            )
            if count == 1 {
                result["answer"] = order[0]
            } else {
                let top = JsonArray()
                for i in 0 ... count {
                    Js.Add(top, order[i])
                }
                result["answer"] = top
            }
            result["distances"] = Js.FromVector64(scores)
            result["probabilities"] = nil
            result["confidence"] = nil
            result["calibrated"] = false
            result["scope"] = "k-NN density ranking; not a posterior"
            return result
        }
        if method != "centroid" {
            throw ContractError("set_input", "Use centroid or knn5")
        }
        let distance = SpaceOps.LeaveOneOutDistances(values.Rows)
        let p = Prob.Softmax(distance, 1.0)
        let probabilities = JsonObject()
        for i in 0 ... p.Length {
            probabilities["$i"] = p[i]
        }
        let confidence = p.Max()
        if let t = threshold && confidence < t {
            result["answer"] = "none"
        } else {
            result["answer"] = Prob.ArgMax(distance)
        }
        result["probabilities"] = probabilities
        result["confidence"] = confidence
        result["calibrated"] = false
        result["distances"] = Js.FromVector64(distance)
        return result
    }

    // ---- Helpers -------------------------------------------------------------------------------------------

    // Reading can invoke a slow embedder. Only the resulting vectors enter registry critical sections.
    private func ReadQuestion(question JsonObject, revision string, reads List[bool]? = nil) JsonObject {
        let q = question.DeepClone().AsObject()
        if q.ContainsKey("question_ref") {
            return q
        }
        let kind = Js.Str(Js.Get(q, "type")) ?? "Choice"
        let field = if kind == "PopulationShift" {
            "batch_b"
        } else if kind == "SetMembership" {
            "members"
        } else {
            ""
        }
        if field.Length > 0 && q.ContainsKey(field) {
            let value = Vector(q[field], revision)
            if value.InputKind == "text" {
                if let tracked = reads {
                    tracked.Add(true)
                }
            }
            let converted = if value.Plural {
                Js.FromMatrix(value.Rows) as JsonNode
            } else {
                Js.FromVector(value.Rows[0]) as JsonNode
            }
            if let tag = value.Tag {
                let tagged = JsonObject()
                tagged[
                    if value.Plural {
                        "vectors"
                    } else {
                        "vector"
                    }
                ] = converted
                tagged["tag"] = tag.ToJson()
                q[field] = tagged
            } else {
                q[field] = converted
            }
        }
        if kind != "Choice" && kind != "Score" && kind != "Noul" && kind != "IndexApply" {
            return q
        }
        guard let options = Js.Arr(Js.Get(q, "options")) else {
            return q
        }
        if options.Count < 1 || options.Count > 256 {
            throw ContractError("option_limit", "Provide 1..256 options")
        }
        let instruction = if q.ContainsKey("instructions_vec") {
            q["instructions_vec"]
        } else {
            Js.Get(q, "instructions") ?? JsonValue.Create("What is the topic?")
        }
        let semantics = JsonObject()
        var hasText = false
        if let text = InputText(instruction) ?? Js.Str(Js.Get(q, "instructions")) {
            semantics["instructions"] = text
            q["instructions"] = text
            hasText = true
        }
        let optionTexts = JsonArray()
        let pendingTexts = List[string]()
        let pendingSlots = List[int32]()
        var instrVec[]?float32 = nil
        if let directInstr = TryDirectText(instruction) {
            if directInstr.Length < 1 || directInstr.Length > MaximumTextLength {
                throw ContractError("text_length", "Texts must contain 1..32768 UTF-16 code units")
            }
            pendingTexts.Add(directInstr)
            pendingSlots.Add(-1)
        } else {
            instrVec = ReadQuestionOne(instruction, "instructions", "Instructions must be one vector", reads)
        }
        let converted = JsonArray()
        let optionItems = [options.Count]JsonObject
        for i in 0 ... options.Count {
            let option = options[i]
            let o = Js.Obj(option)
            let source = if let item = o {
                if item.ContainsKey("vector") {
                    if !item.ContainsKey("text") {
                        item as JsonNode
                    } else if Js.Arr(item["vector"]) != nil &&
                        (item.Count == 2 || (item.Count == 3 && item.ContainsKey("label"))) {
                        item["vector"]
                    } else {
                        let vectorInput = item.DeepClone().AsObject()
                        vectorInput.Remove("text")
                        vectorInput as JsonNode
                    }
                } else {
                    Js.Get(item, "label")
                }
            } else {
                option
            }
            let explicitText = if let item = o {
                Js.Str(item["text"])
            } else {
                nil
            }
            let optionText = explicitText ?? InputText(source)
            Js.Add(
                optionTexts,
                if let text = optionText {
                    JsonValue.Create(text) as JsonNode
                } else {
                    nil
                }
            )
            hasText = hasText || optionText != nil
            let value = JsonObject()
            value["label"] = if let item = o {
                if item.ContainsKey("label") {
                    IdText(item["label"])
                } else {
                    "$i"
                }
            } else {
                Js.Str(option) ?? "$i"
            }
            if let directOpt = TryDirectText(source) {
                if directOpt.Length < 1 || directOpt.Length > MaximumTextLength {
                    throw ContractError("text_length", "Texts must contain 1..32768 UTF-16 code units")
                }
                pendingTexts.Add(directOpt)
                pendingSlots.Add(i)
            } else {
                value["vector"] = Js.FromVector(
                    ReadQuestionOne(source, "options", "Each option must be one vector", reads)
                )
            }
            if let text = optionText {
                value["text"] = text
            }
            optionItems[i] = value
            Js.Add(converted, value)
        }
        if pendingTexts.Count > 0 {
            let embedded = Embed(pendingTexts.ToArray(), OperationScope.Token)
            if let tracked = reads {
                tracked.Add(true)
            }
            for k in 0 ... pendingSlots.Count {
                let slot = pendingSlots[k]
                if slot < 0 {
                    instrVec = embedded[k]
                } else {
                    optionItems[slot]["vector"] = Js.FromVector(embedded[k])
                }
            }
        }
        q["instructions_vec"] = Js.FromVector(instrVec!!)
        q["options"] = converted
        q.Remove("_calibration_semantics")
        if hasText {
            semantics["options"] = optionTexts
            q["_calibration_semantics"] = semantics
        }
        return q
    }

    private func ReadQuestionOne(value JsonNode?, code string, message string, reads List[bool]?)[]float32 {
        let state = Vector(value)
        if state.Plural {
            throw ContractError(code, message)
        }
        if state.InputKind == "text" {
            if let tracked = reads {
                tracked.Add(true)
            }
        }
        return state.Rows[0]
    }

    private func CheckSpaceRows(count int32) {
        if count > 512 {
            throw ContractError(
                "space_rows",
                "PopulationShift and SetMembership support at most 512 state rows; sample the index first",
                413
            )
        }
    }

    private func CheckRegressionRows(form string, count int32) {
        if form == "kernel_ridge" && count > 512 {
            throw ContractError("family_examples", "kernel_ridge supports at most 512 examples", 413)
        }
    }

    private func BoundedInteger(value JsonObject, key string, fallback int32, minimum int32, maximum int32) int32 {
        if !value.ContainsKey(key) {
            return fallback
        }
        guard let integer = Js.Int(value[key]) else {
            throw ContractError("family_cv", "cv.$key must be an integer in $minimum..$maximum")
        }
        if integer < minimum || integer > maximum {
            throw ContractError("family_cv", "cv.$key must be an integer in $minimum..$maximum")
        }
        return integer
    }

    // Probabilities over `labels` + "none" to an answer; "none" when the best probability is below `threshold`.
    public func Answer(p[]float64, labels[]string, calibrated bool, threshold float64?) JsonObject {
        let best = Prob.ArgMax(p)
        let confidence = p[best]
        var answer = if best < labels.Length {
            labels[best]
        } else {
            "none"
        }
        if let t = threshold {
            if confidence < t {
                answer = "none"
            }
        }
        let probabilities = JsonObject()
        for i in 0 ... labels.Length {
            probabilities[labels[i]] = p[i]
        }
        probabilities["none"] = p[labels.Length]
        let result = JsonObject()
        result["answer"] = answer
        result["probabilities"] = probabilities
        result["confidence"] = confidence
        result["calibrated"] = calibrated
        return result
    }

    private func Threshold(question JsonObject) float64? {
        if !question.ContainsKey("threshold") || Js.IsNull(question["threshold"]) {
            return nil
        }
        let t = Js.Num(question["threshold"])
        if t == nil || !Double.IsFinite(t) || !(t >= 0 && t <= 1) || Js.Bool(question["threshold"]) != nil {
            throw ContractError("threshold", "Threshold must be in [0,1]")
        }
        return t
    }

    private func StreamInt(question JsonObject, key string, fallback int32, low int32, high int32) int32 {
        if !question.ContainsKey(key) {
            return fallback
        }
        let raw = Js.Num(question[key])
        if raw == nil || raw != Math.Floor(raw) || raw < float64(low) || raw > float64(high) || Js.Bool(
            question[key]
        ) != nil {
            throw ContractError("stream_limit", "Invalid row cap or batch size")
        }
        return int32(raw)
    }

    // A shallow merge: `extra` keys override `base` keys.
    private func Merge(base JsonObject, extra JsonObject) JsonObject {
        let merged = Js.Clone(base) as JsonObject ?? JsonObject()
        for kv in extra {
            merged[kv.Key] = Js.Clone(kv.Value)
        }
        return merged
    }

    // Ids and labels as text: strings as is, other JSON values in canonical form.
    public func IdText(node JsonNode?) string {
        if let s = Js.Str(node) {
            return s
        }
        return CanonicalJson.Serialize(node)
    }
}
