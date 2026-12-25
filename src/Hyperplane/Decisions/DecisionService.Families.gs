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
}
