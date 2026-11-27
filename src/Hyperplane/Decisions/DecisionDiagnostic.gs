package Hyperplane

// Immutable, path- and content-free diagnostic. Identifiers are SHA-256 digests when available.
public data class DecisionDiagnostic(
    Kind string,
    Status string,
    FamilyKey string? = nil,
    FamilyIdentity string? = nil,
    ScorerIdentity string? = nil
)
