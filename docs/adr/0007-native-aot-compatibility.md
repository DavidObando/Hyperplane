# ADR-0007: NativeAOT compatibility

- **Status**: Accepted
- **Date**: 2026-11-26
- **Phase**: Seed
- **Related**: `docs/DESIGN.md` §9, ADR-0001

## Context

Decision layers are often embedded in latency-sensitive services and CLIs where NativeAOT startup and size
matter. Cider already guarantees AOT compatibility for its core.

## Decision

`Hyperplane.NET` sets `IsAotCompatible`. It uses `System.Text.Json.Nodes` instead of reflection-based
serialization, no dynamic code generation and no native libraries. `test/Hyperplane.AotSmoke` (C#) runs the main
code paths under JIT and as a NativeAOT binary on Linux, Windows and macOS in CI, and the outputs must match.

## Consequences

- Trim and AOT analyzer warnings in the core are build issues.
- Reflection-based binding of request DTOs is not used.

## Alternatives considered

- **Source-generated System.Text.Json contracts.** Possible later; JSON nodes suit the dynamic request shapes of
  the Decisions API.
