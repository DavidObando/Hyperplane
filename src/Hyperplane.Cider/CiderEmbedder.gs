package Hyperplane.Cider

import Cider
import Cider.Native
import Hyperplane
import System
import System.Globalization
import System.IO
import System.Runtime.CompilerServices
import System.Text
import System.Text.RegularExpressions
import System.Threading
import System.Threading.Tasks

// A Hyperplane reader over a Cider embedding backend (for example Cider.Native's in-process llama.cpp
// `LlamaEmbedder` over a GGUF model). Every batch is checked against the backend's provenance (model digest,
// pooling, dimensions), every row against the profile's dimensions, and rows are returned L2-normalized.
// Default profiles derive from model digest and pooling; packing opt-ins additionally bind runtime identity.
// Thread-safe when the backend is.
public class CiderEmbedder : IEmbedderWithInfo,
IEmbeddingInfoAvailability,
IReaderIdentity,
IReaderValidation,
IDisposable {
    private let backend IEmbeddingBackend
    private let options EmbeddingOptions
    private let profile EmbedderProfile
    private let provenance EmbeddingProvenance
    private let identity ReaderIdentity
    private let prefix string
    private let venn1 bool
    private let ownsBackend bool
    private let packingCapability bool?
    private let capacity EmbeddingCapacity?
    private let admissionGate object = Object()
    private var activeEmbeds int32 = 0
    private var capacityDrifted int32 = 0
    private var disposed int32 = 0
    private var nativeEvaluations int64 = 0L
    internal var FallbackTokenCounter((string, bool) -> int32)? = nil

    shared {
        // Every derived profile id starts with this prefix.
        public const ProfilePrefix string = "experimental:cider/"

        // The EmbeddingGemma "Classification" prompt template used by the venn-1 reader.
        public const Venn1PromptPrefix string = "task: classification | query: "

        // The text embedded once to discover provenance when none is supplied.
        public const ProbeText string = "hyperplane"

        // Loads a GGUF model (path or Ollama model name) in-process with Cider.Native's llama.cpp `LlamaEmbedder`
        // and wraps it; the returned embedder owns and disposes the native model. Requires the libllama runtime
        // (restore the matching Cider.Native.Runtime.<rid> package; see the adapter README).
        public func FromGguf(
            modelOrPath string,
            assertVenn1 bool = false,
            promptPrefix string? = nil,
            promptName string? = nil,
            profileId string? = nil,
            pooling EmbeddingPooling = EmbeddingPooling.Auto,
            nGpuLayers int32 = -1,
            nCtx uint32 = 2048U,
            modelsRoot string? = nil,
            truncateToContext bool = true
        ) CiderEmbedder {
            return FromGguf(
                modelOrPath,
                nil,
                1,
                assertVenn1,
                promptPrefix,
                promptName,
                profileId,
                pooling,
                nGpuLayers,
                nCtx,
                modelsRoot,
                truncateToContext
            )
        }

        public func FromGguf(
            modelOrPath string,
            maxSequencesPerBatch int32,
            assertVenn1 bool = false,
            promptPrefix string? = nil,
            promptName string? = nil,
            profileId string? = nil,
            pooling EmbeddingPooling = EmbeddingPooling.Auto,
            nGpuLayers int32 = -1,
            nCtx uint32 = 2048U,
            modelsRoot string? = nil,
            truncateToContext bool = true
        ) CiderEmbedder {
            return FromGguf(
                modelOrPath,
                nil,
                maxSequencesPerBatch,
                assertVenn1,
                promptPrefix,
                promptName,
                profileId,
                pooling,
                nGpuLayers,
                nCtx,
                modelsRoot,
                truncateToContext
            )
        }

        public func FromGguf(
            modelOrPath string,
            maxSequencesPerBatch int32,
            nBatch uint32,
            assertVenn1 bool = false,
            promptPrefix string? = nil,
            promptName string? = nil,
            profileId string? = nil,
            pooling EmbeddingPooling = EmbeddingPooling.Auto,
            nGpuLayers int32 = -1,
            nCtx uint32 = 2048U,
            modelsRoot string? = nil,
            truncateToContext bool = true
        ) CiderEmbedder {
            return FromGguf(
                modelOrPath,
                nil,
                maxSequencesPerBatch,
                nBatch,
                assertVenn1,
                promptPrefix,
                promptName,
                profileId,
                pooling,
                nGpuLayers,
                nCtx,
                modelsRoot,
                truncateToContext
            )
        }

        // When supplied, device controls placement (including GPU layers) instead of nGpuLayers.
        public func FromGguf(
            modelOrPath string,
            device LlamaDeviceOptions?,
            assertVenn1 bool = false,
            promptPrefix string? = nil,
            promptName string? = nil,
            profileId string? = nil,
            pooling EmbeddingPooling = EmbeddingPooling.Auto,
            nGpuLayers int32 = -1,
            nCtx uint32 = 2048U,
            modelsRoot string? = nil,
            truncateToContext bool = true
        ) CiderEmbedder {
            return FromGguf(
                modelOrPath,
                device,
                1,
                0U,
                assertVenn1,
                promptPrefix,
                promptName,
                profileId,
                pooling,
                nGpuLayers,
                nCtx,
                modelsRoot,
                truncateToContext
            )
        }

        public func FromGguf(
            modelOrPath string,
            device LlamaDeviceOptions?,
            maxSequencesPerBatch int32,
            assertVenn1 bool = false,
            promptPrefix string? = nil,
            promptName string? = nil,
            profileId string? = nil,
            pooling EmbeddingPooling = EmbeddingPooling.Auto,
            nGpuLayers int32 = -1,
            nCtx uint32 = 2048U,
            modelsRoot string? = nil,
            truncateToContext bool = true
        ) CiderEmbedder {
            return FromGguf(
                modelOrPath,
                device,
                maxSequencesPerBatch,
                0U,
                assertVenn1,
                promptPrefix,
                promptName,
                profileId,
                pooling,
                nGpuLayers,
                nCtx,
                modelsRoot,
                truncateToContext
            )
        }

        // Decouples the native aggregate packing token budget (`nBatch`) from per-input `nCtx` via Cider's
        // `LlamaEmbeddingCapacityOptions`. `nBatch == 0` preserves legacy allocation (`nCtx`); nonzero `nBatch`
        // requires `maxSequencesPerBatch > 1` and must be in `[nCtx, LlamaEmbeddingCapacityOptions.MaxTotalTokens]`.
        public func FromGguf(
            modelOrPath string,
            device LlamaDeviceOptions?,
            maxSequencesPerBatch int32,
            nBatch uint32,
            assertVenn1 bool = false,
            promptPrefix string? = nil,
            promptName string? = nil,
            profileId string? = nil,
            pooling EmbeddingPooling = EmbeddingPooling.Auto,
            nGpuLayers int32 = -1,
            nCtx uint32 = 2048U,
            modelsRoot string? = nil,
            truncateToContext bool = true
        ) CiderEmbedder {
            return FromGguf(
                modelOrPath,
                0,
                0,
                device,
                maxSequencesPerBatch,
                nBatch,
                assertVenn1,
                promptPrefix,
                promptName,
                profileId,
                pooling,
                nGpuLayers,
                nCtx,
                modelsRoot,
                truncateToContext
            )
        }

        // Sets the CPU thread counts; pass `threads` by name. 0 uses Cider's default, and `threadsBatch == 0` follows
        // `threads`. Both effective counts are part of the reader identity.
        // The lower priority keeps `FromGguf(path, 8)` bound to `maxSequencesPerBatch` in C#.
        @OverloadResolutionPriority(-1)
        public func FromGguf(
            modelOrPath string,
            threads int32,
            threadsBatch int32 = 0,
            device LlamaDeviceOptions? = nil,
            maxSequencesPerBatch int32 = 1,
            nBatch uint32 = 0U,
            assertVenn1 bool = false,
            promptPrefix string? = nil,
            promptName string? = nil,
            profileId string? = nil,
            pooling EmbeddingPooling = EmbeddingPooling.Auto,
            nGpuLayers int32 = -1,
            nCtx uint32 = 2048U,
            modelsRoot string? = nil,
            truncateToContext bool = true
        ) CiderEmbedder {
            let opts = EmbeddingOptions()
            opts.Pooling = pooling
            opts.TruncateToContext = truncateToContext
            opts.MaxSequencesPerBatch = maxSequencesPerBatch
            ValidatePacking(opts, assertVenn1)
            if maxSequencesPerBatch > 1 && nCtx == 0U {
                throw ArgumentOutOfRangeException("nCtx", "Packed native readers require a positive context/batch size")
            }
            if nBatch > 0U {
                if maxSequencesPerBatch <= 1 {
                    throw ArgumentException(
                        "An explicit nBatch token budget requires native packing (maxSequencesPerBatch > 1)",
                        "nBatch"
                    )
                }
                if nBatch < nCtx || nBatch > LlamaEmbeddingCapacityOptions.MaxTotalTokens {
                    throw ArgumentOutOfRangeException(
                        "nBatch",
                        "nBatch must be 0 (use nCtx) or between nCtx ($nCtx) and ${LlamaEmbeddingCapacityOptions.MaxTotalTokens}"
                    )
                }
            }
            var ownedLlama LlamaEmbedder? = nil
            try {
                let llama = if nBatch > 0U {
                    let capOptions = LlamaEmbeddingCapacityOptions()
                    capOptions.TotalTokens = nBatch
                    LlamaEmbedder(
                        modelOrPath,
                        capOptions,
                        nGpuLayers: nGpuLayers,
                        nCtx: nCtx,
                        nBatch: nCtx,
                        modelsRoot: modelsRoot,
                        device: device,
                        threads: threads,
                        threadsBatch: threadsBatch
                    )
                } else {
                    LlamaEmbedder(
                        modelOrPath,
                        nGpuLayers: nGpuLayers,
                        nCtx: nCtx,
                        nBatch: nCtx,
                        modelsRoot: modelsRoot,
                        device: device,
                        threads: threads,
                        threadsBatch: threadsBatch
                    )
                }
                ownedLlama = llama
                let effectiveBatch = if nBatch > 0U {
                    int32(Math.Min(nBatch, uint32(Int32.MaxValue)))
                } else if nCtx > 0U {
                    int32(Math.Min(nCtx, uint32(Int32.MaxValue)))
                } else {
                    nil
                }
                ownedLlama = nil
                return CiderEmbedder(
                    llama,
                    nil,
                    assertVenn1,
                    promptPrefix,
                    promptName,
                    profileId,
                    opts,
                    true,
                    effectiveBatch
                )
            } catch {
                if let l = ownedLlama {
                    l.Dispose()
                }
                rethrow
            }
        }

        // Derives the honest experimental profile for vectors with this provenance: id
        // `experimental:cider/<digest>/<pooling>` (or `profileId`, which must start with `experimental:`),
        // reader = `cider/<digest>`, revision = the first 40 hex digits of the model's SHA-256 digest (or of the
        // SHA-256 of a non-hex digest), and the given prompt name.
        public func DeriveProfile(
            provenance EmbeddingProvenance,
            prompt string = "none",
            profileId string? = nil
        ) EmbedderProfile {
            if provenance.Dimensions < 1 || provenance.Dimensions > 16384 {
                throw ArgumentException(
                    "The backend reported invalid embedding dimensions (${provenance.Dimensions})",
                    "provenance"
                )
            }
            let digest = Digest(provenance.ModelHash)
            if digest.Length == 0 {
                throw ArgumentException(
                    "The backend reported no model digest; an experimental profile needs an immutable revision",
                    "provenance"
                )
            }
            let revision = if Regex.IsMatch(digest, "^[0-9a-f]{40,}$") {
                digest.Substring(0, 40)
            } else {
                Hashing.Sha256Hex(digest).Substring(0, 40)
            }
            let id = profileId ?? DefaultProfileId(provenance)
            if !id.StartsWith("experimental:") || id.Length < 14 || id.Length > 128 {
                throw ArgumentException(
                    "Profile id '$id' must start with 'experimental:' and be 14-128 characters",
                    "profileId"
                )
            }
            let reader = "cider/" + digest
            return EmbedderProfile(id, reader, revision, provenance.Dimensions, prompt)
        }

        // `experimental:cider/<digest>/<pooling>`, truncated to the 128-character profile limit.
        public func DefaultProfileId(provenance EmbeddingProvenance) string {
            let pooling = "/" + EmbeddingMath.FormatPoolingWireName(provenance.Pooling)
            var slug = Slug(Digest(provenance.ModelHash))
            let room = 128 - ProfilePrefix.Length - pooling.Length
            if slug.Length > room {
                slug = slug.Substring(0, room).TrimEnd('-', '.')
            }
            return ProfilePrefix + slug + pooling
        }

        private func Probe(backend IEmbeddingBackend, options EmbeddingOptions, prefix string) EmbeddingBatchResult {
            let count = if backend is LlamaEmbedder && options.MaxSequencesPerBatch > 1 {
                options.MaxSequencesPerBatch
            } else {
                1
            }
            let inputs = [count]string
            let probe = prefix + ProbeText
            for i in 0 ... count {
                inputs[i] = probe
            }
            return backend.Embed(inputs, options.Clone())
        }

        private func FormatCapacity(cap EmbeddingCapacity) string {
            let inv = CultureInfo.InvariantCulture
            let status = cap.ExpansionStatus ?? ""
            let arch = cap.ModelArchitecture ?? ""
            return "/capacity=" + cap.RequestedInputTokens.ToString(inv) + "/" + cap.RequestedTotalTokens.ToString(
                inv
            ) +
                "/" +
                cap.PerInputTokens.ToString(inv) + "/" + cap.NativeContextTokens.ToString(inv) +
                "/" +
                cap.NativeBatchTokens.ToString(inv) + "/" + cap.NativeMicroBatchTokens.ToString(inv) +
                "/" +
                cap.PackedTokenBudget.ToString(inv) + "/" + cap.SequenceCapacity.ToString(inv) +
                "/" +
                (
                if cap.SupportsMultiSequence {
                    "true"
                } else {
                    "false"
                }
            ) +
                "/" +
                status.Length.ToString(inv) + ":" + status + "/" + arch.Length.ToString(inv) + ":" + arch
        }

        private func ValidatePacking(options EmbeddingOptions, assertVenn1 bool) {
            if options.MaxSequencesPerBatch < 1 ||
                options.MaxSequencesPerBatch > EmbeddingOptions.MaxSequencesPerBatchLimit {
                throw ArgumentOutOfRangeException("maxSequencesPerBatch", "Must be between 1 and 64")
            }
            if assertVenn1 && options.MaxSequencesPerBatch > 1 {
                throw ArgumentException("Native packing requires an experimental profile, not assertVenn1")
            }
        }

        private func Digest(value string) string {
            if String.IsNullOrWhiteSpace(value) {
                return ""
            }
            let raw = value.Trim()
            if let digest = Sha256Digest(raw) {
                return digest
            }
            return Hashing.Sha256Hex(raw)
        }

        private func Sha256Digest(value string) string? {
            let lower = value.Trim().ToLowerInvariant()
            if Regex.IsMatch(lower, "^[0-9a-f]{64}$") {
                return lower
            }
            if Regex.IsMatch(lower, "^sha256:[0-9a-f]{64}$") {
                return lower.Substring(7)
            }
            return nil
        }

        private func SameDigest(left string, right string) bool {
            if String.IsNullOrWhiteSpace(left) || String.IsNullOrWhiteSpace(right) {
                return false
            }
            let a = Sha256Digest(left)
            let b = Sha256Digest(right)
            if a != nil || b != nil {
                return a != nil && b != nil && a == b
            }
            return String.Equals(left.Trim(), right.Trim(), StringComparison.Ordinal)
        }

        private func Slug(modelId string) string {
            var name = modelId.Trim()
            if name.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || name.Contains('/') || name.Contains('\\') {
                let file = Path.GetFileName(name.Replace('\\', '/'))
                name = if file.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) {
                    file.Substring(0, file.Length - 5)
                } else {
                    file
                }
            }
            let sb = StringBuilder()
            var dash = false
            for c in name.ToLowerInvariant() {
                if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' {
                    sb.Append(c)
                    dash = false
                } else if !dash && sb.Length > 0 {
                    sb.Append('-')
                    dash = true
                }
            }
            let slug = sb.ToString().Trim('-', '.')
            return if Regex.IsMatch(slug, "[a-z0-9]") {
                slug
            } else {
                "model"
            }
        }
    }

    // Wraps `backend`. When `provenance` is nil the backend embeds `ProbeText` once to discover it.
    //
    // `assertVenn1` (default false) declares that these vectors ARE venn-1 vectors (profile `venn-1`,
    // google/embeddinggemma-2 at the pinned revision, 768 dimensions, Classification prompt), so they can be scored
    // by the published venn-1 head and mixed with venn-1 vectors from other readers. Only opt in deliberately:
    // GGUF / llama.cpp embeddings (quantization, kernels, tokenizer and pooling differences) are NOT bit-identical
    // to the PyTorch sentence-transformers reader that defines venn-1, so decisions can drift near thresholds.
    // With `assertVenn1` the prompt prefix defaults to `Venn1PromptPrefix`.
    //
    // `promptPrefix` is prepended to every text (default empty); `promptName` names it in the profile (default
    // "none" when there is no prefix, otherwise the prefix itself). `profileId` overrides the derived experimental
    // id. `options` are cloned; normalization is always requested. `ownsBackend` disposes the backend with this.
    public convenience init(
        backend IEmbeddingBackend,
        provenance EmbeddingProvenance? = nil,
        assertVenn1 bool = false,
        promptPrefix string? = nil,
        promptName string? = nil,
        profileId string? = nil,
        options EmbeddingOptions? = nil,
        ownsBackend bool = false
    ) {
        init(backend, provenance, assertVenn1, promptPrefix, promptName, profileId, options, ownsBackend, nil)
    }

    public convenience init(
        backend IEmbeddingBackend,
        provenance EmbeddingProvenance?,
        assertVenn1 bool,
        promptPrefix string?,
        promptName string?,
        profileId string?,
        options EmbeddingOptions?,
        ownsBackend bool,
        nativeBatchSize int32?
    ) {
        init(
            backend,
            provenance,
            assertVenn1,
            promptPrefix,
            promptName,
            profileId,
            options,
            ownsBackend,
            nativeBatchSize,
            nil
        )
    }

    public init(
        backend IEmbeddingBackend,
        provenance EmbeddingProvenance?,
        assertVenn1 bool,
        promptPrefix string?,
        promptName string?,
        profileId string?,
        options EmbeddingOptions?,
        ownsBackend bool,
        nativeBatchSize int32?,
        suppliedCapacity EmbeddingCapacity?
    ) {
        this.backend = backend
        this.ownsBackend = ownsBackend
        try {
            venn1 = assertVenn1
            let opts = options?.Clone() ?? EmbeddingOptions()
            ValidatePacking(opts, assertVenn1)
            opts.Normalize = true
            this.options = opts
            let p = promptPrefix ??
                (
                if assertVenn1 {
                    Venn1PromptPrefix
                } else {
                    ""
                }
            )
            prefix = p
            if nativeBatchSize != nil && (!(backend is LlamaEmbedder) || nativeBatchSize <= 0) {
                throw ArgumentException(
                    "nativeBatchSize must be positive and requires a LlamaEmbedder",
                    "nativeBatchSize"
                )
            }
            if opts.MaxSequencesPerBatch > 1 && backend is LlamaEmbedder && nativeBatchSize == nil {
                throw ArgumentException(
                    "Packed native readers require nativeBatchSize; use FromGguf with a positive nCtx or the explicit constructor",
                    "nativeBatchSize"
                )
            }
            let probedResult = if provenance == nil || backend is LlamaEmbedder {
                Probe(backend, opts, p)
            } else {
                nil
            }
            let probed = probedResult?.Provenance
            let asserted = provenance ?? probed!!
            if let actual = probed, let supplied = provenance {
                if !SameDigest(actual.ModelHash, supplied.ModelHash) ||
                    actual.Pooling != supplied.Pooling ||
                    actual.Dimensions != supplied.Dimensions {
                    throw ArgumentException("Supplied provenance does not match the backend", "provenance")
                }
            }
            let prov = probed ?? asserted
            if prov.Pooling == EmbeddingPooling.Auto {
                throw ArgumentException(
                    "Provenance must report a resolved pooling mode; omit it to probe the backend",
                    "provenance"
                )
            }
            if String.IsNullOrWhiteSpace(prov.ModelHash) {
                throw ArgumentException(
                    "Provenance must identify immutable model weights with a nonempty digest",
                    "provenance"
                )
            }
            this.provenance = prov
            var backendName string? = nil
            var deviceName string? = nil
            var context int32? = nil
            var capability bool? = nil
            var resolvedCapacity EmbeddingCapacity? = probedResult?.Capacity ?? suppliedCapacity
            if let llama = backend as LlamaEmbedder {
                capability = llama.SupportsMultiSequenceEvaluation
                let placement = llama.Placement
                if llama.Threads > 0 && llama.ThreadsBatch > 0 {
                    backendName = NativeRuntimeFingerprint.Capture(placement)
                }
                // Always keep per-input context distinct from aggregate native context storage.
                context = llama.ContextWindowTokens
                resolvedCapacity = llama.Capacity
                if let supplied = suppliedCapacity && supplied != resolvedCapacity {
                    throw ArgumentException("Supplied capacity does not match the backend", "suppliedCapacity")
                }
                if !placement.LlamaChoosesDevices && !placement.UsesGpu {
                    deviceName = "cpu"
                } else if placement.Devices.Length > 0 {
                    let devices = StringBuilder()
                    for device in placement.Devices {
                        let label = device.BackendName + "/" + device.Name + "/" + device.Description
                        devices.Append(label.Length.ToString(CultureInfo.InvariantCulture)).Append(":").Append(label)
                    }
                    deviceName = devices.ToString() + "/layers=" + llama.NGpuLayers.ToString(
                        CultureInfo.InvariantCulture
                    )
                }
            }
            if let actual = probedResult?.Capacity, let supplied = suppliedCapacity {
                if actual != supplied {
                    throw ArgumentException("Supplied capacity does not match the backend", "suppliedCapacity")
                }
            }
            capacity = resolvedCapacity
            packingCapability = capability
            var packing = if opts.MaxSequencesPerBatch > 1 {
                "/packing=" + opts.MaxSequencesPerBatch.ToString(CultureInfo.InvariantCulture) +
                    "/capability=" +
                    (capability?.ToString() ?? "unknown")
            } else {
                ""
            }
            if let cap = resolvedCapacity {
                if assertVenn1 && cap.RequestedTotalTokens > 0 {
                    throw ArgumentException(
                        "Expanded native capacity requires an experimental profile, not assertVenn1"
                    )
                }
                if opts.MaxSequencesPerBatch > 1 || cap.RequestedTotalTokens > 0 {
                    packing += FormatCapacity(cap)
                }
            }
            var backendConfiguration string? = nil
            if let loaded = backend as LlamaEmbedder, let cap = resolvedCapacity {
                let inv = CultureInfo.InvariantCulture
                let configuration = if packing.Length > 0 {
                    packing.Substring(1)
                } else {
                    "packing=1" + FormatCapacity(cap)
                }
                backendConfiguration = configuration + "/threads=" + loaded.Threads.ToString(inv) +
                    "/" +
                    loaded.ThreadsBatch.ToString(inv)
            } else if packing.Length > 0 && backend is LlamaEmbedder {
                backendConfiguration = packing.Substring(1)
            } else if packing.Length > 0 {
                backendName = "cider-backend" + packing
            }
            let resolvedBatchSize = if let cap = resolvedCapacity &&
                cap.RequestedTotalTokens > 0 &&
                cap.PackedTokenBudget > 0 {
                cap.PackedTokenBudget
            } else {
                nativeBatchSize
            }
            identity = ReaderIdentity(
                Digest(prov.ModelHash),
                EmbeddingMath.FormatPoolingWireName(prov.Pooling),
                prov.Dimensions,
                backendName,
                deviceName,
                context,
                resolvedBatchSize,
                if opts.TruncateToContext {
                    "truncate"
                } else {
                    "reject"
                },
                p,
                opts.AddSpecialTokens,
                backendConfiguration
            )
            if assertVenn1 {
                if p != Venn1PromptPrefix || (promptName != nil && promptName != "Classification") {
                    throw ArgumentException(
                        "assertVenn1 requires the Classification prompt name and exact Venn1PromptPrefix",
                        "assertVenn1"
                    )
                }
                if profileId != nil {
                    throw ArgumentException("profileId cannot be combined with assertVenn1", "profileId")
                }
                if prov.Dimensions != Venn1.Dimensions {
                    throw ArgumentException(
                        "venn-1 vectors have ${Venn1.Dimensions} dimensions but the backend produces ${prov.Dimensions}",
                        "assertVenn1"
                    )
                }
                profile = Venn1.Profile
            } else {
                let name = promptName ??
                    (
                    if p.Length == 0 {
                        "none"
                    } else {
                        p
                    }
                )
                let derived = DeriveProfile(prov, name, profileId)
                profile = if packing.Length > 0 {
                    // Bind both family compatibility and legacy profile-only cache keys, even with a custom id.
                    let configuration = Js.Write(identity.ToJson())
                    let revision = Hashing.Sha256Hex(derived.Revision + configuration).Substring(0, 40)
                    EmbedderProfile(
                        "experimental:cider/packed/" + Hashing.Sha256Hex(derived.Id + configuration),
                        derived.Reader + "/packed-" + revision,
                        revision,
                        derived.Dimensions,
                        derived.Prompt
                    )
                } else {
                    derived
                }
            }
        } catch {
            Dispose()
            rethrow
        }
    }

    public prop Profile EmbedderProfile -> profile

    public prop ReaderIdentity ReaderIdentity? -> identity

    // The Cider provenance every batch must match.
    public prop Provenance EmbeddingProvenance -> provenance

    // Reported native/backend embedding capacity (per-input context and aggregate packing budget), when available.
    public prop Capacity EmbeddingCapacity? -> capacity

    public prop Backend IEmbeddingBackend -> backend
    // Cumulative evaluations reported by the backend; zero also means unavailable.
    public prop NativeEvaluations int64 -> Interlocked.Read(in nativeEvaluations)
    public prop MayProvideEmbeddingInfo bool -> true

    public prop PromptPrefix string -> prefix

    // True when the venn-1 profile was asserted with `assertVenn1`.
    public prop AssertsVenn1 bool -> venn1

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        ValidateReader()
        cancellationToken.ThrowIfCancellationRequested()
        if texts.Length == 0 {
            return [0][]float32
        }
        let result = InvokeEmbed(Inputs(texts), cancellationToken)
        cancellationToken.ThrowIfCancellationRequested()
        return Finish(texts.Length, result)
    }

    public async func EmbedAsync(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[][]float32 {
        ValidateReader()
        cancellationToken.ThrowIfCancellationRequested()
        if texts.Length == 0 {
            return [0][]float32
        }
        let result = await InvokeEmbedAsync(Inputs(texts), cancellationToken).ConfigureAwait(false)
        cancellationToken.ThrowIfCancellationRequested()
        return Finish(texts.Length, result)
    }

    public func EmbedWithInfo(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        ValidateReader()
        cancellationToken.ThrowIfCancellationRequested()
        if texts.Length == 0 {
            return [0]EmbeddingRow
        }
        let inputs = Inputs(texts)
        let result = InvokeEmbed(inputs, cancellationToken)
        cancellationToken.ThrowIfCancellationRequested()
        let vectors = Finish(texts.Length, result)
        if let rows = RowsWithInfo(vectors, result) {
            return rows
        }
        let counter = ResolveTokenCounter()
        guard let countFn = counter else {
            return EmbeddingInformation.Wrap(vectors)
        }
        let counts = CountInputTokens(countFn, inputs, cancellationToken)
        if let reused = TryReuseBatchWithCounts(vectors, counts, result.PromptTokens) {
            return reused
        }
        let rows = [texts.Length]EmbeddingRow
        for i in 0 ... texts.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let count = counts[i]
            let rowResult = InvokeEmbed([]string{inputs[i]}, cancellationToken)
            cancellationToken.ThrowIfCancellationRequested()
            let vector = Finish(1, rowResult)[0]
            if rowResult.PromptTokens < 0 || rowResult.PromptTokens > count {
                throw ContractError("reader_tokens", "The Cider backend returned inconsistent token accounting", 500)
            }
            rows[i] = EmbeddingRow(vector, EmbeddingInfo(count, rowResult.PromptTokens < count))
        }
        return rows
    }

    public async func EmbedWithInfoAsync(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        ValidateReader()
        cancellationToken.ThrowIfCancellationRequested()
        if texts.Length == 0 {
            return [0]EmbeddingRow
        }
        let inputs = Inputs(texts)
        let result = await InvokeEmbedAsync(inputs, cancellationToken).ConfigureAwait(false)
        cancellationToken.ThrowIfCancellationRequested()
        let vectors = Finish(texts.Length, result)
        if let rows = RowsWithInfo(vectors, result) {
            return rows
        }
        let counter = ResolveTokenCounter()
        guard let countFn = counter else {
            return EmbeddingInformation.Wrap(vectors)
        }
        let counts = CountInputTokens(countFn, inputs, cancellationToken)
        if let reused = TryReuseBatchWithCounts(vectors, counts, result.PromptTokens) {
            return reused
        }
        let rows = [texts.Length]EmbeddingRow
        for i in 0 ... texts.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let count = counts[i]
            let rowResult = await InvokeEmbedAsync([]string{inputs[i]}, cancellationToken).ConfigureAwait(false)
            cancellationToken.ThrowIfCancellationRequested()
            let vector = Finish(1, rowResult)[0]
            if rowResult.PromptTokens < 0 || rowResult.PromptTokens > count {
                throw ContractError("reader_tokens", "The Cider backend returned inconsistent token accounting", 500)
            }
            rows[i] = EmbeddingRow(vector, EmbeddingInfo(count, rowResult.PromptTokens < count))
        }
        return rows
    }

    private func ResolveTokenCounter()((string, bool) -> int32)? {
        if let llama = backend as LlamaEmbedder {
            return (text, addSpecial) -> llama.CountTokens(text, addSpecial, false)
        }
        return FallbackTokenCounter
    }

    private func CountInputTokens(
        countTokens(string, bool) -> int32,
        inputs[]string,
        cancellationToken CancellationToken
    )[]int32 {
        let counts = [inputs.Length]int32
        for i in 0 ... inputs.Length {
            cancellationToken.ThrowIfCancellationRequested()
            counts[i] = countTokens(inputs[i], options.AddSpecialTokens)
            cancellationToken.ThrowIfCancellationRequested()
        }
        return counts
    }

    internal func TryReuseBatchWithCounts(vectors[][]float32, counts[]int32, promptTokens int32)[]?EmbeddingRow {
        if counts.Length != vectors.Length || promptTokens < 0 {
            throw ContractError("reader_tokens", "The Cider backend returned inconsistent token accounting", 500)
        }
        var totalCount = 0L
        for count in counts {
            if count < 0 {
                throw ContractError("reader_tokens", "The Cider backend returned inconsistent token accounting", 500)
            }
            totalCount += int64(count)
        }
        if int64(promptTokens) > totalCount {
            throw ContractError("reader_tokens", "The Cider backend returned inconsistent token accounting", 500)
        }
        if vectors.Length == 1 {
            return []EmbeddingRow{EmbeddingRow(vectors[0], EmbeddingInfo(counts[0], promptTokens < counts[0]))}
        }
        if int64(promptTokens) == totalCount {
            let rows = [vectors.Length]EmbeddingRow
            for i in 0 ... vectors.Length {
                rows[i] = EmbeddingRow(vectors[i], EmbeddingInfo(counts[i], false))
            }
            return rows
        }
        return nil
    }

    private func InvokeEmbed(inputs[]string, cancellationToken CancellationToken) EmbeddingBatchResult {
        lock admissionGate {
            activeEmbeds += 1
        }
        try {
            return backend.Embed(inputs, options.Clone(), cancellationToken)
        } catch (e StateTooLargeException) {
            throw ContractError("reader_context", "Text exceeds the reader context; enable truncation or shorten it")
        } finally {
            lock admissionGate {
                activeEmbeds -= 1
            }
        }
    }

    private async func InvokeEmbedAsync(inputs[]string, cancellationToken CancellationToken) EmbeddingBatchResult {
        lock admissionGate {
            activeEmbeds += 1
        }
        try {
            return await backend.EmbedAsync(inputs, options.Clone(), cancellationToken).ConfigureAwait(false)
        } catch (e StateTooLargeException) {
            throw ContractError("reader_context", "Text exceeds the reader context; enable truncation or shorten it")
        } finally {
            lock admissionGate {
                activeEmbeds -= 1
            }
        }
    }

    public func Dispose() {
        if Interlocked.Exchange(ref disposed, 1) == 0 && ownsBackend {
            if let d = backend as IDisposable {
                d.Dispose()
            }
        }
    }

    private func RowsWithInfo(vectors[][]float32, result EmbeddingBatchResult)[]?EmbeddingRow {
        guard let tokens = result.RowTokens else {
            return nil
        }
        if tokens.Length != vectors.Length {
            throw ContractError("reader_tokens", "The Cider backend returned misaligned row token accounting", 500)
        }
        let rows = [vectors.Length]EmbeddingRow
        var effective int64 = 0L
        for i in 0 ... rows.Length {
            let info = tokens[i]
            if info == nil ||
                info.OriginalTokens < 0 ||
                info.EffectiveTokens < 0 ||
                info.EffectiveTokens > info.OriginalTokens {
                throw ContractError("reader_tokens", "The Cider backend returned inconsistent token accounting", 500)
            }
            effective += int64(info.EffectiveTokens)
            rows[i] = EmbeddingRow(vectors[i], EmbeddingInfo(info.OriginalTokens, info.Truncated))
        }
        if effective != int64(result.PromptTokens) {
            throw ContractError(
                "reader_tokens",
                "The Cider backend returned inconsistent aggregate token accounting",
                500
            )
        }
        return rows
    }

    private func Inputs(texts[]string)[]string {
        if prefix.Length == 0 {
            return texts
        }
        let inputs = [texts.Length]string
        for i in 0 ... texts.Length {
            inputs[i] = prefix + texts[i]
        }
        return inputs
    }

    public func ValidateReader() {
        EnsureNotDisposed()
        if Volatile.Read(in capacityDrifted) != 0 {
            throw ContractError(
                "reader_provenance",
                "The reader capacity changed after initialization; recreate the reader before using its vectors",
                500
            )
        }
        if let llama = backend as LlamaEmbedder && options.MaxSequencesPerBatch > 1 {
            if llama.SupportsMultiSequenceEvaluation != packingCapability {
                throw ContractError(
                    "reader_provenance",
                    "Native packing capability changed; recreate the reader before using its vectors",
                    500
                )
            }
        }
        if let llama = backend as LlamaEmbedder, let context = identity.Context {
            if llama.ContextWindowTokens != context {
                throw ContractError("reader_provenance", "The reader context changed after initialization", 500)
            }
        }
        // Coordinate idle live-capacity checks with embedding admission under admissionGate so no worker
        // can start native evaluation between the idle check and llama.Capacity, and so Submit never
        // blocks on Cider's embed semaphore during an active evaluation; Finish validates result.Capacity.
        if let llama = backend as LlamaEmbedder, let expected = capacity {
            var checkedLive = false
            var liveCapacity EmbeddingCapacity? = nil
            lock admissionGate {
                if activeEmbeds == 0 {
                    liveCapacity = llama.Capacity
                    checkedLive = true
                }
            }
            if checkedLive && liveCapacity != expected {
                Volatile.Write(ref capacityDrifted, 1)
                throw ContractError(
                    "reader_provenance",
                    "The reader capacity changed after initialization; recreate the reader before using its vectors",
                    500
                )
            }
        }
    }

    private func Finish(count int32, result EmbeddingBatchResult)[][]float32 {
        if result.NativeEvaluations > 0 {
            Interlocked.Add(ref nativeEvaluations, int64(result.NativeEvaluations))
        }
        ValidateReader()
        if let expected = capacity {
            if result.Capacity != expected {
                Volatile.Write(ref capacityDrifted, 1)
                throw ContractError(
                    "reader_provenance",
                    "The Cider backend's capacity changed; the reader is not pinned",
                    500
                )
            }
        } else if let actual = result.Capacity {
            if options.MaxSequencesPerBatch > 1 || actual.RequestedTotalTokens > 0 {
                Volatile.Write(ref capacityDrifted, 1)
                throw ContractError(
                    "reader_provenance",
                    "The Cider backend reported capacity that was not bound at initialization; omit provenance to probe or supply capacity",
                    500
                )
            }
        }
        let got = result.Provenance
        if !SameDigest(got.ModelHash, provenance.ModelHash) ||
            got.Pooling != provenance.Pooling ||
            got.Dimensions != provenance.Dimensions {
            throw ContractError(
                "reader_provenance",
                "The Cider backend's provenance changed (model, pooling or dimensions); the reader is not pinned",
                500
            )
        }
        if result.Embeddings.Length != count {
            throw ContractError(
                "reader_rows",
                "The Cider backend returned ${result.Embeddings.Length} vectors for $count texts",
                500
            )
        }
        let rows = [count][]float32
        for i in 0 ... count {
            let row = result.Embeddings[i]
            if row.Length != profile.Dimensions {
                throw ContractError(
                    "reader_dimensions",
                    "The Cider backend returned a ${row.Length}-dimensional vector; the profile expects ${profile.Dimensions}",
                    500
                )
            }
            if !VectorMath.IsFinite(row) {
                throw ContractError("non_finite_vector", "The Cider backend returned a non-finite vector", 500)
            }
            if VectorMath.Norm(row) <= 1e-12 {
                throw ContractError("zero_vector", "The Cider backend returned a zero vector", 500)
            }
            rows[i] = VectorMath.Normalize(row)
        }
        return rows
    }

    private func EnsureNotDisposed() {
        if Volatile.Read(in disposed) != 0 {
            throw ObjectDisposedException("CiderEmbedder")
        }
    }
}
