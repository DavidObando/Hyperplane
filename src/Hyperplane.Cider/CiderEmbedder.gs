package Hyperplane.Cider

import Cider
import Cider.Native
import Hyperplane
import System
import System.Globalization
import System.IO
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
    private var disposed int32 = 0
    private var nativeEvaluations int64 = 0L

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
            let opts = EmbeddingOptions()
            opts.Pooling = pooling
            opts.TruncateToContext = truncateToContext
            opts.MaxSequencesPerBatch = maxSequencesPerBatch
            ValidatePacking(opts, assertVenn1)
            if maxSequencesPerBatch > 1 && nCtx == 0U {
                throw ArgumentOutOfRangeException("nCtx", "Packed native readers require a positive context/batch size")
            }
            let llama = LlamaEmbedder(
                modelOrPath,
                nGpuLayers: nGpuLayers,
                nCtx: nCtx,
                nBatch: nCtx,
                modelsRoot: modelsRoot,
                device: device
            )
            return CiderEmbedder(
                llama,
                nil,
                assertVenn1,
                promptPrefix,
                promptName,
                profileId,
                opts,
                true,
                if nCtx > 0U {
                    int32(Math.Min(nCtx, uint32(Int32.MaxValue)))
                } else {
                    nil
                }
            )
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

        private func Probe(backend IEmbeddingBackend, options EmbeddingOptions, prefix string) EmbeddingProvenance {
            return backend.Embed([]string{prefix + ProbeText}, options.Clone()).Provenance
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

    public init(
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
            let probed = if provenance == nil || backend is LlamaEmbedder {
                Probe(backend, opts, p)
            } else {
                nil
            }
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
            if let llama = backend as LlamaEmbedder {
                capability = llama.SupportsMultiSequenceEvaluation
                let placement = llama.Placement
                context = llama.ContextWindowTokens
                if !placement.UsesGpu {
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
            packingCapability = capability
            let packing = if opts.MaxSequencesPerBatch > 1 {
                "/packing=" + opts.MaxSequencesPerBatch.ToString(CultureInfo.InvariantCulture) +
                    "/capability=" +
                    (capability?.ToString() ?? "unknown")
            } else {
                ""
            }
            let backendConfiguration = if backend is LlamaEmbedder && packing.Length > 0 {
                packing.Substring(1)
            } else {
                nil
            }
            if packing.Length > 0 {
                if backendName != nil {
                    backendName += packing
                } else if !(backend is LlamaEmbedder) {
                    backendName = "cider-backend" + packing
                }
            }
            identity = ReaderIdentity(
                Digest(prov.ModelHash),
                EmbeddingMath.FormatPoolingWireName(prov.Pooling),
                prov.Dimensions,
                backendName,
                deviceName,
                context,
                nativeBatchSize,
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
        var result EmbeddingBatchResult
        try {
            result = backend.Embed(Inputs(texts), options.Clone(), cancellationToken)
        } catch (e StateTooLargeException) {
            throw ContractError("reader_context", "Text exceeds the reader context; enable truncation or shorten it")
        }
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
        var result EmbeddingBatchResult
        try {
            result = await backend.EmbedAsync(Inputs(texts), options.Clone(), cancellationToken).ConfigureAwait(false)
        } catch (e StateTooLargeException) {
            throw ContractError("reader_context", "Text exceeds the reader context; enable truncation or shorten it")
        }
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
        var result EmbeddingBatchResult
        try {
            result = backend.Embed(inputs, options.Clone(), cancellationToken)
        } catch (e StateTooLargeException) {
            throw ContractError("reader_context", "Text exceeds the reader context; enable truncation or shorten it")
        }
        cancellationToken.ThrowIfCancellationRequested()
        let vectors = Finish(texts.Length, result)
        if let rows = RowsWithInfo(vectors, result) {
            return rows
        }
        guard let llama = backend as LlamaEmbedder else {
            return EmbeddingInformation.Wrap(vectors)
        }
        let rows = [texts.Length]EmbeddingRow
        for i in 0 ... texts.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let count = llama.CountTokens(inputs[i], options.AddSpecialTokens, false)
            cancellationToken.ThrowIfCancellationRequested()
            var result EmbeddingBatchResult
            try {
                result = backend.Embed([]string{inputs[i]}, options.Clone(), cancellationToken)
            } catch (e StateTooLargeException) {
                throw ContractError(
                    "reader_context",
                    "Text exceeds the reader context; enable truncation or shorten it"
                )
            }
            cancellationToken.ThrowIfCancellationRequested()
            let vector = Finish(1, result)[0]
            if result.PromptTokens < 0 || result.PromptTokens > count {
                throw ContractError("reader_tokens", "The Cider backend returned inconsistent token accounting", 500)
            }
            rows[i] = EmbeddingRow(vector, EmbeddingInfo(count, result.PromptTokens < count))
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
        var result EmbeddingBatchResult
        try {
            result = await backend.EmbedAsync(inputs, options.Clone(), cancellationToken).ConfigureAwait(false)
        } catch (e StateTooLargeException) {
            throw ContractError("reader_context", "Text exceeds the reader context; enable truncation or shorten it")
        }
        cancellationToken.ThrowIfCancellationRequested()
        let vectors = Finish(texts.Length, result)
        if let rows = RowsWithInfo(vectors, result) {
            return rows
        }
        guard let llama = backend as LlamaEmbedder else {
            return EmbeddingInformation.Wrap(vectors)
        }
        let rows = [texts.Length]EmbeddingRow
        for i in 0 ... texts.Length {
            cancellationToken.ThrowIfCancellationRequested()
            let count = llama.CountTokens(inputs[i], options.AddSpecialTokens, false)
            cancellationToken.ThrowIfCancellationRequested()
            var result EmbeddingBatchResult
            try {
                result = await backend.EmbedAsync([]string{inputs[i]}, options.Clone(), cancellationToken)
                    .ConfigureAwait(false)
            } catch (e StateTooLargeException) {
                throw ContractError(
                    "reader_context",
                    "Text exceeds the reader context; enable truncation or shorten it"
                )
            }
            cancellationToken.ThrowIfCancellationRequested()
            let vector = Finish(1, result)[0]
            if result.PromptTokens < 0 || result.PromptTokens > count {
                throw ContractError("reader_tokens", "The Cider backend returned inconsistent token accounting", 500)
            }
            rows[i] = EmbeddingRow(vector, EmbeddingInfo(count, result.PromptTokens < count))
        }
        return rows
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
    }

    private func Finish(count int32, result EmbeddingBatchResult)[][]float32 {
        if result.NativeEvaluations > 0 {
            Interlocked.Add(ref nativeEvaluations, int64(result.NativeEvaluations))
        }
        ValidateReader()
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
