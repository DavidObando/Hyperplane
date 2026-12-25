package Hyperplane

import System
import System.Threading

// A host-supplied frozen encoder. The model and its preprocessing must share a vector
// space with the option embeddings; a matching width alone is not sufficient.
public data class MediaInput(ContentType string, Content ReadOnlyMemory[byte])

public class MediaReader {
    public let Profile EmbedderProfile
    private let encode Func[MediaInput, CancellationToken, []float32]

    public init(profile EmbedderProfile, encoder Func[MediaInput, CancellationToken, []float32]) {
        if !Profiles.IsExperimental(profile.Id) {
            throw ContractError("media_profile", "Use an experimental profile for a joint media encoder")
        }
        let _ = VectorTag(profile.Id, profile.Revision, "media", profile.Dimensions)
        Profile = profile
        encode = encoder
    }

    public func Embed(input MediaInput, cancellationToken CancellationToken = default(CancellationToken))[]float32 {
        cancellationToken.ThrowIfCancellationRequested()
        let mime = input.ContentType
        if input.Content.IsEmpty || mime.EndsWith("/") ||
            !(
            mime.StartsWith("image/", StringComparison.OrdinalIgnoreCase) || mime.StartsWith(
                "audio/",
                StringComparison.OrdinalIgnoreCase
            )
        ) {
            throw ContractError("media_input", "Provide nonempty image or audio bytes with their media type")
        }
        let vector = encode(input, cancellationToken)
        cancellationToken.ThrowIfCancellationRequested()
        if vector.Length != Profile.Dimensions || !VectorMath.IsFinite(vector) || VectorMath.Norm(vector) <= 1e-12 {
            throw ContractError("reader_rows", "Invalid media embedding", 500)
        }
        return VectorMath.Normalize(vector)
    }

    public func Decide(
        service DecisionService,
        input MediaInput,
        questionRef string,
        threshold float64? = nil,
        cancellationToken CancellationToken = default(CancellationToken)
    ) VectorDecision {
        if service.Profile != Profile {
            throw ContractError("media_profile", "Media and decision profiles must match")
        }
        return service.DecideVector(Embed(input, cancellationToken), questionRef, threshold, cancellationToken)
    }
}
