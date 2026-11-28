package Hyperplane

import System
import System.Text.Json.Nodes

// Actual reader configuration, distinct from the profile the caller asserts.
public data class ReaderIdentity(
    ModelDigest string,
    Pooling string,
    Dimensions int32,
    Backend string?,
    Device string?,
    Context int32?,
    BatchSize int32?,
    Truncation string,
    PromptPrefix string,
    AddSpecialTokens bool,
    BackendConfiguration string?
) {
    public convenience init(
        ModelDigest string,
        Pooling string,
        Dimensions int32,
        Backend string?,
        Device string?,
        Context int32?,
        BatchSize int32?,
        Truncation string,
        PromptPrefix string,
        AddSpecialTokens bool
    ) {
        init(
            ModelDigest,
            Pooling,
            Dimensions,
            Backend,
            Device,
            Context,
            BatchSize,
            Truncation,
            PromptPrefix,
            AddSpecialTokens,
            nil
        )
    }

    private prop HasLegacyNativeBackend bool {
        get {
            if let backend = Backend {
                let prefix = "cider-native-"
                if !backend.StartsWith(prefix, StringComparison.Ordinal) {
                    return false
                }
                let separator = backend.IndexOf('/')
                if separator <= prefix.Length {
                    return false
                }
                let version = backend.Substring(prefix.Length, separator - prefix.Length)
                if Version.TryParse(version, out let parsed) {
                    return true
                }
            }
            return false
        }
    }

    public prop Complete bool -> !String.IsNullOrWhiteSpace(ModelDigest) && !String.IsNullOrWhiteSpace(Pooling) &&
        Dimensions > 0 &&
        !HasLegacyNativeBackend &&
        !String.IsNullOrWhiteSpace(Backend) && !String.IsNullOrWhiteSpace(Device) &&
        Context > 0 &&
        BatchSize > 0 &&
        !String.IsNullOrWhiteSpace(Truncation)

    public func ToJson() JsonObject {
        let value = JsonObject()
        value["model_digest"] = ModelDigest
        value["pooling"] = Pooling
        value["dimensions"] = Dimensions
        value["backend"] = Backend
        value["device"] = Device
        value["context"] = nil
        if let context = Context {
            value["context"] = context
        }
        value["batch_size"] = nil
        if let batch = BatchSize {
            value["batch_size"] = batch
        }
        value["truncation"] = Truncation
        value["prompt_prefix"] = PromptPrefix
        value["add_special_tokens"] = AddSpecialTokens
        if let backendConfiguration = BackendConfiguration {
            value["backend_configuration"] = backendConfiguration
        }
        value["complete"] = Complete
        return value
    }
}

// Implementers must return a frozen, path-independent description of the reader that actually produces the vectors.
public interface IReaderIdentity {
    prop ReaderIdentity ReaderIdentity? {
        get;
    }
}
