package Hyperplane

import System
import System.Collections.Generic
import System.IO
import System.IO.MemoryMappedFiles
import System.Text.Json.Nodes

// Read-only snapshot of a healthy file store. Keep the directory immutable
// until disposal. Only metadata, fingerprints and vector offsets live on heap.
public class MemoryMappedOutcomeStore : IOutcomeStore, IDisposable {
    private let memory InMemoryOutcomeStore
    private let view MemoryMappedViewAccessor?
    private let gate Object = Object()
    private var disposed bool = false

    private init(directory string, tag VectorTag, policy OutcomeExactMatchPolicy, accessor MemoryMappedViewAccessor?) {
        view = accessor
        memory = InMemoryOutcomeStore(tag, policy, 0, accessor)
        OutcomeStoreFiles.Load(directory, memory, false, false)
    }

    shared {
        public func Open(directory string, tag VectorTag? = nil) MemoryMappedOutcomeStore {
            let (saved, policy) = OutcomeStoreFiles.ReadManifest(directory, tag)
            let path = Path.Combine(directory, "vectors.f32")
            if !File.Exists(path) || FileInfo(path).Length == 0L {
                return MemoryMappedOutcomeStore(directory, saved, policy, nil)
            }
            // The view owns its mapping reference independently of the file and mapping handles.
            using let file = File.OpenRead(path)
            using let mapping = MemoryMappedFile.CreateFromFile(
                file,
                nil,
                0L,
                MemoryMappedFileAccess.Read,
                HandleInheritability.None,
                true
            )
            let accessor = mapping.CreateViewAccessor(0L, 0L, MemoryMappedFileAccess.Read)
            try {
                return MemoryMappedOutcomeStore(directory, saved, policy, accessor)
            } catch {
                accessor.Dispose()
                rethrow
            }
        }
    }

    public prop Tag VectorTag -> memory.Tag
    public prop Count int32 -> memory.Count
    public prop ExactMatchPolicy OutcomeExactMatchPolicy -> memory.ExactMatchPolicy
    public prop ReadAfterWrite string -> "read-only snapshot at open"
    public prop Distance string -> memory.Distance

    public func Search(queries[][]float32, options[]string, k int32, filters JsonObject?, exactMatch bool) Dictionary[
        string,
        [][]Evidence
    ] {
        using let reader = OperationScope.Acquire(gate)
        ObjectDisposedException.ThrowIf(disposed, this)
        return memory.Search(queries, options, k, filters, exactMatch)
    }

    public func Export() Dictionary[string, OptionCases] {
        using let reader = OperationScope.Acquire(gate)
        ObjectDisposedException.ThrowIf(disposed, this)
        return memory.Export()
    }

    public func Dispose() {
        lock gate {
            if !disposed {
                disposed = true
                view?.Dispose()
            }
        }
    }
}
