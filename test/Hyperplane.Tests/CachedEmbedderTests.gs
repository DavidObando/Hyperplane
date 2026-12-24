package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Runtime.CompilerServices
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks
import Xunit

public class CountingReader : IEmbedder {
    private let reader DeterministicEmbedder = DeterministicEmbedder(2)
    public var SyncCalls int32 = 0
    public var AsyncCalls int32 = 0
    public var LastTexts[]string = []string{}
    public var LastToken CancellationToken
    public var Row[]?float32 = nil
    public prop Profile EmbedderProfile -> reader.Profile

    private func Read(texts[]string, cancellationToken CancellationToken)[][]float32 {
        cancellationToken.ThrowIfCancellationRequested()
        LastTexts = texts
        LastToken = cancellationToken
        let rows = reader.Embed(texts, cancellationToken)
        if let row = Row {
            for i in 0 ... rows.Length {
                rows[i] = row
            }
        }
        return rows
    }

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        SyncCalls += 1
        return Read(texts, cancellationToken)
    }

    public func EmbedAsync(texts[]string, cancellationToken CancellationToken = default(CancellationToken)) Task[
        [][]float32
    ] {
        AsyncCalls += 1
        return Task.FromResult(Read(texts, cancellationToken))
    }
}

public class InformedReader(dimensions int32 = 2) : IEmbedderWithInfo {
    private let reader DeterministicEmbedder = DeterministicEmbedder(dimensions)
    public var Calls int32 = 0
    public var VectorCalls int32 = 0
    public var AsyncVectorCalls int32 = 0
    public var LastTexts[]string = []string{}
    public var AfterRead Action? = nil
    public var AfterVector Action? = nil
    public var OnProfile Action? = nil
    public var ProfileAccesses int32 = 0
    public var Partial bool = false
    public prop Profile EmbedderProfile {
        get {
            ProfileAccesses += 1
            OnProfile?.Invoke()
            return reader.Profile
        }
    }

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        cancellationToken.ThrowIfCancellationRequested()
        VectorCalls += 1
        LastTexts = texts
        let rows = reader.Embed(texts, cancellationToken)
        AfterVector?.Invoke()
        return rows
    }

    public func EmbedAsync(texts[]string, cancellationToken CancellationToken = default(CancellationToken)) Task[
        [][]float32
    ] {
        AsyncVectorCalls += 1
        return Task.FromResult(Embed(texts, cancellationToken))
    }

    public func EmbedWithInfo(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        cancellationToken.ThrowIfCancellationRequested()
        Calls += 1
        LastTexts = texts
        let vectors = reader.Embed(texts, cancellationToken)
        let rows = [texts.Length]EmbeddingRow
        for i in 0 ... rows.Length {
            let info = if texts[i] == "unknown" {
                nil
            } else if Partial {
                EmbeddingInfo(texts[i].Length, nil)
            } else {
                EmbeddingInfo(texts[i].Length, texts[i].Length > 4)
            }
            rows[i] = EmbeddingRow(vectors[i], info)
        }
        AfterRead?.Invoke()
        return rows
    }

    public func EmbedWithInfoAsync(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[[]EmbeddingRow] ->
    Task.FromResult(EmbedWithInfo(texts, cancellationToken))
}

public class PartialRaceReader : IEmbedderWithInfo {
    private let reader DeterministicEmbedder = DeterministicEmbedder(2)
    public var Mode string = "count"
    public var AfterInfo Action? = nil
    public var Calls int32 = 0
    public prop Profile EmbedderProfile -> reader.Profile

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 ->
    reader.Embed(texts, cancellationToken)

    public func EmbedAsync(texts[]string, cancellationToken CancellationToken = default(CancellationToken)) Task[
        [][]float32
    ] ->
    Task.FromResult(Embed(texts, cancellationToken))

    public func EmbedWithInfo(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        cancellationToken.ThrowIfCancellationRequested()
        Calls += 1
        let mode = Mode
        let rows = [texts.Length]EmbeddingRow
        for i in 0 ... rows.Length {
            rows[i] = if mode == "count" {
                EmbeddingRow([]float32{1, 0}, EmbeddingInfo(23, nil))
            } else if mode == "true" {
                EmbeddingRow([]float32{0, 1}, EmbeddingInfo(nil, true))
            } else if mode == "true2" {
                EmbeddingRow([]float32{1, 0}, EmbeddingInfo(nil, true))
            } else if mode == "false" {
                EmbeddingRow([]float32{0.6F, 0.8F}, EmbeddingInfo(12, false))
            } else {
                EmbeddingRow([]float32{0.8F, 0.6F}, EmbeddingInfo(23, true))
            }
        }
        AfterInfo?.Invoke()
        return rows
    }

    public func EmbedWithInfoAsync(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[[]EmbeddingRow] ->
    Task.FromResult(EmbedWithInfo(texts, cancellationToken))
}

public class ValidityReader : IEmbedderWithInfo, IReaderValidation {
    private let inner InformedReader = InformedReader()
    public var Valid bool = true
    public prop Calls int32 -> inner.Calls
    public prop Profile EmbedderProfile -> inner.Profile
    public func ValidateReader() {
        if !Valid {
            throw ContractError("reader_provenance", "Reader capability changed", 500)
        }
    }

    public func Embed(texts[]string, cancellationToken CancellationToken = default(CancellationToken))[][]float32 {
        ValidateReader()
        return inner.Embed(texts, cancellationToken)
    }

    public func EmbedWithInfo(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    )[]EmbeddingRow {
        ValidateReader()
        return inner.EmbedWithInfo(texts, cancellationToken)
    }

    public func EmbedWithInfoAsync(
        texts[]string,
        cancellationToken CancellationToken = default(CancellationToken)
    ) Task[[]EmbeddingRow] -> Task.FromResult(EmbedWithInfo(texts, cancellationToken))
}

public class CachedEmbedderTests {
    @Fact
    public func DiskPersistenceIsInspectableAndRequiresCompleteIdentity() {
        let completeDirectory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        let completeReader = IdentifiedReader(
            ReaderIdentity("digest", "last", 8, "cpu", "cpu", 2048, 2048, "truncate", "", true)
        )
        try {
            let cache = CachedEmbedder(completeReader, directory: completeDirectory)
            Assert.True(cache.PersistsToDisk)
            cache.Embed([]string{"persisted"})
            Assert.Single(Directory.GetFiles(completeDirectory, "*.vector"))

            let reopened = CachedEmbedder(completeReader, directory: completeDirectory)
            Assert.True(reopened.PersistsToDisk)
            reopened.Embed([]string{"persisted"})
            Assert.Equal(1, completeReader.Calls)
        } finally {
            if Directory.Exists(completeDirectory) {
                Directory.Delete(completeDirectory, true)
            }
        }

        let incompleteDirectory = Path.Combine(
            Environment.CurrentDirectory,
            "cache-test-" + Guid.NewGuid().ToString("N")
        )
        let incompleteReader = IdentifiedReader(
            ReaderIdentity("digest", "last", 8, nil, "cpu", 2048, 2048, "truncate", "", true)
        )
        try {
            let cache = CachedEmbedder(incompleteReader, directory: incompleteDirectory)
            Assert.False(cache.PersistsToDisk)
            cache.Embed([]string{"memory-only"})
            cache.Embed([]string{"memory-only"})
            Assert.Equal(1, incompleteReader.Calls)
            Assert.False(Directory.Exists(incompleteDirectory))

            let reopened = CachedEmbedder(incompleteReader, directory: incompleteDirectory)
            Assert.False(reopened.PersistsToDisk)
            reopened.Embed([]string{"memory-only"})
            Assert.Equal(2, incompleteReader.Calls)
            Assert.False(Directory.Exists(incompleteDirectory))
        } finally {
            if Directory.Exists(incompleteDirectory) {
                Directory.Delete(incompleteDirectory, true)
            }
        }
    }

    @Fact
    public func InvalidReaderRejectsCachedAndFreshRowsThroughNestedWrappers() {
        for mode in 0 ... 3 {
            let reader = ValidityReader()
            using let coalesced = CoalescingEmbedder(reader, 4, 8, 0)
            let inner IEmbedder = if mode == 0 {
                reader
            } else {
                coalesced
            }
            let first = CachedEmbedder(inner)
            let cache = if mode == 2 {
                CachedEmbedder(first)
            } else {
                first
            }
            cache.EmbedWithInfo([]string{"cached"})
            reader.Valid = false
            for text in[]string{"cached", "fresh"} {
                Assert.Equal("reader_provenance", Assert.Throws[ContractError](() -> cache.Embed([]string{text})).Code)
                Assert.Equal(
                    "reader_provenance",
                    Assert.Throws[ContractError](() -> cache.EmbedAsync([]string{text}).GetAwaiter().GetResult()).Code
                )
                Assert.Equal(
                    "reader_provenance",
                    Assert.Throws[ContractError](() -> cache.EmbedWithInfo([]string{text})).Code
                )
                Assert.Equal(
                    "reader_provenance",
                    Assert.Throws[ContractError](
                        () -> cache.EmbedWithInfoAsync([]string{text}).GetAwaiter().GetResult()
                    )
                        .Code
                )
            }
            Assert.Equal(1, reader.Calls)
            Assert.Equal("reader_provenance", Assert.Throws[ContractError](() -> coalesced.Embed([]string{})).Code)
            Assert.NotNull(CachedEmbedder(ValidityReader()).EmbedWithInfo([]string{"cached"})[0].Info)
        }
    }

    @Fact
    public func EvictedCachedDuplicateIsRestoredAsMostRecentAndCanStillUpgrade() {
        for asynchronous in[]bool{false, true} {
            let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
            try {
                let reader = InformedReader()
                let cache = CachedEmbedder.Borrowed(
                    reader,
                    capacity: 1,
                    directory: directory,
                    allowLegacyProfileKeys: true
                )
                cache.EmbedWithInfo([]string{"a", "b"})
                let rows = if asynchronous {
                    cache.EmbedWithInfoAsync([]string{"a", "b", "a"}).GetAwaiter().GetResult()
                } else {
                    cache.EmbedWithInfo([]string{"a", "b", "a"})
                }
                Assert.Same(rows[0], rows[2])
                Assert.Same(rows[0].Vector, cache.Embed([]string{"a"})[0])
                let path = Path.Combine(directory, EmbeddingKeys.Key(reader.Profile, "a") + ".embedding-true-complete")
                File.WriteAllBytes(path, StoredRow(23, 1, []float32{0, 1}))
                let upgraded = cache.EmbedWithInfoAsync([]string{"a", "a"}).GetAwaiter().GetResult()
                Assert.True(upgraded[0].Info!!.Truncated!!)
                Assert.Equal(23, upgraded[0].Info!!.TokenCount!!)
                Assert.Equal([]float32{0, 1}, upgraded[0].Vector)
                Assert.Same(upgraded[0], upgraded[1])
                Assert.Equal(1, reader.Calls)
            } finally {
                if Directory.Exists(directory) {
                    Directory.Delete(directory, true)
                }
            }
        }
    }

    @Fact
    public func RestoredCachedDuplicateRetainsCheckedUnknown() {
        for asynchronous in[]bool{false, true} {
            let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
            try {
                let reader = InformedReader()
                let cache = CachedEmbedder.Borrowed(
                    reader,
                    capacity: 1,
                    directory: directory,
                    allowLegacyProfileKeys: true
                )
                cache.EmbedWithInfo([]string{"hi"})
                let initial = cache.EmbedWithInfo([]string{"unknown"})[0]
                let rows = if asynchronous {
                    cache.EmbedWithInfoAsync([]string{"unknown", "hi", "unknown"}).GetAwaiter().GetResult()
                } else {
                    cache.EmbedWithInfo([]string{"unknown", "hi", "unknown"})
                }
                Assert.Same(initial, rows[0])
                Assert.Same(rows[0], rows[2])
                Assert.Same(initial, cache.EmbedWithInfo([]string{"unknown"})[0])
                Assert.Equal(2, reader.Calls)
            } finally {
                if Directory.Exists(directory) {
                    Directory.Delete(directory, true)
                }
            }
        }
    }

    @Fact
    public func EvictedVectorOnlyDuplicateIsRestoredAsMostRecent() {
        for asynchronous in[]bool{false, true} {
            let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
            try {
                let reader = CountingReader()
                let cache = CachedEmbedder.Borrowed(
                    reader,
                    capacity: 1,
                    directory: directory,
                    allowLegacyProfileKeys: true
                )
                cache.Embed([]string{"a", "b"})
                let rows = if asynchronous {
                    cache.EmbedAsync([]string{"a", "b", "a"}).GetAwaiter().GetResult()
                } else {
                    cache.Embed([]string{"a", "b", "a"})
                }
                Assert.Same(rows[0], rows[2])
                Assert.Same(rows[0], cache.Embed([]string{"a"})[0])
                Assert.Equal(1, reader.SyncCalls)
                Assert.Equal(0, reader.AsyncCalls)
                Assert.Equal(2L, cache.Misses)
                Assert.Equal(4L, cache.Hits)
            } finally {
                if Directory.Exists(directory) {
                    Directory.Delete(directory, true)
                }
            }
        }
    }

    @Fact
    public func CachedDuplicateDoesNotDowngradeConcurrentUpgrade() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        try {
            let reader = InformedReader()
            let cache = CachedEmbedder.Borrowed(reader, capacity: 1, directory: directory, allowLegacyProfileKeys: true)
            let initial = cache.EmbedWithInfo([]string{"a"})[0]
            let path = Path.Combine(directory, EmbeddingKeys.Key(reader.Profile, "a") + ".embedding-true-complete")
            let upgrades = List[EmbeddingRow]()
            reader.ProfileAccesses = 0
            reader.OnProfile = () -> {
                if reader.ProfileAccesses == 2 {
                    reader.OnProfile = nil
                    File.WriteAllBytes(path, StoredRow(23, 1, []float32{0, 1}))
                    upgrades.Add(cache.EmbedWithInfo([]string{"a"})[0])
                }
            }
            let rows = cache.EmbedWithInfo([]string{"a", "a"})
            Assert.Single(upgrades)
            Assert.Same(initial, rows[0])
            Assert.Same(rows[0], rows[1])
            let latest = cache.EmbedWithInfo([]string{"a"})[0]
            Assert.Same(upgrades[0], latest)
            Assert.True(latest.Info!!.Truncated!!)
            Assert.Equal(23, latest.Info!!.TokenCount!!)
            Assert.Equal([]float32{0, 1}, latest.Vector)
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    private func StoredRow(tokens int32, truncated int32, vector[]float32)[]byte {
        let bytes = [12 + vector.Length * 4]byte
        Buffer.BlockCopy(BitConverter.GetBytes(1), 0, bytes, 0, 4)
        Buffer.BlockCopy(BitConverter.GetBytes(tokens), 0, bytes, 4, 4)
        Buffer.BlockCopy(BitConverter.GetBytes(truncated), 0, bytes, 8, 4)
        Buffer.BlockCopy(vector, 0, bytes, 12, vector.Length * 4)
        return bytes
    }

    @Fact
    public func CompleteFalseHotHitsSkipTheirFilesButSeeExternalWarnings() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        let locked = List[FileStream]()
        try {
            let reader = InformedReader()
            let cache = CachedEmbedder.Borrowed(
                reader,
                capacity: 65536,
                directory: directory,
                allowLegacyProfileKeys: true
            )
            let initial = cache.EmbedWithInfo([]string{"hi", "ok"})
            for text in[]string{"hi", "ok"} {
                let path = Path.Combine(
                    directory,
                    EmbeddingKeys.Key(reader.Profile, text) + ".embedding-false-complete"
                )
                locked.Add(FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None))
            }
            let sync = cache.EmbedWithInfo([]string{"hi", "ok", "hi"})
            let asyncRows = cache.EmbedWithInfoAsync([]string{"ok", "hi", "ok"}).GetAwaiter().GetResult()
            Assert.Same(initial[0], sync[0])
            Assert.Same(sync[0], sync[2])
            Assert.Same(initial[1], asyncRows[0])
            Assert.Same(asyncRows[0], asyncRows[2])
            let warning = [20]byte
            Buffer.BlockCopy(BitConverter.GetBytes(1), 0, warning, 0, 4)
            Buffer.BlockCopy(BitConverter.GetBytes(19), 0, warning, 4, 4)
            Buffer.BlockCopy(BitConverter.GetBytes(1), 0, warning, 8, 4)
            Buffer.BlockCopy([]float32{0, 1}, 0, warning, 12, 8)
            let warningPath = Path.Combine(
                directory,
                EmbeddingKeys.Key(reader.Profile, "hi") + ".embedding-true-complete"
            )
            File.WriteAllBytes(warningPath, warning)
            let updated = cache.EmbedWithInfoAsync([]string{"ok", "hi", "hi"}).GetAwaiter().GetResult()
            Assert.Same(initial[1], updated[0])
            Assert.Same(updated[1], updated[2])
            Assert.True(updated[1].Info!!.Truncated!!)
            Assert.Equal(19, updated[1].Info!!.TokenCount!!)
            Assert.Equal([]float32{0, 1}, updated[1].Vector)
            Assert.Equal(1, reader.Calls)
        } finally {
            for stream in locked {
                stream.Dispose()
            }
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func LowerAndEqualLegacyHeadersDoNotAllocateFullVectors() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        try {
            let reader = InformedReader(65536)
            let cache = CachedEmbedder.Borrowed(
                reader,
                capacity: 65536,
                directory: directory,
                allowLegacyProfileKeys: true
            )
            let initial = cache.EmbedWithInfo([]string{"hi"})[0]
            let key = EmbeddingKeys.Key(reader.Profile, "hi")
            let vector = [65536]float32
            vector[0] = 1
            File.WriteAllBytes(Path.Combine(directory, key + ".embedding"), StoredRow(2, 0, vector))
            File.WriteAllBytes(Path.Combine(directory, key + ".embedding-partial"), StoredRow(99, -1, vector))
            cache.EmbedWithInfo([]string{"hi"})
            let before = GC.GetAllocatedBytesForCurrentThread()
            for i in 0 ... 4 {
                cache.EmbedWithInfo([]string{"hi", "hi"})
            }
            let allocated = GC.GetAllocatedBytesForCurrentThread() - before
            Assert.True(allocated < 131072L, "Legacy headers allocated $allocated bytes")
            Assert.Same(initial, cache.EmbedWithInfo([]string{"hi"})[0])
            File.WriteAllBytes(Path.Combine(directory, key + ".embedding"), StoredRow(-2, 1, vector))
            File.WriteAllBytes(Path.Combine(directory, key + ".embedding-partial"), StoredRow(2, 2, vector))
            Assert.Same(initial, cache.EmbedWithInfo([]string{"hi"})[0])
            vector[0] = 0
            vector[1] = 1
            File.WriteAllBytes(Path.Combine(directory, key + ".embedding-partial"), StoredRow(-1, 1, vector))
            let warning = cache.EmbedWithInfoAsync([]string{"hi"}).GetAwaiter().GetResult()[0]
            Assert.True(warning.Info!!.Truncated!!)
            Assert.Null(warning.Info!!.TokenCount)
            Assert.Equal(0F, warning.Vector[0])
            Assert.Equal(1F, warning.Vector[1])
            Assert.Equal(1, reader.Calls)
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func LegacyHeaderAndVectorStayPairedAcrossAtomicReplacement() {
        for suffix in[]string{".embedding", ".embedding-partial"} {
            for asynchronous in[]bool{false, true} {
                let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
                try {
                    let reader = InformedReader()
                    let cache = CachedEmbedder.Borrowed(
                        reader,
                        capacity: 65536,
                        directory: directory,
                        allowLegacyProfileKeys: true
                    )
                    let path = Path.Combine(directory, EmbeddingKeys.Key(reader.Profile, "hi") + suffix)
                    let replacement = path + ".replacement"
                    File.WriteAllBytes(path, StoredRow(2, 0, []float32{1, 0}))
                    File.WriteAllBytes(replacement, StoredRow(19, 1, []float32{0, 1}))
                    reader.ProfileAccesses = 0
                    reader.OnProfile = () -> {
                        // The vector allocation follows header parsing while the original file is still open.
                        if reader.ProfileAccesses == 3 {
                            reader.OnProfile = nil
                            File.Move(replacement, path, true)
                        }
                    }
                    let first = if asynchronous {
                        cache.EmbedWithInfoAsync([]string{"hi", "hi"}).GetAwaiter().GetResult()
                    } else {
                        cache.EmbedWithInfo([]string{"hi", "hi"})
                    }
                    Assert.Null(reader.OnProfile)
                    Assert.Same(first[0], first[1])
                    Assert.False(first[0].Info!!.Truncated!!)
                    Assert.Equal(2, first[0].Info!!.TokenCount!!)
                    Assert.Equal([]float32{1, 0}, first[0].Vector)
                    let next = cache.EmbedWithInfo([]string{"hi"})[0]
                    Assert.True(next.Info!!.Truncated!!)
                    Assert.Equal(19, next.Info!!.TokenCount!!)
                    Assert.Equal([]float32{0, 1}, next.Vector)
                    Assert.Equal(0, reader.Calls)
                } finally {
                    if Directory.Exists(directory) {
                        Directory.Delete(directory, true)
                    }
                }
            }
        }
    }

    @Fact
    public func CachedDuplicatesReadDiskOnceInAllHitAndMixedBatches() {
        for asynchronous in[]bool{false, true} {
            for mixed in[]bool{false, true} {
                let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
                let locked = List[FileStream]()
                try {
                    let reader = InformedReader()
                    CachedEmbedder(
                        reader,
                        capacity: 65536,
                        directory: directory,
                        allowLegacyProfileKeys: true
                    ).EmbedWithInfo([]string{"hi", "ok"})
                    let path = Path.Combine(
                        directory,
                        EmbeddingKeys.Key(reader.Profile, "hi") + ".embedding-false-complete"
                    )
                    let otherPath = Path.Combine(
                        directory,
                        EmbeddingKeys.Key(reader.Profile, "ok") + ".embedding-false-complete"
                    )
                    let cache = CachedEmbedder.Borrowed(
                        reader,
                        capacity: 65536,
                        directory: directory,
                        allowLegacyProfileKeys: true
                    )
                    reader.ProfileAccesses = 0
                    reader.OnProfile = () -> {
                        // The first lookup accesses the profile for the key and twice for the stored vector.
                        // Lock before the next key is computed: any duplicate disk read then fails.
                        if reader.ProfileAccesses == 4 {
                            locked.Add(FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None))
                        } else if reader.ProfileAccesses == 7 {
                            reader.OnProfile = nil
                            locked.Add(FileStream(otherPath, FileMode.Open, FileAccess.Read, FileShare.None))
                        }
                    }
                    let texts = if mixed {
                        []string{"hi", "ok", "hi", "ok", "new text", "new text", "hi"}
                    } else {
                        []string{"hi", "ok", "hi", "ok"}
                    }
                    let rows = if asynchronous {
                        cache.EmbedWithInfoAsync(texts).GetAwaiter().GetResult()
                    } else {
                        cache.EmbedWithInfo(texts)
                    }
                    Assert.Equal(2, locked.Count)
                    Assert.Same(rows[0], rows[2])
                    Assert.Same(rows[1], rows[3])
                    Assert.False(rows[0].Info!!.Truncated!!)
                    Assert.Equal(2, rows[0].Info!!.TokenCount!!)
                    if mixed {
                        Assert.Same(rows[0], rows[6])
                        Assert.Same(rows[4], rows[5])
                        Assert.True(rows[4].Info!!.Truncated!!)
                        Assert.Equal([]string{"new text"}, reader.LastTexts)
                    }
                    Assert.Equal(
                        if mixed {
                            6L
                        } else {
                            4L
                        },
                        cache.Hits
                    )
                    Assert.Equal(
                        if mixed {
                            1L
                        } else {
                            0L
                        },
                        cache.Misses
                    )
                    Assert.Equal(
                        if mixed {
                            2
                        } else {
                            1
                        },
                        reader.Calls
                    )
                } finally {
                    for stream in locked {
                        stream.Dispose()
                    }
                    if Directory.Exists(directory) {
                        Directory.Delete(directory, true)
                    }
                }
            }
        }
    }

    @Fact
    public func CachedDuplicatesKeepOnePairWhileLaterBatchesSeeExternalWarnings() {
        for asynchronous in[]bool{false, true} {
            let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
            try {
                let reader = InformedReader()
                CachedEmbedder(
                    reader,
                    capacity: 65536,
                    directory: directory,
                    allowLegacyProfileKeys: true
                ).EmbedWithInfo([]string{"hi"})
                let path = Path.Combine(directory, EmbeddingKeys.Key(reader.Profile, "hi") + ".embedding-true-complete")
                let cache = CachedEmbedder.Borrowed(
                    reader,
                    capacity: 65536,
                    directory: directory,
                    allowLegacyProfileKeys: true
                )
                reader.ProfileAccesses = 0
                reader.OnProfile = () -> {
                    if reader.ProfileAccesses == 4 {
                        reader.OnProfile = nil
                        let bytes = [20]byte
                        Buffer.BlockCopy(BitConverter.GetBytes(1), 0, bytes, 0, 4)
                        Buffer.BlockCopy(BitConverter.GetBytes(19), 0, bytes, 4, 4)
                        Buffer.BlockCopy(BitConverter.GetBytes(1), 0, bytes, 8, 4)
                        Buffer.BlockCopy([]float32{0, 1}, 0, bytes, 12, 8)
                        File.WriteAllBytes(path, bytes)
                    }
                }
                let rows = if asynchronous {
                    cache.EmbedWithInfoAsync([]string{"hi", "hi"}).GetAwaiter().GetResult()
                } else {
                    cache.EmbedWithInfo([]string{"hi", "hi"})
                }
                Assert.Same(rows[0], rows[1])
                Assert.False(rows[0].Info!!.Truncated!!)
                Assert.Equal(2, rows[0].Info!!.TokenCount!!)
                let next = cache.EmbedWithInfo([]string{"hi"})[0]
                Assert.True(next.Info!!.Truncated!!)
                Assert.Equal(19, next.Info!!.TokenCount!!)
                Assert.Equal([]float32{0, 1}, next.Vector)
                Assert.Equal(1, reader.Calls)
            } finally {
                if Directory.Exists(directory) {
                    Directory.Delete(directory, true)
                }
            }
        }
    }

    @Fact
    public func CancellationDuringLastCachedDuplicateIsObserved() {
        for asynchronous in[]bool{false, true} {
            let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
            try {
                let reader = InformedReader()
                CachedEmbedder(
                    reader,
                    capacity: 65536,
                    directory: directory,
                    allowLegacyProfileKeys: true
                ).EmbedWithInfo([]string{"hi"})
                let cache = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
                using let source = CancellationTokenSource()
                reader.ProfileAccesses = 0
                reader.OnProfile = () -> {
                    if reader.ProfileAccesses == 4 {
                        reader.OnProfile = nil
                        source.Cancel()
                    }
                }
                if asynchronous {
                    Assert.ThrowsAny[OperationCanceledException](
                        () -> cache.EmbedWithInfoAsync([]string{"hi", "hi"}, source.Token).GetAwaiter().GetResult()
                    )
                } else {
                    Assert.ThrowsAny[OperationCanceledException](
                        () -> cache.EmbedWithInfo([]string{"hi", "hi"}, source.Token)
                    )
                }
                Assert.True(source.IsCancellationRequested)
                Assert.Equal(1, reader.Calls)
            } finally {
                if Directory.Exists(directory) {
                    Directory.Delete(directory, true)
                }
            }
        }
    }

    @Fact
    public func VectorBatchesDeduplicateHitsAndKeepTheirLruRecency() {
        for asynchronous in[]bool{false, true} {
            let reader = CountingReader()
            let cache = CachedEmbedder.Borrowed(reader, capacity: 2)
            let initial = cache.Embed([]string{"a", "b"})
            let rows = if asynchronous {
                cache.EmbedAsync([]string{"a", "b", "a"}).GetAwaiter().GetResult()
            } else {
                cache.Embed([]string{"a", "b", "a"})
            }
            Assert.Same(initial[0], rows[0])
            Assert.Same(rows[0], rows[2])
            Assert.Same(initial[1], rows[1])
            cache.Embed([]string{"c"})
            cache.Embed([]string{"a"})
            cache.Embed([]string{"b"})
            Assert.Equal(4L, cache.Misses)
            Assert.Equal(4L, cache.Hits)
            Assert.Equal(3, reader.SyncCalls)
            Assert.Equal(0, reader.AsyncCalls)

            let mixedReader = CountingReader()
            let mixedCache = CachedEmbedder.Borrowed(mixedReader)
            let cached = mixedCache.Embed([]string{"a"})[0]
            let mixed = if asynchronous {
                mixedCache.EmbedAsync([]string{"a", "new", "a", "new"}).GetAwaiter().GetResult()
            } else {
                mixedCache.Embed([]string{"a", "new", "a", "new"})
            }
            Assert.Same(cached, mixed[0])
            Assert.Same(mixed[0], mixed[2])
            Assert.Same(mixed[1], mixed[3])
            Assert.Equal([]string{"new"}, mixedReader.LastTexts)
            Assert.Equal(3L, mixedCache.Hits)
            Assert.Equal(2L, mixedCache.Misses)
            Assert.Equal(
                if asynchronous {
                    1
                } else {
                    2
                },
                mixedReader.SyncCalls
            )
            Assert.Equal(
                if asynchronous {
                    1
                } else {
                    0
                },
                mixedReader.AsyncCalls
            )
        }
    }

    @Fact
    public func MaximumPriorityHotHitsAvoidDiskReadsAndHonorCancellation() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        let locked = List[FileStream]()
        try {
            let reader = InformedReader()
            let cache = CachedEmbedder.Borrowed(
                reader,
                capacity: 65536,
                directory: directory,
                allowLegacyProfileKeys: true
            )
            let expected = cache.EmbedWithInfo([]string{"long text"})[0]
            Assert.True(expected.Info!!.Truncated!!)
            Assert.Equal(9, expected.Info!!.TokenCount!!)
            let key = EmbeddingKeys.Key(reader.Profile, "long text")
            let original = Path.Combine(directory, key + ".embedding-true-complete")
            for suffix in[]string{
                ".embedding-true",
                ".embedding-false-complete",
                ".embedding-false",
                ".embedding-count",
                ".embedding",
                ".embedding-partial"
            } {
                File.Copy(original, Path.Combine(directory, key + suffix))
            }
            for suffix in[]string{
                ".embedding-true-complete",
                ".embedding-true",
                ".embedding-false-complete",
                ".embedding-false",
                ".embedding-count",
                ".embedding",
                ".embedding-partial"
            } {
                locked.Add(
                    FileStream(Path.Combine(directory, key + suffix), FileMode.Open, FileAccess.Read, FileShare.None)
                )
            }
            let sync = cache.EmbedWithInfo([]string{"long text"})[0]
            let asyncRow = cache.EmbedWithInfoAsync([]string{"long text"}).GetAwaiter().GetResult()[0]
            Assert.Same(expected.Vector, sync.Vector)
            Assert.Same(expected.Vector, asyncRow.Vector)
            Assert.Equal(expected.Info, sync.Info)
            Assert.Equal(1, reader.Calls)
            using let source = CancellationTokenSource()
            source.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> cache.EmbedWithInfo([]string{"long text"}, source.Token))
            Assert.ThrowsAny[OperationCanceledException](
                () -> cache.EmbedWithInfoAsync([]string{"long text"}, source.Token).GetAwaiter().GetResult()
            )
        } finally {
            for stream in locked {
                stream.Dispose()
            }
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func CompleteFalseMemorySeesConcurrentCompleteTrueFromAnotherInstance() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        try {
            let reader = PartialRaceReader()
            let first = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
            let writer = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
            reader.Mode = "full"
            reader.AfterInfo = () -> {
                reader.AfterInfo = nil
                reader.Mode = "false"
                let initial = first.EmbedWithInfo([]string{"race"})[0]
                Assert.False(initial.Info!!.Truncated!!)
                Assert.Equal(12, initial.Info!!.TokenCount!!)
            }
            writer.EmbedWithInfo([]string{"race"})
            let actual = first.EmbedWithInfoAsync([]string{"race"}).GetAwaiter().GetResult()[0]
            Assert.True(actual.Info!!.Truncated!!)
            Assert.Equal(23, actual.Info!!.TokenCount!!)
            Assert.Equal([]float32{0.8F, 0.6F}, actual.Vector)
            Assert.Equal(2, reader.Calls)
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @MethodImpl(MethodImplOptions.NoInlining)
    private func UpgradeAndRelease(cache CachedEmbedder) WeakReference {
        let vector = cache.Embed([]string{"upgrade"})[0]
        let reference = WeakReference(vector)
        cache.EmbedWithInfo([]string{"upgrade"})
        return reference
    }

    @MethodImpl(MethodImplOptions.NoInlining)
    private func EvictAndRelease(cache CachedEmbedder) WeakReference {
        let vector = cache.Embed([]string{"evicted"})[0]
        let reference = WeakReference(vector)
        cache.Embed([]string{"replacement"})
        return reference
    }

    @Fact
    public func UpgradesAndEvictionReleaseObsoleteVectors() {
        let reader = InformedReader()
        let cache = CachedEmbedder(reader, capacity: 1)
        let upgraded = UpgradeAndRelease(cache)
        for i in 0 ... 3 {
            GC.Collect()
            GC.WaitForPendingFinalizers()
        }
        Assert.False(upgraded.IsAlive)
        Assert.True(cache.EmbedWithInfo([]string{"upgrade"})[0].Info!!.Truncated!!)
        let evicted = EvictAndRelease(cache)
        for i in 0 ... 3 {
            GC.Collect()
            GC.WaitForPendingFinalizers()
        }
        Assert.False(evicted.IsAlive)
        let previousCalls = reader.VectorCalls
        cache.Embed([]string{"evicted"})
        Assert.Equal(previousCalls + 1, reader.VectorCalls)
        GC.KeepAlive(cache)
    }

    @Fact
    public func SamePriorityRacesKeepTheFirstCompletedVectorAndInformation() {
        for firstFinisher in[]string{"true", "true2"} {
            let reader = PartialRaceReader()
            let cache = CachedEmbedder(reader)
            reader.Mode = if firstFinisher == "true" {
                "true2"
            } else {
                "true"
            }
            reader.AfterInfo = () -> {
                reader.AfterInfo = nil
                reader.Mode = firstFinisher
                cache.EmbedWithInfoAsync([]string{"race"}).GetAwaiter().GetResult()
            }
            let first = cache.EmbedWithInfo([]string{"race"})[0]
            let second = cache.EmbedWithInfo([]string{"race"})[0]
            let vector = if firstFinisher == "true" {
                []float32{0, 1}
            } else {
                []float32{1, 0}
            }
            Assert.Equal(vector, first.Vector)
            Assert.Equal(vector, second.Vector)
            Assert.True(first.Info!!.Truncated!!)
            Assert.Null(first.Info!!.TokenCount)
            Assert.Equal(2, reader.Calls)
        }
    }

    @Fact
    public func SeparateProcessesPreserveIncomparablePartialInformation() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        let start = ProcessStartInfo("dotnet")
        start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "Hyperplane.ServerConcurrency.dll"))
        start.ArgumentList.Add("--cache-race-probe")
        start.ArgumentList.Add(directory)
        start.UseShellExecute = false
        start.RedirectStandardOutput = true
        start.RedirectStandardError = true
        using let process = Process.Start(start)!!
        try {
            let output = process.StandardOutput.ReadToEndAsync()
            let errors = process.StandardError.ReadToEndAsync()
            Assert.True(process.WaitForExit(60000), "Cache race probe timed out")
            Assert.True(process.ExitCode == 0, output.GetAwaiter().GetResult() + errors.GetAwaiter().GetResult())
            Assert.Contains("cross-process cache races passed", output.Result)
        } finally {
            if !process.HasExited {
                process.Kill(true)
                process.WaitForExit(5000)
            }
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func IncomparableInformationKeepsWarningAndItsVectorInEitherCompletionOrder() {
        for disk in[]bool{false, true} {
            for trueFinishesFirst in[]bool{false, true} {
                let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
                try {
                    let reader = PartialRaceReader()
                    let first = CachedEmbedder(
                        reader,
                        capacity: 65536,
                        directory: if disk {
                            directory
                        } else {
                            nil
                        },
                        allowLegacyProfileKeys: true
                    )
                    let second = if disk {
                        CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
                    } else {
                        first
                    }
                    reader.Mode = if trueFinishesFirst {
                        "count"
                    } else {
                        "true"
                    }
                    reader.AfterInfo = () -> {
                        reader.AfterInfo = nil
                        reader.Mode = if trueFinishesFirst {
                            "true"
                        } else {
                            "count"
                        }
                        second.EmbedWithInfoAsync([]string{"race"}).GetAwaiter().GetResult()
                    }
                    first.EmbedWithInfo([]string{"race"})
                    if disk {
                        let key = EmbeddingKeys.Key(reader.Profile, "race")
                        Assert.True(File.Exists(Path.Combine(directory, key + ".embedding-true")))
                        Assert.True(File.Exists(Path.Combine(directory, key + ".embedding-count")))
                    }
                    let check = if disk {
                        CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
                    } else {
                        first
                    }
                    for cache in[]CachedEmbedder{first, second, check} {
                        let row = cache.EmbedWithInfo([]string{"race"})[0]
                        Assert.True(row.Info!!.Truncated!!)
                        Assert.Null(row.Info!!.TokenCount)
                        Assert.Equal([]float32{0, 1}, row.Vector)
                    }
                    Assert.Equal(2, reader.Calls)
                } finally {
                    if Directory.Exists(directory) {
                        Directory.Delete(directory, true)
                    }
                }
            }
        }
    }

    @Fact
    public func WarningWinsOverConflictingCompleteResultWithoutCombiningVectors() {
        for falseFinishesFirst in[]bool{false, true} {
            let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
            try {
                let reader = PartialRaceReader()
                let first = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
                let second = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
                reader.Mode = if falseFinishesFirst {
                    "true"
                } else {
                    "false"
                }
                reader.AfterInfo = () -> {
                    reader.AfterInfo = nil
                    reader.Mode = if falseFinishesFirst {
                        "false"
                    } else {
                        "true"
                    }
                    second.EmbedWithInfo([]string{"race"})
                }
                first.EmbedWithInfo([]string{"race"})
                let row = CachedEmbedder(
                    reader,
                    capacity: 65536,
                    directory: directory,
                    allowLegacyProfileKeys: true
                ).EmbedWithInfo([]string{"race"})[0]
                Assert.True(row.Info!!.Truncated!!)
                Assert.Null(row.Info!!.TokenCount)
                Assert.Equal([]float32{0, 1}, row.Vector)
                Assert.True(first.EmbedWithInfo([]string{"race"})[0].Info!!.Truncated!!)
            } finally {
                if Directory.Exists(directory) {
                    Directory.Delete(directory, true)
                }
            }
        }
    }

    @Fact
    public func LegacyFilesAreRankedWithoutCombiningTheirVectors() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        try {
            Directory.CreateDirectory(directory)
            let reader = PartialRaceReader()
            let key = EmbeddingKeys.Key(reader.Profile, "legacy")
            let full = [20]byte
            Buffer.BlockCopy(BitConverter.GetBytes(1), 0, full, 0, 4)
            Buffer.BlockCopy(BitConverter.GetBytes(12), 0, full, 4, 4)
            Buffer.BlockCopy(BitConverter.GetBytes(0), 0, full, 8, 4)
            Buffer.BlockCopy([]float32{0.6F, 0.8F}, 0, full, 12, 8)
            File.WriteAllBytes(Path.Combine(directory, key + ".embedding"), full)
            let partial = [20]byte
            Buffer.BlockCopy(BitConverter.GetBytes(1), 0, partial, 0, 4)
            Buffer.BlockCopy(BitConverter.GetBytes(-1), 0, partial, 4, 4)
            Buffer.BlockCopy(BitConverter.GetBytes(1), 0, partial, 8, 4)
            Buffer.BlockCopy([]float32{0, 1}, 0, partial, 12, 8)
            File.WriteAllBytes(Path.Combine(directory, key + ".embedding-partial"), partial)
            let row = CachedEmbedder(
                reader,
                capacity: 65536,
                directory: directory,
                allowLegacyProfileKeys: true
            ).EmbedWithInfo([]string{"legacy"})[0]
            Assert.True(row.Info!!.Truncated!!)
            Assert.Null(row.Info!!.TokenCount)
            Assert.Equal([]float32{0, 1}, row.Vector)
            Assert.Equal(0, reader.Calls)
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func CheckedUnknownSurvivesOverlappingVectorOnlyFinishesInBothOrders() {
        for vectorFinishesFirst in[]bool{false, true} {
            let reader = InformedReader()
            let cache = CachedEmbedder(reader)
            if vectorFinishesFirst {
                reader.AfterRead = () -> {
                    reader.AfterRead = nil
                    cache.EmbedAsync([]string{"unknown"}).GetAwaiter().GetResult()
                }
                cache.EmbedWithInfo([]string{"unknown"})
            } else {
                reader.AfterVector = () -> {
                    reader.AfterVector = nil
                    cache.EmbedWithInfoAsync([]string{"unknown"}).GetAwaiter().GetResult()
                }
                cache.Embed([]string{"unknown"})
            }
            Assert.Null(cache.EmbedWithInfo([]string{"unknown"})[0].Info)
            Assert.Equal(1, reader.Calls)
        }
    }

    @Fact
    public func InformationSurvivesMemoryAndDiskCachesAndLegacyVectorsAreRefreshed() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        try {
            let reader = InformedReader()
            let cache = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
            let rows = cache.EmbedWithInfo([]string{"long text", "hi", "long text"})
            Assert.True(rows[0].Info!!.Truncated!!)
            Assert.False(rows[1].Info!!.Truncated!!)
            Assert.Equal(9, rows[2].Info!!.TokenCount!!)
            Assert.Equal(1, reader.Calls)
            let disk = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
            let next = disk.EmbedWithInfoAsync([]string{"hi", "new", "long text", "new"}).GetAwaiter().GetResult()
            Assert.False(next[0].Info!!.Truncated!!)
            Assert.True(next[2].Info!!.Truncated!!)
            Assert.Equal(next[1].Info, next[3].Info)
            Assert.Equal(2, reader.Calls)
            let legacyText = "legacy"
            let key = EmbeddingKeys.Key(reader.Profile, legacyText)
            let bytes = [8]byte
            Buffer.BlockCopy([]float32{1, 0}, 0, bytes, 0, 8)
            File.WriteAllBytes(Path.Combine(directory, key + ".f32"), bytes)
            let legacy = disk.EmbedWithInfo([]string{legacyText})[0]
            Assert.True(legacy.Info!!.Truncated!!)
            Assert.NotEqual([]float32{1, 0}, legacy.Vector)
            let previousText = "old unknown"
            let old = [20]byte
            Buffer.BlockCopy(BitConverter.GetBytes(1), 0, old, 0, 4)
            Buffer.BlockCopy(BitConverter.GetBytes(-1), 0, old, 4, 4)
            Buffer.BlockCopy(BitConverter.GetBytes(-1), 0, old, 8, 4)
            Buffer.BlockCopy([]float32{1, 0}, 0, old, 12, 8)
            File.WriteAllBytes(
                Path.Combine(directory, EmbeddingKeys.Key(reader.Profile, previousText) + ".embedding"),
                old
            )
            Assert.True(disk.EmbedWithInfo([]string{previousText})[0].Info!!.Truncated!!)
            using let source = CancellationTokenSource()
            source.Cancel()
            Assert.ThrowsAny[OperationCanceledException](() -> disk.EmbedWithInfo([]string{"hi"}, source.Token))
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func VectorBatchesStayBatchedAndInformationRefreshesOnlyOnce() {
        let reader = InformedReader()
        let cache = CachedEmbedder(reader)
        let first = cache.Embed([]string{"long text", "hi", "long text"})
        Assert.Equal([]string{"long text", "hi"}, reader.LastTexts)
        Assert.Equal(1, reader.VectorCalls)
        Assert.Equal(0, reader.Calls)
        Assert.Equal(first[0], first[2])
        let info = cache.EmbedWithInfoAsync([]string{"hi", "long text", "hi"}).GetAwaiter().GetResult()
        Assert.Equal([]string{"hi", "long text"}, reader.LastTexts)
        Assert.False(info[0].Info!!.Truncated!!)
        Assert.True(info[1].Info!!.Truncated!!)
        Assert.Equal(info[0].Info, info[2].Info)
        Assert.Equal(1, reader.Calls)
        cache.Embed([]string{"hi", "long text"})
        Assert.Equal(1, reader.VectorCalls)
        Assert.True(cache.EmbedWithInfo([]string{"long text"})[0].Info!!.Truncated!!)
        let asyncRows = cache.EmbedAsync([]string{"new text", "short", "new text"}).GetAwaiter().GetResult()
        Assert.Equal(1, reader.AsyncVectorCalls)
        Assert.Equal([]string{"new text", "short"}, reader.LastTexts)
        Assert.Equal(asyncRows[0], asyncRows[2])
        let refreshed = cache.EmbedWithInfo([]string{"new text", "short"})
        Assert.True(refreshed[0].Info!!.Truncated!!)
        Assert.True(refreshed[1].Info!!.Truncated!!)
        Assert.Equal(2, reader.Calls)
    }

    @Fact
    public func MultipleInstancesUpgradeLegacyAndNeverDowngradeInformation() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        try {
            let reader = InformedReader()
            let first = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
            let second = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
            first.Embed([]string{"long text", "hi"})
            let rows = second.EmbedWithInfo([]string{"long text", "hi"})
            Assert.True(rows[0].Info!!.Truncated!!)
            Assert.False(rows[1].Info!!.Truncated!!)
            let calls = reader.Calls
            Assert.True(first.EmbedWithInfo([]string{"long text"})[0].Info!!.Truncated!!)
            Assert.Equal(calls, reader.Calls)
            let third = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
            reader.AfterVector = () -> {
                reader.AfterVector = nil
                third.EmbedWithInfo([]string{"racing input"})
            }
            first.Embed([]string{"racing input"})
            let fourth = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
            let afterRace = fourth.EmbedWithInfo([]string{"racing input"})[0]
            Assert.True(afterRace.Info!!.Truncated!!)
            Assert.Equal(2, reader.Calls)
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func UnknownInformationIsNotRepeatedWithinAnInstance() {
        let reader = InformedReader()
        let cache = CachedEmbedder(reader)
        cache.Embed([]string{"unknown"})
        Assert.Null(cache.EmbedWithInfo([]string{"unknown"})[0].Info)
        Assert.Null(cache.EmbedWithInfoAsync([]string{"unknown", "unknown"}).GetAwaiter().GetResult()[0].Info)
        Assert.Equal(1, reader.Calls)
    }

    @Fact
    public func ConcurrentPartialInformationCannotReplaceCompleteInformation() {
        let directory = Path.Combine(Environment.CurrentDirectory, "cache-test-" + Guid.NewGuid().ToString("N"))
        try {
            let reader = InformedReader()
            let first = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
            let second = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
            reader.Partial = true
            reader.AfterRead = () -> {
                reader.AfterRead = nil
                reader.Partial = false
                second.EmbedWithInfo([]string{"long text"})
            }
            Assert.True(first.EmbedWithInfo([]string{"long text"})[0].Info!!.Truncated!!)
            let third = CachedEmbedder(reader, capacity: 65536, directory: directory, allowLegacyProfileKeys: true)
            Assert.True(third.EmbedWithInfo([]string{"long text"})[0].Info!!.Truncated!!)
            Assert.True(first.EmbedWithInfo([]string{"long text"})[0].Info!!.Truncated!!)
        } finally {
            if Directory.Exists(directory) {
                Directory.Delete(directory, true)
            }
        }
    }

    @Fact
    public func ServiceOnlyRequestsInformationForActualAnswerStates() {
        let reader = InformedReader()
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        service.Embed([]string{"first", "second"})
        Assert.Equal([]string{"first", "second"}, reader.LastTexts)
        Assert.Equal(1, reader.VectorCalls)
        Assert.Equal(0, reader.Calls)
        service.Vector(Js.Parse("{\"texts\":[\"question\", \"option\"]}"))
        Assert.Equal(2, reader.VectorCalls)
        Assert.Equal(0, reader.Calls)
        let request = Js.Parse(
            "{\"model\":\"" +
                service.Profile.Id +
                "\",\"state\":\"long text\",\"questions\":{\"q\":{\"type\":\"choice\",\"instructions\":\"instruction\",\"criteria\":{\"a\":\"first option\",\"b\":\"second option\"}}}}"
        )
        let answer = DecisionsApi.Decide(service, request)["answers"]!!["q"]!!["hyperplane"]!!
        Assert.True(Js.Bool(answer["truncated"])!!)
        Assert.Equal(1, reader.Calls)
        Assert.True(reader.VectorCalls > 2)
    }

    @Fact
    public func TextAnswerMetadataFollowsStateNotQuestionAndUnknownIsOmitted() {
        let reader = InformedReader()
        let cache = CachedEmbedder(reader)
        let service = DecisionService(HeadBundle.Heuristic(2), cache)
        let request = Js.Parse(
            "{\"model\":\"" +
                service.Profile.Id +
                "\",\"state\":\"long text\",\"questions\":{\"q\":{\"type\":\"choice\",\"instructions\":\"hi\",\"criteria\":{\"yes\":\"yes\",\"no\":\"no\"}}}}"
        )
        for i in 0 ... 2 {
            let answer = DecisionsApi.Decide(service, request)["answers"]!!["q"]!!
            Assert.True(Js.Bool(answer["hyperplane"]!!["truncated"])!!)
            Assert.Equal(9, Js.Int(answer["venn"]!!["token_count"])!!)
        }
        let nativeRequest = Js.Parse(
            "{\"state\":{\"texts\":[\"hi\",\"long text\",\"hi\"]},\"questions\":{\"q\":{\"type\":\"IndexApply\",\"instructions_vec\":[1,0],\"options\":[{\"label\":\"a\",\"vector\":[1,0]},{\"label\":\"b\",\"vector\":[0,1]}]}}}"
        )
        let native = service.Decide(nativeRequest)["answers"]!!["q"]!!
        Assert.True(Js.Bool(native["truncated"])!!)
        Assert.False(Js.Bool(native["rows"]!![0]!!["truncated"])!!)
        Assert.True(Js.Bool(native["rows"]!![1]!!["truncated"])!!)
        Assert.Equal(2, Js.Int(native["rows"]!![2]!!["token_count"])!!)
        nativeRequest!!["state"] = Js.Parse("{\"texts\":[\"hi\",\"unknown\"]}")
        let mixedUnknown = service.Decide(nativeRequest)["answers"]!!["q"]!!.AsObject()
        Assert.False(mixedUnknown.ContainsKey("truncated"))
        Assert.False(mixedUnknown["rows"]!![1]!!.AsObject().ContainsKey("truncated"))
        nativeRequest!!["state"] = Js.Parse("{\"texts\":[\"long text\",\"unknown\"]}")
        let mixedTrue = service.Decide(nativeRequest)["answers"]!!["q"]!!.AsObject()
        Assert.True(Js.Bool(mixedTrue["truncated"])!!)
        nativeRequest!!["state"] = Js.Parse("{\"vectors\":[[1,0],[0,1]]}")
        let vectors = service.Decide(nativeRequest)["answers"]!!["q"]!!.AsObject()
        Assert.False(vectors.ContainsKey("truncated"))

        let unknown = DecisionService(HeadBundle.Heuristic(2), CachedEmbedder(CountingReader()))
        let unknownRequest = Js.Parse(Js.Write(request).Replace(service.Profile.Id, unknown.Profile.Id))
        let answer = DecisionsApi.Decide(unknown, unknownRequest)["answers"]!!["q"]!!["hyperplane"]!!.AsObject()
        Assert.False(answer.ContainsKey("truncated"))
        Assert.False(answer.ContainsKey("token_count"))
    }

    @Fact
    public func CancellationAfterReaderWorkDoesNotPublishPartialInformation() {
        let reader = InformedReader()
        let cache = CachedEmbedder(reader)
        cache.Embed([]string{"long text", "hi", "async text"})
        using let source = CancellationTokenSource()
        reader.AfterRead = () -> source.Cancel()
        Assert.ThrowsAny[OperationCanceledException](
            () -> cache.EmbedWithInfo([]string{"long text", "hi"}, source.Token)
        )
        reader.AfterRead = nil
        Assert.Equal(1, reader.VectorCalls)
        let rows = cache.EmbedWithInfo([]string{"long text", "hi"})
        Assert.Equal(2, reader.Calls)
        Assert.True(rows[0].Info!!.Truncated!!)
        Assert.False(rows[1].Info!!.Truncated!!)
        using let asyncSource = CancellationTokenSource()
        reader.AfterRead = () -> asyncSource.Cancel()
        Assert.ThrowsAny[OperationCanceledException](
            () -> cache.EmbedWithInfoAsync([]string{"async text"}, asyncSource.Token).GetAwaiter().GetResult()
        )
        reader.AfterRead = nil
        Assert.True(cache.EmbedWithInfoAsync([]string{"async text"}).GetAwaiter().GetResult()[0].Info!!.Truncated!!)
        Assert.Equal(4, reader.Calls)
    }

    @Fact
    public func DeduplicatesMissesPreservesOrderAndUsesTheInnerAsyncApi() {
        let reader = CountingReader()
        let cache = CachedEmbedder(reader)
        using let source = CancellationTokenSource()
        let first = cache.Embed([]string{"a", "b", "a"}, source.Token)
        Assert.Equal([]string{"a", "b"}, reader.LastTexts)
        Assert.Equal(first[0], first[2])
        Assert.Equal(1, reader.SyncCalls)
        Assert.Equal(source.Token, reader.LastToken)
        let next = cache.EmbedAsync([]string{"new", "b", "new"}, source.Token).GetAwaiter().GetResult()
        Assert.Equal([]string{"new"}, reader.LastTexts)
        Assert.Equal(1, reader.SyncCalls)
        Assert.Equal(1, reader.AsyncCalls)
        Assert.Equal(first[1], next[1])
        Assert.Equal(next[0], next[2])
        Assert.Equal(3L, cache.Misses)
        source.Cancel()
        Assert.ThrowsAny[OperationCanceledException](() -> cache.Embed([]string{"a"}, source.Token))
        Assert.ThrowsAny[OperationCanceledException](
            () -> cache.EmbedAsync([]string{"a"}, source.Token).GetAwaiter().GetResult()
        )
        Assert.Equal(1, reader.AsyncCalls)
    }

    @Fact
    public func DecisionServiceRejectsInvalidReaderRowsAndTextLengthsBeforePublication() {
        let reader = CountingReader()
        let service = DecisionService(HeadBundle.Heuristic(2), reader)
        for row in[][]float32{[]float32{0, 0}, []float32{Single.NaN, 1}, []float32{Single.PositiveInfinity, 1}} {
            reader.Row = row
            let error = Assert.Throws[ContractError](
                () -> service.Vector(System.Text.Json.Nodes.JsonValue.Create("text"))
            )
            Assert.Equal(
                if row[0] == 0 {
                    "zero_vector"
                } else {
                    "non_finite_vector"
                },
                error.Code
            )
        }
        Assert.Equal(0L, service.EmbedCount)
        let calls = reader.SyncCalls
        for text in[]string{"", String('x', 32769)} {
            Assert.Equal("text_length", Assert.Throws[ContractError](() -> service.Embed([]string{text})).Code)
        }
        Assert.Equal(calls, reader.SyncCalls)
    }

    @Fact
    public func CachedEmbedderIgnoresCorruptNonfiniteOrZeroDiskVectors() {
        let dir = Fixture.TempDir()
        try {
            let reader = CountingReader()
            let key = EmbeddingKeys.Key(reader.Profile, "poisoned")
            // Write a NaN .vector file and a zero .f32 file; both must be rejected on reload and re-embedded cleanly.
            let nanVec = []float32{Single.NaN, 1.0f}
            let nanBytes = [8]byte
            Buffer.BlockCopy(nanVec, 0, nanBytes, 0, 8)
            File.WriteAllBytes(Path.Combine(dir, key + ".vector"), nanBytes)
            File.WriteAllBytes(Path.Combine(dir, key + ".f32"), [8]byte)
            let cache = CachedEmbedder(reader, capacity: 65536, directory: dir, allowLegacyProfileKeys: true)
            let result = cache.Embed([]string{"poisoned"})
            Assert.Equal(1, reader.SyncCalls)
            Assert.True(VectorMath.IsFinite(result[0]))
            Assert.True(VectorMath.Norm(result[0]) > 1e-12)
        } finally {
            Directory.Delete(dir, true)
        }
    }
}
