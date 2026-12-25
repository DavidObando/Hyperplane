package Hyperplane.Tests

import Hyperplane
import System
import System.IO
import System.Text
import System.Text.Json.Nodes
import System.Threading
import Xunit

public class OutcomeStorageTests {
    private func Tag() VectorTag -> VectorTag(Venn1.ProfileId, Venn1.ReaderRevision, "features", 2, []string{"x", "y"})

    private func Hits(store IOutcomeStore, query[]float32, filters JsonObject? = nil)[]Evidence {
        return store.Search([][]float32{query}, []string{"a"}, 2, filters, true)["a"][0]
    }

    @Fact
    public func Float32AvoidsOverflowAndRoundingAliasesWithoutChangingTheVennDefault() {
        let legacy = InMemoryOutcomeStore(Tag())
        let full = InMemoryOutcomeStore(Tag(), OutcomeExactMatchPolicy.Float32)
        for store in[]IWritableOutcomeStore{legacy, full} {
            store.Add("overflow", "a", []float32{70000, 0}, 1)
            store.Add("large", "a", []float32{90000, 0}, 2)
            store.Add("rounded", "a", []float32{1, 0}, 3)
            store.Add("close", "a", []float32{1.0001F, 0}, 4)
        }
        let large = []float32{90000, 0}
        let close = []float32{1.0001F, 0}
        Assert.Equal("overflow", Hits(legacy, large)[0].Id)
        Assert.Equal("rounded", Hits(legacy, close)[0].Id)
        Assert.Equal("large", Hits(full, large)[0].Id)
        Assert.Equal("close", Hits(full, close)[0].Id)
        let miss = Hits(full, []float32{80000, 0})
        Assert.Equal(2, miss.Length)
        Assert.Equal("overflow", miss[0].Id)
        Assert.Equal(100000000.0, miss[0].Distance)
    }

    @Fact
    public func Float32ReopenKeepsSignedZeroAndFirstFilteredExactHit() {
        let dir = Fixture.TempDir()
        try {
            let file = FileOutcomeStore.Open(dir, Tag(), OutcomeExactMatchPolicy.Float32)
            let minus = []float32{BitConverter.Int32BitsToSingle(Int32.MinValue), 0}
            let plus = []float32{0, 0}
            let filters = Js.Parse("{\"live\":true}")!!.AsObject()
            file.Add("plus", "a", plus, 1, filters)
            file.Add("excluded", "a", minus, 2)
            file.Add("first", "a", minus, 3, filters)
            file.Add("second", "a", minus, 4, filters)
            let reopened = FileOutcomeStore.Open(dir)
            Assert.Throws[ContractError](() -> FileOutcomeStore.Open(dir, Tag(), OutcomeExactMatchPolicy.VennFloat16))
            using let mapped = MemoryMappedOutcomeStore.Open(dir, Tag())
            for store in[]IOutcomeStore{file, reopened, mapped} {
                Assert.Equal("plus", Hits(store, plus)[0].Id)
                Assert.Equal("excluded", Hits(store, minus)[0].Id)
                let found = Hits(store, minus, filters)
                Assert.Single(found)
                Assert.Equal("first", found[0].Id)
                Assert.Equal(0.0, found[0].Distance)
            }
        } finally {
            Directory.Delete(dir, true)
        }
    }

    @Fact
    public func ReopenRejectsAmbiguousPolicyBeforeRepair() {
        let dir = Fixture.TempDir()
        try {
            FileOutcomeStore.Open(dir, Tag())
            Assert.Throws[ContractError](() -> FileOutcomeStore.Open(dir, Tag(), OutcomeExactMatchPolicy.Float32))
            let path = Path.Combine(dir, "store.json")
            let manifest = Js.Parse(File.ReadAllText(path))!!.AsObject()
            manifest["format_version"] = 2
            File.WriteAllText(path, Js.Write(manifest))
            Assert.Throws[InvalidDataException](() -> FileOutcomeStore.Open(dir))
            manifest["exact_match_policy"] = "unknown"
            File.WriteAllText(path, Js.Write(manifest))
            Assert.Throws[InvalidDataException](() -> MemoryMappedOutcomeStore.Open(dir))
        } finally {
            Directory.Delete(dir, true)
        }
    }

    @Fact
    public func RecoveryCopiesOnlyCompleteUtf8LinesAcrossBufferBoundaries() {
        let dir = Fixture.TempDir()
        try {
            let file = FileOutcomeStore.Open(dir, Tag())
            file.Add("one", "a", []float32{1, 1}, 1)
            file.Add("two", "a", []float32{2, 2}, 2)
            let path = Path.Combine(dir, "cases.jsonl")
            let id = String('é', 40000)
            let prefix = "\uFEFF\r\n{\"id\":\"$id\",\"option\":\"a\",\"outcome\":1}\r\n  \n"
            let torn = "{\"id\":\"two\",\"option\":\"a\",\"outcome\":2}"
            File.WriteAllText(path, prefix + torn)
            Assert.Throws[InvalidDataException](() -> MemoryMappedOutcomeStore.Open(dir))
            Assert.Equal(16L, FileInfo(Path.Combine(dir, "vectors.f32")).Length)
            let reopened = FileOutcomeStore.Open(dir)
            Assert.Equal(1, reopened.Count)
            Assert.Equal(Encoding.UTF8.GetBytes(prefix), File.ReadAllBytes(path))
            Assert.Equal(id, Hits(reopened, []float32{1, 1})[0].Id)
            reopened.Add("good", "a", []float32{3, 3}, 3)
            Assert.Equal(2, FileOutcomeStore.Open(dir).Count)
        } finally {
            Directory.Delete(dir, true)
        }
    }

    @Fact
    public func RecoveryRefusesOversizeCompleteRowsButDiscardsAnUnterminatedTail() {
        let dir = Fixture.TempDir()
        try {
            let file = FileOutcomeStore.Open(dir, Tag())
            file.Add("keep", "a", []float32{1, 1}, 1)
            let path = Path.Combine(dir, "cases.jsonl")
            let prefix = FileInfo(path).Length
            let tail = prefix + 16777217L
            using let output = FileStream(path, FileMode.Open, FileAccess.Write)
            output.Position = tail
            output.WriteByte(byte(10))
            output.Dispose()
            Assert.Throws[InvalidDataException](() -> FileOutcomeStore.Open(dir))
            Assert.Equal(tail + 1L, FileInfo(path).Length)
            using let truncate = FileStream(path, FileMode.Open, FileAccess.Write)
            truncate.SetLength(tail)
            truncate.Dispose()
            Assert.Equal(1, FileOutcomeStore.Open(dir).Count)
            Assert.Equal(prefix, FileInfo(path).Length)
        } finally {
            Directory.Delete(dir, true)
        }
    }

    @Fact
    public func MappedSearchAndExportUseGlobalOffsetsAndReleaseTheView() {
        let dir = Fixture.TempDir()
        try {
            let file = FileOutcomeStore.Open(dir, Tag())
            using let empty = MemoryMappedOutcomeStore.Open(dir)
            Assert.Empty(Hits(empty, []float32{1, 0}))
            empty.Dispose()
            let filters = Js.Parse("{\"x\":2}")!!.AsObject()
            file.Add("first", "a", []float32{3, 0}, 10, filters)
            file.Add("elsewhere", "b", []float32{1, 1}, 20)
            file.Add("hidden", "a", []float32{1, 0}, 30)
            file.Add("last", "a", []float32{-1, 0}, 40, filters)
            using let mapped = MemoryMappedOutcomeStore.Open(dir)
            let found = Hits(mapped, []float32{1, 0}, filters)
            Assert.Equal(2, found.Length)
            Assert.Equal("first", found[0].Id)
            Assert.Equal("last", found[1].Id)
            Assert.Equal(4.0, found[1].Distance)
            let snapshot = mapped.Export()
            Assert.Equal([]float32{-1, 0}, snapshot["a"].Vectors[2])
            Assert.Equal([]float32{1, 1}, snapshot["b"].Vectors[0])
            snapshot["a"].Vectors[2][0] = 100
            Assert.Equal("last", Hits(mapped, []float32{-1, 0})[0].Id)
            CheckCancellation(mapped)
            mapped.Dispose()
            mapped.Dispose()
            Assert.Throws[ObjectDisposedException](() -> mapped.Export())
            Assert.Throws[ObjectDisposedException](() -> Hits(mapped, []float32{0, 0}))
        } finally {
            Directory.Delete(dir, true)
        }
    }

    @Fact
    public func ProjectionBudgetTradesRecallForWorkAndFiltersBeforeCounting() {
        let filters = Js.Parse("{\"x\":2}")!!.AsObject()
        let narrow = ApproximateOutcomeStore(Tag(), 1)
        let wide = ApproximateOutcomeStore(Tag(), 2)
        for store in[]ApproximateOutcomeStore{narrow, wide} {
            store.Add("projected", "a", []float32{0, 8}, 1)
            store.Add("nearest", "a", []float32{1, 0}, 2, filters)
            store.Add("distant", "a", []float32{100, 0}, 3, filters)
        }
        let query = [][]float32{[]float32{0, 0}}
        let options = []string{"a", "missing"}
        Assert.Equal("projected", narrow.Search(query, options, 1, nil, false)["a"][0][0].Id)
        Assert.Equal("nearest", wide.Search(query, options, 1, nil, false)["a"][0][0].Id)
        let filtered = narrow.Search(query, options, 1, filters, false)
        Assert.Equal("nearest", filtered["a"][0][0].Id)
        Assert.Empty(filtered["missing"][0])
        Assert.Equal(2, narrow.Search(query, options, 2, filters, false)["a"][0].Length)
        narrow.Add("exact", "a", []float32{0, 0}, 4)
        Assert.Equal("exact", narrow.Search(query, options, 1, nil, true)["a"][0][0].Id)
        narrow.Add("fresh", "a", []float32{4, 0}, 5)
        Assert.Equal("fresh", narrow.Search([][]float32{[]float32{4, 0}}, options, 1, nil, false)["a"][0][0].Id)
        Assert.Equal(5, narrow.Export()["a"].Vectors.Length)
        CheckCancellation(wide)
    }

    private func CheckCancellation(store IOutcomeStore) {
        using let source = CancellationTokenSource()
        using let probe = OperationProbe.Enter(
            (phase string) -> {
                if phase == "builtin-search" {
                    source.Cancel()
                }
            }
        )
        Assert.ThrowsAny[OperationCanceledException](
            () -> store.SearchWithCancellation([][]float32{[]float32{0, 0}}, []string{"a"}, 2, nil, false, source.Token)
        )
        Assert.ThrowsAny[OperationCanceledException](() -> store.ExportWithCancellation(source.Token))
    }
}
