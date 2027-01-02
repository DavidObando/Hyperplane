package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.IO
import System.Text.Json.Nodes
import Xunit

public class IncompleteOutcomeStore(tag VectorTag, wrongLength bool) : IOutcomeStore {
    public prop Tag VectorTag -> tag
    public prop ReadAfterWrite string -> "immediate"
    public prop Distance string -> "squared_l2"
    public func Export() Dictionary[string, OptionCases] {
        throw NotSupportedException()
    }

    public func Search(queries[][]float32, options[]string, k int32, filters JsonObject?, exactMatch bool) Dictionary[
        string,
        [][]Evidence
    ] {
        let results = Dictionary[string, [][]Evidence]()
        if wrongLength {
            for option in options {
                results[option] = [0][]Evidence
            }
        }
        return results
    }
}

public class OutcomeTests {
    @Fact
    public func RejectsIncompleteOutcomeAdapterRows() {
        let tag = Tag(2)
        for wrongLength in[]bool{false, true} {
            let service = OutcomeService()
            let handle = service.RegisterStore(IncompleteOutcomeStore(tag, wrongLength))
            let error = Assert.Throws[ContractError](
                () -> service.DecideBatch(State(tag, []float32{1, 0}), Question(handle, 2))
            )
            Assert.Equal("outcome_request", error.Code)
            Assert.Equal("Outcome adapter returned incomplete rows", error.Message)
        }
    }

    @Fact
    public func FeaturesAllowZeroAndKeepRawDistancesThroughFileReload() {
        let fields = []string{"flag", "count"}
        let tag = VectorTag(Venn1.ProfileId, Venn1.ReaderRevision, "features", 2, fields)
        let dir = Fixture.TempDir()
        try {
            let store = FileOutcomeStore.Open(dir, tag)
            fields[0] = "changed"
            store.Tag.Fields[0] = "changed"
            Assert.Equal("flag", store.Tag.Fields[0])
            let expected = VectorTag(Venn1.ProfileId, Venn1.ReaderRevision, "features", 2, []string{"flag", "count"})
            store.Add("zero", "a", []float32{0, 0}, 3)
            store.Add("large", "a", []float32{1, 1000}, 5)
            let reopened = FileOutcomeStore.Open(dir)
            reopened.Tag.Fields[0] = "changed"
            Assert.Equal("flag", reopened.Tag.Fields[0])
            let found = reopened.Search([][]float32{[]float32{0, 0}}, []string{"a"}, 2, nil, false)
            Assert.Equal("zero", found["a"][0][0].Id)
            Assert.Equal(0.0, found["a"][0][0].Distance)
            Assert.Equal(1000001.0, found["a"][0][1].Distance)
            let service = OutcomeService()
            let handle = service.RegisterStore(reopened)
            let result = service.DecideBatch(State(expected, []float32{0, 0}), Question(handle, 2))
            Assert.NotNull(result["results"])
            Assert.Throws[ContractError](() -> service.DecideBatch(State(tag, []float32{0, 0}), Question(handle, 2)))
            Assert.Throws[ContractError](() -> InMemoryOutcomeStore(Tag(2)).Add("bad", "a", []float32{0, 0}, 1))
            Assert.Throws[ContractError](() -> service.DecideBatch(State(Tag(2), []float32{0, 0}), Question(handle, 2)))
        } finally {
            Directory.Delete(dir, true)
        }
    }

    @Fact
    public func FeaturesCompileOutcomeHeadWithZeroAndReload() {
        let tag = VectorTag(Venn1.ProfileId, Venn1.ReaderRevision, "features", 2, []string{"flag", "count"})
        let store = InMemoryOutcomeStore(tag)
        tag.Fields[0] = "changed"
        Assert.Equal("flag", store.Tag.Fields[0])
        let expected = store.Tag
        for i in 0 ... 320 {
            let row = if i == 0 {
                []float32{0, 0}
            } else {
                []float32{float32(i % 2), float32(i)}
            }
            store.Add(
                "r$i",
                if i % 2 == 0 {
                    "a"
                } else {
                    "b"
                },
                row,
                float64(i % 2)
            )
        }
        let service = OutcomeService()
        let handle = service.RegisterStore(store)
        service.RegisterFamily("features", handle, []string{"a", "b"}, objective: "bc", maxEpochs: 1)
        let dir = Fixture.TempDir()
        try {
            let digest = service.SaveFamily("features", dir)
            let loaded = OutcomeService()
            Assert.Equal(digest, loaded.LoadFamily("features", dir))
            let exposed = loaded.Family("features")
            loaded.AddFamily("copy", exposed)
            exposed.Tag.Fields[0] = "changed"
            loaded.Family("features").Tag.Fields[0] = "changed"
            Assert.Equal("flag", loaded.Family("features").Tag.Fields[0])
            Assert.Equal("flag", loaded.Family("copy").Tag.Fields[0])
            let question = Js.Parse("{\"q\":{\"type\":\"nearest_outcome\",\"family\":\"features\"}}")
            let before = service.DecideBatch(State(expected, []float32{0, 0}), question, rng: Rng(7))
            let after = loaded.DecideBatch(State(expected, []float32{0, 0}), question, rng: Rng(7))
            Fixture.Close(
                Js.Vector64(before["results"]!![0]!!["answers"]!!["q"]!!["head"])!!,
                Js.Vector64(after["results"]!![0]!!["answers"]!!["q"]!!["head"])!!,
                1e-8
            )
            Assert.Throws[ContractError](() -> loaded.DecideBatch(State(tag, []float32{0, 0}), question))
            Assert.Throws[ContractError](() -> loaded.DecideBatch(State(Tag(2), []float32{1, 0}), question))
        } finally {
            Directory.Delete(dir, true)
        }
    }

    @Fact
    public func NeighborOrderingKeepsInsertionTiesAndPooledBaselinesStable() {
        let store = InMemoryOutcomeStore(Tag(2))
        store.Add("a-first", "a", []float32{0, 1}, 10)
        store.Add("a-second", "a", []float32{0, -1}, 20)
        store.Add("b-first", "b", []float32{0, 1}, 90)
        store.Add("b-second", "b", []float32{-1, 0}, 80)
        let states = [][]float32{[]float32{1, 0}}
        let options = []string{"a", "b"}
        let found = store.Search(states, options, 2, nil, false)
        Assert.Equal("a-first", found["a"][0][0].Id)
        Assert.Equal("a-second", found["a"][0][1].Id)
        let policy = OutcomeHeads.ComputeMemoryPolicy(store, states, options, 2)
        Assert.Equal(15.0, policy.Baseline[0])
        Assert.Equal(15.0, policy.Utilities[0][0])
        Assert.Equal(85.0, policy.Utilities[0][1])
        Assert.Equal(1, policy.Greedy[0])
    }

    @Fact
    public func ExactMatchingHonorsFiltersAcrossDuplicateFingerprints() {
        let store = InMemoryOutcomeStore(Tag(2))
        store.Add("dev", "a", []float32{1, 0}, 1, Js.Parse("{\"env\":\"dev\"}")!!.AsObject())
        store.Add("prod", "a", []float32{1, 0}, 2, Js.Parse("{\"env\":\"prod\"}")!!.AsObject())
        store.Add("far", "a", []float32{0, 1}, 3, Js.Parse("{\"env\":\"prod\"}")!!.AsObject())
        let result = store.Search(
            [][]float32{[]float32{1, 0}},
            []string{"a"},
            2,
            Js.Parse("{\"env\":\"prod\"}")!!.AsObject(),
            true
        )
        Assert.Single(result["a"][0])
        Assert.Equal("prod", result["a"][0][0].Id)
    }

    @Fact
    public func OutcomeHeadMatchesVennDigestPredictionsAndLossesAndLoadsLegacyAssets() {
        let f = Fixture.Load("outcome_head.json")
        let left = Fixture.Mat64(f["left"])
        let right = Fixture.Mat64(f["right"])
        let head = BilinearHead(left[0].Length, right[0].Length, left.Length)
        for i in 0 ... left.Length {
            Array.Copy(left[i], 0, head.Left, i * left[i].Length, left[i].Length)
            Array.Copy(right[i], 0, head.Right, i * right[i].Length, right[i].Length)
        }
        head.Bias[0] = Js.Num(f["bias"])!!
        Assert.Equal(Js.Str(f["digest"]), head.Digest())
        let states = Fixture.Mat(f["states"])
        let options = Fixture.Mat(f["options"])
        let expected = Fixture.Mat64(f["logits"])
        let actual = head.Predict(states, options)
        let labels = [states.Length]int32
        let rows = [states.Length]int32
        for i in 0 ... states.Length {
            Fixture.Close(expected[i], actual[i], 1e-12)
            labels[i] = Js.Int(f["labels"]!![i])!!
            rows[i] = i
        }
        Assert.Equal(Js.Num(f["loss_u"])!!, OutcomeHeads.MeanLoss(head, states, labels, options, nil, rows), 12)
        Assert.Equal(
            Js.Num(f["loss_w"])!!,
            OutcomeHeads.MeanLoss(head, states, labels, options, Fixture.Vec64(f["weights"]), rows),
            12
        )
        let family = OutcomeHeadFamily(
            head,
            []string{"a", "b", "c", "d"},
            options,
            Tag(states[0].Length),
            "bc",
            "maximize",
            JsonObject(),
            JsonObject()
        )
        let directory = Fixture.TempDir()
        family.Save(directory)
        Assert.Equal(family.Sha256, OutcomeHeadFamily.Load(directory).Sha256)
        let path = Path.Combine(directory, "family.json")
        let manifest = Js.Parse(File.ReadAllText(path))!!.AsObject()
        manifest.Remove("digest_algorithm")
        manifest["sha256"] = Js.Clone(f["legacy_digest"])
        File.WriteAllText(path, Js.Write(manifest))
        Assert.Equal(family.Sha256, OutcomeHeadFamily.Load(directory).Sha256)
        for checksum in[]string{Js.Str(f["legacy_digest"])!!, family.Sha256} {
            manifest["sha256"] = checksum
            for marker in[]string{"null", "123", "true", "{}", "[]", "\"unknown\""} {
                manifest["digest_algorithm"] = Js.Parse(marker)
                File.WriteAllText(path, Js.Write(manifest))
                Assert.Throws[InvalidDataException](() -> OutcomeHeadFamily.Load(directory))
            }
        }
        manifest["sha256"] = Js.Clone(f["legacy_digest"])
        manifest["digest_algorithm"] = "venn-state-dict-f32-v1"
        File.WriteAllText(path, Js.Write(manifest))
        Assert.Throws[InvalidDataException](() -> OutcomeHeadFamily.Load(directory))
        manifest.Remove("digest_algorithm")
        manifest["sha256"] = String('0', 64)
        File.WriteAllText(path, Js.Write(manifest))
        Assert.Throws[InvalidDataException](() -> OutcomeHeadFamily.Load(directory))
    }

    @Fact
    public func OutcomeTrainingRejectsNonfiniteDataAndReportsNumericalFailureClearly() {
        let states = [][]float32{[]float32{1, 0}, []float32{0, 1}, []float32{1, 1}}
        let options = [][]float32{[]float32{1, 0}, []float32{0, 1}}
        let records = OutcomeRecords(states, []int32{0, 1, 0}, []float64{1, 2, 3}, []int32{0, 1, 2})
        let labels = []int32{0, 1, 0}
        states[0][0] = Single.NaN
        Assert.Equal(
            "outcome_request",
            Assert.Throws[ContractError](() -> OutcomeHeads.Fit(records, labels, options)).Code
        )
        states[0][0] = 1
        Assert.Equal(
            "outcome_request",
            Assert.Throws[ContractError](() -> OutcomeHeads.Fit(records, labels, [][]float32{})).Code
        )
        Assert.Equal(
            "outcome_request",
            Assert.Throws[ContractError](
                () -> OutcomeHeads.Fit(records, labels, options, []float64{1, Double.PositiveInfinity, 1})
            )
                .Code
        )
        let initial = BilinearHead(2, 2, 2)
        Array.Fill(initial.Left, Double.MaxValue)
        Array.Fill(initial.Right, Double.MaxValue)
        let error = Assert.Throws[ContractError](() -> OutcomeHeads.Fit(records, labels, options, warmStart: initial))
        Assert.Equal("outcome_training", error.Code)
    }

    @Fact
    public func NonfiniteOutcomePriorsAndFiltersAreRejected() {
        let (store, tag) = Seeded()
        let service = OutcomeService(1)
        let handle = service.RegisterStore(store)
        let qs = Question(handle, 2)
        qs["pick"]!!["unsupported_value"] = Js.Parse("1e400")
        Assert.Equal(
            "outcome_request",
            Assert.Throws[ContractError](() -> service.DecideBatch(State(tag, []float32{1, 0}), qs)).Code
        )
        qs["pick"]!!.AsObject().Remove("unsupported_value")
        qs["pick"]!!["filters"] = Js.Parse("{\"value\":1e400}")
        Assert.Equal(
            "outcome_request",
            Assert.Throws[ContractError](() -> service.DecideBatch(State(tag, []float32{1, 0}), qs)).Code
        )
    }

    @Fact
    public func HealthyFileStoresOpenWithoutWritesOrFileMutation() {
        for populated in[]bool{false, true} {
            let dir = Fixture.TempDir()
            let store = FileOutcomeStore.Open(dir, Tag(2))
            if populated {
                store.Add("café", "a", []float32{1, 0}, 2.0)
            }
            let vectorsPath = Path.Combine(dir, "vectors.f32")
            let casesPath = Path.Combine(dir, "cases.jsonl")
            if populated {
                File.WriteAllText(casesPath, File.ReadAllText(casesPath).Replace("\n", "\r\n") + "\r\n")
            }
            let stamp = DateTime(2001, 2, 3, 4, 5, 6, DateTimeKind.Utc)
            File.SetLastWriteTimeUtc(vectorsPath, stamp)
            File.SetLastWriteTimeUtc(casesPath, stamp)
            let vectorTime = File.GetLastWriteTimeUtc(vectorsPath)
            let caseTime = File.GetLastWriteTimeUtc(casesPath)
            let vectors = File.ReadAllBytes(vectorsPath)
            let cases = File.ReadAllBytes(casesPath)
            Directory.CreateDirectory(casesPath + ".pending")
            using let heldVectors = FileStream(vectorsPath, FileMode.Open, FileAccess.Read, FileShare.Read)
            using let heldCases = FileStream(casesPath, FileMode.Open, FileAccess.Read, FileShare.Read)
            File.SetAttributes(vectorsPath, FileAttributes.ReadOnly)
            File.SetAttributes(casesPath, FileAttributes.ReadOnly)
            let directoryMode = if OperatingSystem.IsWindows() {
                UnixFileMode.None
            } else {
                File.GetUnixFileMode(dir)
            }
            if !OperatingSystem.IsWindows() {
                File.SetUnixFileMode(dir, UnixFileMode.UserRead | UnixFileMode.UserExecute)
            }
            try {
                let reopened = FileOutcomeStore.Open(dir)
                Assert.Equal(
                    if populated {
                        1
                    } else {
                        0
                    },
                    reopened.Count
                )
                let found = reopened.Search([][]float32{[]float32{1, 0}}, []string{"a"}, 1, nil, false)
                if populated {
                    Assert.Equal("café", found["a"][0][0].Id)
                } else {
                    Assert.Empty(found["a"][0])
                }
                Assert.Equal(vectors, File.ReadAllBytes(vectorsPath))
                Assert.Equal(cases, File.ReadAllBytes(casesPath))
                Assert.Equal(vectorTime, File.GetLastWriteTimeUtc(vectorsPath))
                Assert.Equal(caseTime, File.GetLastWriteTimeUtc(casesPath))
            } finally {
                if !OperatingSystem.IsWindows() {
                    File.SetUnixFileMode(dir, directoryMode)
                }
                File.SetAttributes(vectorsPath, FileAttributes.Normal)
                File.SetAttributes(casesPath, FileAttributes.Normal)
            }
        }
    }

    @Fact
    public func LegacyEmptyStoresOpenReadOnlyWithoutCreatingDataFilesAndCanAppendLater() {
        let dir = Fixture.TempDir()
        let created = FileOutcomeStore.Open(dir, Tag(2))
        let vectors = Path.Combine(dir, "vectors.f32")
        let cases = Path.Combine(dir, "cases.jsonl")
        Assert.Equal(0L, FileInfo(vectors).Length)
        Assert.Equal(0L, FileInfo(cases).Length)
        File.Delete(vectors)
        File.Delete(cases)
        let manifest = Path.Combine(dir, "store.json")
        let original = File.ReadAllBytes(manifest)
        let mode = if OperatingSystem.IsWindows() {
            UnixFileMode.None
        } else {
            File.GetUnixFileMode(dir)
        }
        File.SetAttributes(manifest, FileAttributes.ReadOnly)
        if !OperatingSystem.IsWindows() {
            File.SetUnixFileMode(dir, UnixFileMode.UserRead | UnixFileMode.UserExecute)
        }
        try {
            let reopened = FileOutcomeStore.Open(dir)
            Assert.Equal(0, reopened.Count)
            Assert.Empty(reopened.Search([][]float32{[]float32{1, 0}}, []string{"a"}, 1, nil, false)["a"][0])
            Assert.False(File.Exists(vectors))
            Assert.False(File.Exists(cases))
            Assert.Equal(original, File.ReadAllBytes(manifest))
        } finally {
            if !OperatingSystem.IsWindows() {
                File.SetUnixFileMode(dir, mode)
            }
            File.SetAttributes(manifest, FileAttributes.Normal)
        }
        let writable = FileOutcomeStore.Open(dir)
        writable.Add("first", "a", []float32{0, 1}, 2)
        Assert.Equal(1, FileOutcomeStore.Open(dir).Count)
        Assert.Equal("first", writable.Search([][]float32{[]float32{0, 1}}, []string{"a"}, 1, nil, true)["a"][0][0].Id)
    }

    @Fact
    public func TornCasesAreRepairedWithoutRewritingHealthyVectors() {
        let dir = Fixture.TempDir()
        let store = FileOutcomeStore.Open(dir, Tag(2))
        store.Add("café", "a", []float32{1, 0}, 2.0)
        let vectorsPath = Path.Combine(dir, "vectors.f32")
        let casesPath = Path.Combine(dir, "cases.jsonl")
        let vectors = File.ReadAllBytes(vectorsPath)
        let cases = File.ReadAllText(casesPath)
        File.AppendAllText(casesPath, "{\"id\":\"torn")
        using let held = FileStream(vectorsPath, FileMode.Open, FileAccess.Read, FileShare.Read)
        File.SetAttributes(vectorsPath, FileAttributes.ReadOnly)
        try {
            let reopened = FileOutcomeStore.Open(dir)
            Assert.Equal(1, reopened.Count)
            Assert.Equal(vectors, File.ReadAllBytes(vectorsPath))
            Assert.Equal(cases, File.ReadAllText(casesPath))
            Assert.Equal(
                "café",
                reopened.Search([][]float32{[]float32{1, 0}}, []string{"a"}, 1, nil, false)["a"][0][0].Id
            )
        } finally {
            File.SetAttributes(vectorsPath, FileAttributes.Normal)
        }
    }

    @Fact
    public func FileStoreRepairsTornAppendsAndCanAppendAgain() {
        for mode in[]string{"extra-vectors", "partial-case", "short-vectors", "vectors-only"} {
            let dir = Fixture.TempDir()
            let store = FileOutcomeStore.Open(dir, Tag(2))
            store.Add("first", "a", []float32{1, 0}, 2.0)
            store.Add("second", "a", []float32{0, 1}, 4.0)
            let vectorsPath = Path.Combine(dir, "vectors.f32")
            let casesPath = Path.Combine(dir, "cases.jsonl")
            if mode == "extra-vectors" || mode == "partial-case" {
                let bytes = File.ReadAllBytes(vectorsPath)
                let extra = [bytes.Length + 11]byte
                Array.Copy(bytes, extra, bytes.Length)
                File.WriteAllBytes(vectorsPath, extra)
            }
            if mode == "partial-case" {
                File.AppendAllText(casesPath, "{\"id\":\"torn")
            } else if mode == "short-vectors" {
                File.WriteAllBytes(vectorsPath, File.ReadAllBytes(vectorsPath)[.. 11])
            } else if mode == "vectors-only" {
                File.Delete(casesPath)
            }
            let expected = if mode == "vectors-only" {
                0
            } else if mode == "short-vectors" {
                1
            } else {
                2
            }
            let reopened = FileOutcomeStore.Open(dir)
            Assert.Equal(expected, reopened.Count)
            Assert.Equal(int64(expected * 8), FileInfo(vectorsPath).Length)
            Assert.Equal(expected, File.ReadAllLines(casesPath).Length)
            reopened.Add("next", "b", []float32{1, 1}, 9.0)
            let again = FileOutcomeStore.Open(dir)
            Assert.Equal(expected + 1, again.Count)
            let found = again.Search([][]float32{[]float32{1, 1}}, []string{"b"}, 1, nil, false)
            Assert.Equal("next", found["b"][0][0].Id)
        }
    }

    @Fact
    public func FileStoreRollsBackPartialWritesAndFlushFailuresInAppendMode() {
        for file in[]string{"vectors.f32", "cases.jsonl"} {
            for flush in[]bool{false, true} {
                let dir = Fixture.TempDir()
                let store = FileOutcomeStore.Open(dir, Tag(2))
                store.Add("first", "a", []float32{1, 0}, 2.0)
                let vectorsPath = Path.Combine(dir, "vectors.f32")
                let casesPath = Path.Combine(dir, "cases.jsonl")
                let beforeVectors = File.ReadAllBytes(vectorsPath)
                let beforeCases = File.ReadAllBytes(casesPath)
                let failure = IOException("injected append failure")
                let error = Assert.Throws[IOException](
                    () -> store.AddWithStreams(
                        "failed",
                        "b",
                        []float32{0, 1},
                        4.0,
                        nil,
                        path -> {
                            if Path.GetFileName(path) == file {
                                return FaultingAppendStream(path, failure, flush)
                            }
                            return FileStream(path, FileMode.Append, FileAccess.Write)
                        }
                    )
                )
                Assert.Same(failure, error)
                Assert.Equal(1, store.Count)
                Assert.Equal(beforeVectors, File.ReadAllBytes(vectorsPath))
                Assert.Equal(beforeCases, File.ReadAllBytes(casesPath))
                let reopened = FileOutcomeStore.Open(dir)
                Assert.Equal(1, reopened.Count)
                reopened.Add("next", "b", []float32{0, 1}, 6.0)
                Assert.Equal(2, FileOutcomeStore.Open(dir).Count)
            }
        }
    }

    @Fact
    public func FailedAppendRollbackPoisonsWritesAndReopenRepairsTheConsistentPrefix() {
        for failedFile in[]string{"vectors.f32", "cases.jsonl"} {
            let dir = Fixture.TempDir()
            let store = FileOutcomeStore.Open(dir, Tag(2))
            store.Add("first", "a", []float32{1, 0}, 2)
            let casesPath = Path.Combine(dir, "cases.jsonl")
            let originalCases = File.ReadAllBytes(casesPath)
            let appendFailure = IOException("original partial append failure")
            let rollbackFailure = IOException("injected vector rollback failure")
            let streams = List[FaultingAppendStream]()
            let error = Assert.Throws[AggregateException](
                () -> store.AddWithStreams(
                    "failed",
                    "b",
                    []float32{0, 1},
                    4,
                    nil,
                    path -> {
                        let stream = FaultingAppendStream(path, appendFailure, false)
                        stream.FailOnWrite = Path.GetFileName(path) == failedFile
                        if Path.GetFileName(path) == "vectors.f32" {
                            stream.RollbackFailure = rollbackFailure
                        }
                        streams.Add(stream)
                        return stream
                    }
                )
            )
            Assert.Same(appendFailure, error.InnerExceptions[0])
            Assert.Same(rollbackFailure, error.InnerExceptions[1])
            Assert.Contains("original partial append failure", error.ToString())
            Assert.Equal(1, streams[0].RollbackCalls)
            Assert.Equal(1, streams[1].RollbackCalls)
            Assert.Equal(originalCases, File.ReadAllBytes(casesPath))
            Assert.Equal(1, store.Count)
            let length = FileInfo(Path.Combine(dir, "vectors.f32")).Length
            let refused = Assert.Throws[InvalidOperationException](() -> store.Add("later", "b", []float32{1, 1}, 6))
            Assert.Same(error, refused.InnerException)
            Assert.Equal(length, FileInfo(Path.Combine(dir, "vectors.f32")).Length)
            Assert.Equal(1, store.Count)
            let recovered = FileOutcomeStore.Open(dir)
            Assert.Equal(1, recovered.Count)
            Assert.Equal(8L, FileInfo(Path.Combine(dir, "vectors.f32")).Length)
            recovered.Add("acknowledged", "b", []float32{1, 1}, 8)
            let again = FileOutcomeStore.Open(dir)
            Assert.Equal(2, again.Count)
            Assert.Equal(
                "acknowledged",
                again.Search([][]float32{[]float32{1, 1}}, []string{"b"}, 1, nil, true)["b"][0][0].Id
            )
            Assert.Equal([]float32{1, 1}, again.Export()["b"].Vectors[0])
        }
    }

    @Fact
    public func FileStoreDoesNotPublishFailedDiskAppendToMemory() {
        let dir = Fixture.TempDir()
        let store = FileOutcomeStore.Open(dir, Tag(2))
        store.Add("first", "a", []float32{1, 0}, 2.0)
        using let held = FileStream(Path.Combine(dir, "cases.jsonl"), FileMode.Open, FileAccess.Read, FileShare.None)
        Assert.ThrowsAny[IOException](() -> store.Add("failed", "b", []float32{0, 1}, 4.0))
        Assert.Equal(1, store.Count)
        Assert.Equal(8L, FileInfo(Path.Combine(dir, "vectors.f32")).Length)
    }

    @Fact
    public func BoundedHeapTopKPreservesExactOrderingAndTieBreaking() {
        // InMemoryOutcomeStore.Search: smallest (distance, insertion position) wins.
        let store = InMemoryOutcomeStore(Tag(2))
        store.Add("p0", "a", []float32{0, 1}, 10.0)
        store.Add("p1", "a", []float32{0, -1}, 20.0)
        store.Add("p2", "a", []float32{1, 0}, 30.0)
        store.Add("p3", "a", []float32{0, 1}, 40.0)
        store.Add("p4", "a", []float32{-1, 0}, 50.0)
        let hits = store.Search([][]float32{[]float32{1, 0}}, []string{"a"}, 3, nil, false)["a"][0]
        Assert.Equal(3, hits.Length)
        Assert.Equal("p2", hits[0].Id)
        Assert.Equal("p0", hits[1].Id)
        Assert.Equal("p1", hits[2].Id)

        // ComputeMemoryPolicy pooled baseline: ties keep earlier option/case order.
        store.Add("q0", "b", []float32{0, 1}, 100.0)
        store.Add("q1", "b", []float32{0, -1}, 200.0)
        let policy = OutcomeHeads.ComputeMemoryPolicy(store, [][]float32{[]float32{1, 0}}, []string{"a", "b"}, 2)
        // Distances for option a: p2(0, 30), p0(2, 10); option b: q0(2, 100), q1(2, 200). Top-2 = p2(30) + p0(10) -> mean 20.
        Assert.Equal(20.0, policy.Baseline[0], 10)

        // NearestReference: largest (cosine score, index) wins on ties.
        let service = DecisionService(HeadBundle.Heuristic(2), DeterministicEmbedder(2))
        let rows = [][]float32{[]float32{0, 1}, []float32{0, -1}, []float32{1, 0}, []float32{0, 1}, []float32{-1, 0}}
        let ids = []string{"r0", "r1", "r2", "r3", "r4"}
        let outcomes = Js.Parse("[\"east\",\"west\",\"east\",\"west\",\"east\"]")
        let indexHandle = service.RegisterIndex(Js.FromMatrix(rows), Js.FromStrings(ids), outcomes)
        let req = Js.Parse(
            "{\"state\":[1,0],\"questions\":{\"q\":{\"type\":\"NearestReference\",\"index_ref\":\"$indexHandle\",\"k\":3}}}"
        )
        let ans = service.Decide(req)["answers"]!!["q"]!!
        let ev = Js.Arr(ans["evidence_ids"])!!
        Assert.Equal(3, ev.Count)
        Assert.Equal("r2", Js.Str(ev[0]))
        Assert.Equal("r3", Js.Str(ev[1]))
        Assert.Equal("r1", Js.Str(ev[2]))
    }

    private func Tag(dims int32) VectorTag -> VectorTag(
        "experimental:test",
        "0123456789abcdef0123456789abcdef01234567",
        "unit",
        dims
    )

    private func State(tag VectorTag, v[]float32) JsonArray {
        let s = JsonObject()
        s["vector"] = Js.FromVector(v)
        s["tag"] = tag.ToJson()
        let a = JsonArray()
        a.Add(s)
        return a
    }

    private func Question(store string, k int32, minSupport int32 = 1) JsonObject {
        let q = JsonObject()
        q["type"] = "nearest_outcome"
        q["store"] = store
        q["options"] = Js.FromStrings([]string{"a", "b"})
        q["k"] = k
        q["min_support"] = minSupport
        let qs = JsonObject()
        qs["pick"] = q
        return qs
    }

    private func Seeded()(InMemoryOutcomeStore, VectorTag) {
        let tag = Tag(2)
        let store = InMemoryOutcomeStore(tag)
        store.Add("a1", "a", []float32{1, 0}, 1.0)
        store.Add("a2", "a", []float32{0.9f, 0.1f}, 3.0)
        store.Add("b1", "b", []float32{1, 0.05f}, 0.5)
        store.Add("b2", "b", []float32{0, 1}, 9.0)
        return (store, tag)
    }

    @Fact
    public func SignedRewardCancellationDoesNotReverseTheGreedyAnswer() {
        let tag = Tag(2)
        let store = InMemoryOutcomeStore(tag)
        let rewards = [16]float64
        rewards[0] = 1e20
        rewards[1] = 1.0
        rewards[8] = -1e20
        for i, reward in rewards {
            store.Add("a$i", "a", []float32{1, float32(i)}, reward)
        }
        store.Add("b", "b", []float32{1, 0}, 0.04)
        let service = OutcomeService()
        let handle = service.RegisterStore(store)
        let result = service.DecideBatch(State(tag, []float32{1, 0}), Question(handle, 16))
        let answer = result["results"]!![0]!!["answers"]!!["pick"]!!
        Assert.Equal("a", Js.Str(answer["answer"]))
        Assert.Equal(0.0625, Js.Num(answer["options"]!!["a"]!!["mean"])!!)
    }

    @Fact
    public func AdvantageWeightsRejectInvalidInputsAndEmptyTrainingSlices() {
        let y = []float64{1, 2}
        let split = []int32{0, 0}
        Assert.Throws[ArgumentException](() -> OutcomeHeads.AdvantageWeights(y, y, []int32{1, 2}))
        Assert.Throws[ArgumentException](() -> OutcomeHeads.AdvantageWeights(y, []float64{0}, split))
        Assert.Throws[ArgumentException](() -> OutcomeHeads.AdvantageWeights(y, y, split, "maximise"))
        Assert.Throws[ArgumentException](() -> OutcomeHeads.AdvantageWeights(y, y, split, clip: 0.0))
        Assert.Throws[ArgumentException](() -> OutcomeHeads.AdvantageWeights(y, []float64{0, Double.NaN}, split))
        Assert.Throws[ArgumentException](
            () -> OutcomeHeads.AdvantageWeights([]float64{Double.PositiveInfinity, 1}, y, split)
        )
    }

    @Fact
    public func DecideBatchReportsEvidenceStatsAndGreedyAnswer() {
        let (store, tag) = Seeded()
        let service = OutcomeService(1)
        let handle = service.RegisterStore(store)
        let out = service.DecideBatch(State(tag, []float32{1, 0}), Question(handle, 2), nil, Rng(3))
        let answer = out["results"]!![0]!!["answers"]!!["pick"]!!.AsObject()
        Assert.Equal("b", Js.Str(answer["answer"]))
        Assert.Equal("b", Js.Str(answer["action"]))
        Assert.Equal(1.0, Js.Num(answer["action_probability"])!!, 12)
        let a = answer["options"]!!["a"]!!
        Assert.Equal(2.0, Js.Num(a["mean"])!!, 12)
        Assert.Equal(1.0, Js.Num(a["spread"])!!, 12)
        Assert.Equal(2, Js.Int(a["count"])!!)
        Assert.Equal("a1", Js.Str(a["evidence_ids"]!![0]))
        let b = answer["options"]!!["b"]!!
        Assert.Equal(4.75, Js.Num(b["mean"])!!, 12)
        Assert.False(Js.Bool(answer["exploratory"])!!)
    }

    @Fact
    public func DecideBatchPreservesSpreadForAdjacentLargeOffsetRewards() {
        let tag = Tag(2)
        for offset in[]float64{1e16, 1e200, -1e16, -1e200} {
            let adjacent = if offset > 0.0 {
                Double.BitDecrement(offset)
            } else {
                Double.BitIncrement(offset)
            }
            let store = InMemoryOutcomeStore(tag)
            store.Add("lower", "a", []float32{1, 0}, adjacent)
            store.Add("upper", "a", []float32{1, 0.1f}, offset)
            let service = OutcomeService()
            let answer = service.DecideBatch(State(tag, []float32{1, 0}), Question(service.RegisterStore(store), 2))[
                "results"
            ]!![0]!!["answers"]!!["pick"]!!
            let expected = Math.Abs(offset - adjacent) / 2.0
            Assert.Equal(1.0, Js.Num(answer["options"]!!["a"]!!["spread"])!!/ expected, 12)
        }
    }

    @Fact
    public func MinimizeAndMinSupportChangeTheAnswer() {
        let (store, tag) = Seeded()
        let service = OutcomeService(1)
        let handle = service.RegisterStore(store)
        let near = service.DecideBatch(State(tag, []float32{1, 0}), Question(handle, 1, 1), nil, Rng(3))
        Assert.Equal("a", Js.Str(near["results"]!![0]!!["answers"]!!["pick"]!!["answer"]))
        let qs = Question(handle, 2, 1)
        qs["pick"]!!["goal"] = "minimize"
        let out = service.DecideBatch(State(tag, []float32{1, 0}), qs, nil, Rng(3))
        Assert.Equal("a", Js.Str(out["results"]!![0]!!["answers"]!!["pick"]!!["answer"]))
        let strict = service.DecideBatch(State(tag, []float32{1, 0}), Question(handle, 3, 3), nil, Rng(3))
        let answer = strict["results"]!![0]!!["answers"]!!["pick"]!!
        Assert.Equal("none", Js.Str(answer["answer"]))
        Assert.True(Js.Bool(answer["exploratory"])!!)
        Assert.Equal(0.5, Js.Num(answer["action_probability"])!!, 12)
    }

    @Fact
    public func ExplorationPropensityMixesUniformAndGreedy() {
        let (store, tag) = Seeded()
        let service = OutcomeService(1)
        let handle = service.RegisterStore(store)
        let out = service.DecideBatch(State(tag, []float32{1, 0}), Question(handle, 2), []float64{0.2}, Rng(5))
        let answer = out["results"]!![0]!!["answers"]!!["pick"]!!
        let expected = if Js.Str(answer["action"]) == "b" {
            0.1 + 0.8
        } else {
            0.1
        }
        Assert.Equal(expected, Js.Num(answer["action_probability"])!!, 12)
    }

    @Fact
    public func TagMismatchAndBadInputAreContractErrors() {
        let (store, _) = Seeded()
        let service = OutcomeService(1)
        let handle = service.RegisterStore(store)
        let other = VectorTag("experimental:other", "0123456789abcdef0123456789abcdef01234567", "unit", 2)
        let e = Assert.Throws[ContractError](
            () -> service.DecideBatch(State(other, []float32{1, 0}), Question(handle, 2))
        )
        Assert.Equal("outcome_request", e.Code)
        Assert.Throws[ContractError](() -> service.DecideBatch(State(Tag(2), []float32{0, 0}), Question(handle, 2)))
        Assert.Throws[ContractError](() -> service.DecideBatch(State(Tag(2), []float32{1, 0}), Question(handle, 0)))
    }

    @Fact
    public func FiltersAndExactMatchRestrictEvidence() {
        let tag = Tag(2)
        let store = InMemoryOutcomeStore(tag)
        let red = JsonObject()
        red["color"] = "red"
        store.Add("x", "a", []float32{1, 0}, 1.0, red)
        store.Add("y", "a", []float32{1, 0.01f}, 5.0)
        let filters = JsonObject()
        filters["color"] = "red"
        let found = store.Search([][]float32{[]float32{1, 0}}, []string{"a"}, 5, filters, false)
        Assert.Single(found["a"][0])
        Assert.Equal("x", found["a"][0][0].Id)
        let exact = store.Search([][]float32{[]float32{1, 0.01f}}, []string{"a"}, 5, nil, true)
        Assert.Single(exact["a"][0])
        Assert.Equal("y", exact["a"][0][0].Id)
    }

    @Fact
    public func FileStoreRoundTrips() {
        let dir = Fixture.TempDir()
        let tag = Tag(2)
        let store = FileOutcomeStore.Open(dir, tag)
        store.Add("c1", "a", []float32{1, 0}, 2.0)
        store.Add("c2", "b", []float32{0, 1}, 4.0)
        let reopened = FileOutcomeStore.Open(dir)
        Assert.Equal(2, reopened.Count)
        Assert.True(reopened.Tag.Equals(tag))
        let found = reopened.Search([][]float32{[]float32{0, 1}}, []string{"b"}, 1, nil, false)
        Assert.Equal("c2", found["b"][0][0].Id)
        Assert.Equal(4.0, found["b"][0][0].Outcome)
    }

    @Fact
    public func ChunkSplitUsesAllSlices() {
        let split = OutcomeHeads.ChunkSplit(640, 3)
        let counts = [3]int32
        for s in split {
            counts[s] += 1
        }
        Assert.Equal(384, counts[0])
        Assert.Equal(128, counts[1])
        Assert.Equal(128, counts[2])
    }

    @Fact
    public func SingleOptionOutcomeFamiliesTrainAndAnswerWithZeroCrossEntropy() {
        let tag = Tag(2)
        let store = InMemoryOutcomeStore(tag)
        for i in 0 ... 400 {
            store.Add("c$i", "only", []float32{1, float32(i % 3)}, 2.0)
        }
        let service = OutcomeService(1)
        let handle = service.RegisterStore(store)
        for objective in[]string{"bc", "awr"} {
            let summary = service.RegisterFamily(
                objective,
                handle,
                []string{"only"},
                objective: objective,
                rank: 2,
                maxEpochs: 1
            )
            let losses = summary["report"]!!["losses"]!!
            for split in[]string{"train", "early_stop", "report"} {
                Assert.Equal(0.0, Js.Num(losses[split])!!)
            }
            let questions = Js.Parse("{\"p\":{\"type\":\"nearest_outcome\",\"family\":\"$objective\"}}")!!.AsObject()
            let response = service.DecideBatch(State(tag, []float32{1, 0}), questions)
            Assert.Equal("only", Js.Str(response["results"]!![0]!!["answers"]!!["p"]!!["answer"]))
        }
    }

    @Fact
    public func CompiledHeadLearnsStorePolicyAndRoundTrips() {
        let tag = Tag(4)
        let store = InMemoryOutcomeStore(tag)
        let rng = Rng(11)
        for i in 0 ... 480 {
            let v = [4]float32
            for j in 0 ... 4 {
                v[j] = float32(rng.NextNormal())
            }
            let option = if i % 2 == 0 {
                "left"
            } else {
                "right"
            }
            // "left" pays when v[0] > 0, "right" pays otherwise.
            let good = (v[0] > 0) == (option == "left")
            store.Add(
                "c$i",
                option,
                v,
                if good {
                    1.0
                } else {
                    0.0
                }
            )
        }
        let service = OutcomeService(1)
        let handle = service.RegisterStore(store)
        let summary = service.RegisterFamily(
            "policy",
            handle,
            []string{"left", "right"},
            nil,
            "bc",
            7,
            false,
            nil,
            "maximize",
            0,
            nil,
            4,
            60,
            10,
            32,
            0.02,
            0.0
        )
        Assert.Equal(480, Js.Int(summary["cases"])!!)
        let agreement = Js.Num(summary["report"]!!["losses"]!!["report_agreement_with_labels"])!!
        Assert.True(agreement > 0.8, "agreement $agreement")
        let qs = JsonObject()
        let q = JsonObject()
        q["type"] = "nearest_outcome"
        q["family"] = "policy"
        qs["p"] = q
        let pos = service.DecideBatch(State(tag, []float32{2, 0, 0, 0}), qs, nil, Rng(1))
        Assert.Equal("left", Js.Str(pos["results"]!![0]!!["answers"]!!["p"]!!["answer"]))
        let neg = service.DecideBatch(State(tag, []float32{-2, 0, 0, 0}), qs, nil, Rng(1))
        Assert.Equal("right", Js.Str(neg["results"]!![0]!!["answers"]!!["p"]!!["answer"]))

        let dir = Fixture.TempDir()
        let sha = service.SaveFamily("policy", dir)
        let other = OutcomeService(2)
        Assert.Equal(sha, other.LoadFamily("copy", dir))
        Fixture.Close(
            service.HeadValues("policy", [][]float32{[]float32{1, 2, 3, 4}})[0],
            other.HeadValues("copy", [][]float32{[]float32{1, 2, 3, 4}})[0],
            1e-6
        )

        Assert.Throws[ContractError](
            () -> service.RegisterFamily(
                "tiny",
                service.RegisterStore(InMemoryOutcomeStore(tag)),
                []string{"left", "right"}
            )
        )
    }

    @Fact
    public func AnswerFromFamilyRejectsNonfiniteHeadScores() {
        let tag = Tag(4)
        let service = OutcomeService(1)
        for badBias in[]float64{Double.NaN, Double.PositiveInfinity} {
            let head = BilinearHead(4, 4, 2)
            head.Bias[0] = badBias
            let family = OutcomeHeadFamily(
                head,
                []string{"left", "right"},
                [][]float32{[]float32{1, 0, 0, 0}, []float32{0, 1, 0, 0}},
                tag,
                "bc",
                "maximize",
                JsonObject(),
                JsonObject()
            )
            service.AddFamily("bad", family)
            let qs = JsonObject()
            let q = JsonObject()
            q["type"] = "nearest_outcome"
            q["family"] = "bad"
            qs["p"] = q
            let err = Assert.Throws[ContractError](
                () -> service.DecideBatch(State(tag, []float32{1, 0, 0, 0}), qs, nil, Rng(1))
            )
            Assert.Equal("outcome_request", err.Code)
        }
    }

    @Fact
    public func BilinearHeadAndOutcomeHeadFamilyRejectMalformedAssetsAndBadWidths() {
        let head = BilinearHead(4, 3, 2)
        Assert.Throws[ArgumentException](() -> head.Project(head.Left, head.StateDimensions, []float32{1, 2}))

        let valid = SafeTensors.Parse(SafeTensors.Encode(head.ToTensors()))
        let missing = Dictionary[string, SafeTensor](valid)
        missing.Remove("bias")
        Assert.Throws[InvalidDataException](() -> BilinearHead.FromTensors(missing))

        let badRank = Dictionary[string, SafeTensor](valid)
        badRank["right.weight"] = SafeTensor("right.weight", []int64{3, 3}, [9]float32)
        Assert.Throws[InvalidDataException](() -> BilinearHead.FromTensors(badRank))

        let badNan = Dictionary[string, SafeTensor](valid)
        let leftNan = [head.Left.Length]float32
        leftNan[0] = Single.NaN
        badNan["left.weight"] = SafeTensor("left.weight", []int64{2, 4}, leftNan)
        Assert.Throws[InvalidDataException](() -> BilinearHead.FromTensors(badNan))

        let dir = Fixture.TempDir()
        try {
            SafeTensors.Write(Path.Combine(dir, "weights.safetensors"), head.ToTensors())
            File.WriteAllText(Path.Combine(dir, "family.json"), "{}")
            Assert.Throws[InvalidDataException](() -> OutcomeHeadFamily.Load(dir))
            File.WriteAllText(Path.Combine(dir, "family.json"), "{bad json")
            Assert.Throws[InvalidDataException](() -> OutcomeHeadFamily.Load(dir))

            // Single-option outcome families remain valid across Save/Load round-trips.
            let singleOption = OutcomeHeadFamily(
                head,
                []string{"only"},
                [][]float32{[]float32{1, 0, 0}},
                Tag(4),
                "bc",
                "maximize",
                JsonObject(),
                JsonObject()
            )
            singleOption.Save(dir)
            let reloaded = OutcomeHeadFamily.Load(dir)
            Assert.Single(reloaded.Options)
            Assert.Equal("only", reloaded.Options[0])
        } finally {
            Directory.Delete(dir, true)
        }

        // The spread is representable even though the unscaled squared deviations overflow.
        let (weights, tau) = OutcomeHeads.AdvantageWeights(
            []float64{-1e200, 1e200, -1e200, 1e200},
            []float64{0.0, 0.0, 0.0, 0.0},
            []int32{0, 0, 0, 0}
        )
        Assert.Equal(1e200, tau)
        Assert.Equal(float64(float32(Math.Exp(1.0))), weights[1])
        Assert.True(VectorMath.IsFinite64(weights))

        for offset in[]float64{1e16, 1e200, -1e16, -1e200} {
            let adjacent = if offset > 0.0 {
                Double.BitDecrement(offset)
            } else {
                Double.BitIncrement(offset)
            }
            let outcomes = []float64{adjacent, offset}
            let expectedTau = Math.Abs(offset - adjacent) / 2.0
            let (adjacentWeights, adjacentTau) = OutcomeHeads.AdvantageWeights(
                outcomes,
                []float64{offset, adjacent},
                []int32{0, 0}
            )
            Assert.Equal(1.0, adjacentTau / expectedTau, 12)
            for i in 0 ... outcomes.Length {
                let advantage = if i == 0 {
                    (adjacent - offset) / expectedTau
                } else {
                    (offset - adjacent) / expectedTau
                }
                Assert.Equal(float64(float32(Math.Exp(advantage))), adjacentWeights[i], 12)
            }
        }
    }

    @Fact
    public func OutcomeStoreExportDetachesVectorsSearchValidatesInputsAndWarmStartChecksOptionValues() {
        let tag = Tag(4)
        let store = InMemoryOutcomeStore(tag)
        store.Add("c1", "a", []float32{1, 0, 0, 0}, 1.0)
        // Mutating exported vectors must not corrupt the store's live data (use exactMatch: false so Search reads live vectors).
        let exported = store.Export()
        exported["a"].Vectors[0][0] = -999.0f
        let found = store.Search([][]float32{[]float32{1, 0, 0, 0}}, []string{"a"}, 1, nil, false)
        Assert.Single(found["a"][0])
        Assert.Equal(0.0, found["a"][0][0].Distance, 9)

        // Search rejects k < 0, returns empty for k == 0 (even with exactMatch), and rejects bad query vectors.
        Assert.Throws[ArgumentOutOfRangeException](
            () -> store.Search([][]float32{[]float32{1, 0, 0, 0}}, []string{"a"}, -1, nil, false)
        )
        let zero = store.Search([][]float32{[]float32{1, 0, 0, 0}}, []string{"a"}, 0, nil, true)
        Assert.Empty(zero["a"][0])
        Assert.Equal(
            "outcome_query",
            Assert.Throws[ContractError](() -> store.Search([][]float32{[]float32{1, 0}}, []string{"a"}, 1, nil, false))
                .Code
        )
        Assert.Equal(
            "outcome_query",
            Assert.Throws[ContractError](
                () -> store.Search([][]float32{[]float32{Single.NaN, 0, 0, 0}}, []string{"a"}, 1, nil, false)
            )
                .Code
        )

        // FileOutcomeStore.Load repairs semantically invalid JSON case lines to the consistent prefix.
        let dir = Fixture.TempDir()
        try {
            let fileStore = FileOutcomeStore.Open(dir, tag)
            fileStore.Add("good", "a", []float32{1, 0, 0, 0}, 0.8)
            File.AppendAllText(Path.Combine(dir, "cases.jsonl"), "{\"id\":\"\",\"option\":\"a\",\"outcome\":1.0}\n")
            let extraVec = [16]byte
            using let vs = FileStream(Path.Combine(dir, "vectors.f32"), FileMode.Append, FileAccess.Write)
            vs.Write(extraVec, 0, extraVec.Length)
            vs.Flush(true)
            vs.Dispose()
            let reopened = FileOutcomeStore.Open(dir, tag)
            Assert.Equal(1, reopened.Count)
        } finally {
            Directory.Delete(dir, true)
        }

        // warm_start must reject differing option vector values or differing state dimensions before k-NN labeling.
        let service = OutcomeService(1)
        let handle = service.RegisterStore(store)
        let baseHead = BilinearHead(4, 4, 2)
        let baseFamily = OutcomeHeadFamily(
            baseHead,
            []string{"a", "b"},
            [][]float32{[]float32{1, 0, 0, 0}, []float32{0, 1, 0, 0}},
            tag,
            "bc",
            "maximize",
            JsonObject(),
            JsonObject()
        )
        service.AddFamily("base", baseFamily)
        Assert.Equal(
            "outcome_request",
            Assert.Throws[ContractError](
                () -> service.RegisterFamily(
                    "next",
                    handle,
                    []string{"a", "b"},
                    [][]float32{[]float32{0, 0, 1, 0}, []float32{0, 0, 0, 1}},
                    warmStart: "base",
                    rank: 2
                )
            )
                .Code
        )
        let wrongDimHead = BilinearHead(3, 4, 2)
        let wrongDimFamily = OutcomeHeadFamily(
            wrongDimHead,
            []string{"a", "b"},
            [][]float32{[]float32{1, 0, 0, 0}, []float32{0, 1, 0, 0}},
            Tag(3),
            "bc",
            "maximize",
            JsonObject(),
            JsonObject()
        )
        service.AddFamily("wrongdim", wrongDimFamily)
        Assert.Equal(
            "outcome_request",
            Assert.Throws[ContractError](
                () -> service.RegisterFamily(
                    "next2",
                    handle,
                    []string{"a", "b"},
                    [][]float32{[]float32{1, 0, 0, 0}, []float32{0, 1, 0, 0}},
                    warmStart: "wrongdim",
                    rank: 2
                )
            )
                .Code
        )
    }
}
