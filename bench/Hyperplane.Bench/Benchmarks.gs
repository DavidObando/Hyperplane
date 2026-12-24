package Hyperplane.Bench

import Hyperplane
import System
import System.Collections.Generic
import System.Diagnostics
import System.IO
import System.Linq
import System.Runtime.InteropServices
import System.Text.Json.Nodes
import System.Threading
import System.Threading.Tasks

// One timed benchmark: wall-clock statistics over the timed iterations plus an optional work count for rates.
public data class BenchRow(
    Suite string,
    Name string,
    Size string,
    MeanMs float64,
    P50Ms float64,
    MinMs float64,
    Work float64,
    Unit string,
    Bytes float64
)

// Headless benchmarks over synthetic clustered unit vectors. Nothing is downloaded; the generic head has random
// weights, so the numbers measure cost, not accuracy.
public shared class Benchmarks {
    private func Elapsed(start int64) float64 -> float64(Stopwatch.GetTimestamp() - start) * 1000.0 / float64(
        Stopwatch.Frequency
    )

    // Runs `action` warmup times untimed, then `iterations` times timed. `work` is units per iteration (rows, ...).
    private func Measure(
        rows List[BenchRow],
        suite string,
        name string,
        size string,
        warmup int32,
        iterations int32,
        work float64,
        unit string,
        action Action
    ) {
        for _ in 0 ... warmup {
            action()
        }
        let samples = [iterations]float64
        let allocated = GC.GetAllocatedBytesForCurrentThread()
        for i in 0 ... iterations {
            let start = Stopwatch.GetTimestamp()
            action()
            samples[i] = Elapsed(start)
        }
        let sorted = samples.OrderBy(x -> x).ToArray()
        let bytes = float64(GC.GetAllocatedBytesForCurrentThread() - allocated) / float64(iterations)
        let row = BenchRow(
            suite,
            name,
            size,
            samples.Average(),
            sorted[(sorted.Length - 1) / 2],
            sorted[0],
            work,
            unit,
            bytes
        )
        rows.Add(row)
        Console.Error.WriteLine("  ${suite}/${name} [$size]: ${row.MeanMs:F3} ms")
    }

    private func Unit(rng Rng, dims int32)[]float32 {
        let v = [dims]float32
        for j in 0 ... dims {
            v[j] = float32(rng.NextNormal())
        }
        return VectorMath.Normalize(v)
    }

    // `count` unit vectors around `centers`, assigned round-robin; noise norm is about `spread`.
    private func Clustered(rng Rng, centers[][]float32, count int32, spread float64, offset int32 = 0)[][]float32 {
        let dims = centers[0].Length
        let sigma = spread / Math.Sqrt(float64(dims))
        let rows = [count][]float32
        for i in 0 ... count {
            let c = centers[(i + offset) % centers.Length]
            let v = [dims]float32
            for j in 0 ... dims {
                v[j] = c[j] + float32(rng.NextNormal() * sigma)
            }
            rows[i] = VectorMath.Normalize(v)
        }
        return rows
    }

    private func Centers(rng Rng, count int32, dims int32)[][]float32 {
        let centers = [count][]float32
        for i in 0 ... count {
            centers[i] = Unit(rng, dims)
        }
        return centers
    }

    private func Head(rng Rng, dims int32, hidden int32) CosineAbstentionHead {
        let head = CosineAbstentionHead(
            HeadBundle.BaselineTemperatureDefault,
            HeadBundle.BaselineNoneLogitDefault,
            dims,
            hidden
        )
        let scale = 1.0 / Math.Sqrt(float64(2 * dims))
        for i in 0 ... head.W1.Length {
            head.W1[i] = float32(rng.NextNormal() * scale)
        }
        for i in 0 ... hidden {
            head.B1[i] = float32(rng.NextNormal() * 0.01)
            head.W2[i] = float32(rng.NextNormal() / Math.Sqrt(float64(hidden)))
        }
        return head
    }

    private func Service(head CosineAbstentionHead) DecisionService {
        let bundle = HeadBundle(
            nil,
            head,
            HeadBundle.ChoiceTemperatureDefault,
            head.Temperature,
            HeadBundle.BaselineNoneLogitDefault,
            false
        )
        return DecisionService(bundle, DeterministicEmbedder(head.Dimensions))
    }

    private func Ids(count int32) JsonArray -> Js.FromStrings(Enumerable.Range(0, count).Select(i -> "r$i"))

    private func OptionsJson(labels[]string, vectors[][]float32) JsonArray {
        let options = JsonArray()
        for i in 0 ... labels.Length {
            let o = JsonObject()
            o["label"] = labels[i]
            o["vector"] = Js.FromVector(vectors[i])
            Js.Add(options, o)
        }
        return options
    }

    private func Geometric(o BenchOptions, rows List[BenchRow]) {
        let rng = Rng(o.Seed)
        let d = o.Dimensions
        let centers = Centers(rng, o.Clusters, d)
        let service = Service(Head(Rng(o.Seed + 1), d, 1))

        let references = Clustered(rng, centers, o.References, 0.6)
        let outcomes = Js.FromStrings(Enumerable.Range(0, o.References).Select(i -> "c${i % o.Clusters}"))
        let vectors = Js.FromMatrix(references)
        let ids = Ids(o.References)
        var handle = ""
        Measure(
            rows,
            "geometric",
            "register_index (JSON)",
            "${o.References}×$d",
            0,
            Math.Min(o.Iterations, 3),
            float64(o.References),
            "rows",
            () -> {
                handle = service.RegisterIndex(vectors, ids, outcomes)
            }
        )
        let probe = Clustered(rng, centers, 1, 0.6)[0]
        let question = JsonObject()
        question["type"] = "NearestReference"
        question["index_ref"] = handle
        question["k"] = 5
        let state = JsonObject()
        state["vector"] = Js.FromVector(probe)
        let questions = JsonObject()
        questions["near"] = question
        let request = JsonObject()
        request["state"] = state
        request["questions"] = questions
        Measure(
            rows,
            "geometric",
            "nearest_reference (Decide)",
            "${o.References} refs",
            o.Warmup,
            o.Iterations,
            float64(o.References),
            "refs",
            () -> {
                service.Decide(request)
            }
        )

        let members = Clustered(rng, centers[.. 1], o.Members, 0.6)
        let candidate = Clustered(rng, centers[.. 1], 1, 0.6)[0]
        Measure(
            rows,
            "geometric",
            "set_membership (SpaceOps)",
            "${o.Members} members",
            o.Warmup,
            o.Iterations,
            float64(o.Members),
            "members",
            () -> {
                SpaceOps.Membership(candidate, members)
            }
        )
        let few = members[.. Math.Min(o.Members, 256)]
        Measure(
            rows,
            "geometric",
            "odd_one_out knn5 (SpaceOps)",
            "${few.Length} rows",
            o.Warmup,
            o.Iterations,
            float64(few.Length),
            "rows",
            () -> {
                SpaceOps.KnnOutlierScores(few, 5)
            }
        )

        let a = Clustered(rng, centers, o.Population, 0.6)
        let b = Clustered(rng, centers, o.Population, 0.6, 1)
        Measure(
            rows,
            "geometric",
            "population_shift (SpaceOps)",
            "2×${o.Population}, ${o.Permutations} perms",
            o.Warmup,
            o.Iterations,
            float64(2 * o.Population),
            "rows",
            () -> {
                SpaceOps.PopulationShift(a, b, 1.0, o.Permutations)
            }
        )
    }

    private func HeadSuite(o BenchOptions, rows List[BenchRow]) {
        let rng = Rng(o.Seed + 2)
        let d = o.Dimensions
        let head = Head(rng, d, o.Hidden)
        let service = Service(head)
        let centers = Centers(rng, o.Options, d)
        let question = Unit(rng, d)
        let labels = Enumerable.Range(0, o.Options).Select(i -> "option$i").ToArray()
        let states = Clustered(rng, centers, o.Rows, 0.8)
        let size = "d=$d h=${o.Hidden} k=${o.Options}"

        Measure(
            rows,
            "head",
            "prepare question",
            size,
            o.Warmup,
            o.Iterations,
            1.0,
            "",
            () -> {
                head.Prepare(question, centers)
            }
        )
        let prepared = head.Prepare(question, centers)
        Measure(
            rows,
            "head",
            "logits_batch (PreparedQuestion)",
            "${o.Rows} rows, $size",
            o.Warmup,
            o.Iterations,
            float64(o.Rows),
            "rows",
            () -> {
                prepared.LogitsBatch(states)
            }
        )

        let small = states[.. Math.Min(o.Rows, 512)]
        let smallHandle = service.RegisterIndex(Js.FromMatrix(small), Ids(small.Length))
        let indexApply = JsonObject()
        indexApply["type"] = "IndexApply"
        indexApply["instructions_vec"] = Js.FromVector(question)
        indexApply["options"] = OptionsJson(labels, centers)
        let state = JsonObject()
        state["index_ref"] = smallHandle
        let questions = JsonObject()
        questions["apply"] = indexApply
        let request = JsonObject()
        request["state"] = state
        request["questions"] = questions
        Measure(
            rows,
            "head",
            "index_apply (Decide)",
            "${small.Length} rows, $size",
            o.Warmup,
            o.Iterations,
            float64(small.Length),
            "rows",
            () -> {
                service.Decide(request)
            }
        )

        let handle = service.RegisterIndex(Js.FromMatrix(states), Ids(o.Rows))
        let registered = JsonObject()
        registered["type"] = "IndexApply"
        registered["instructions_vec"] = Js.FromVector(question)
        registered["options"] = OptionsJson(labels, centers)
        let reference = service.RegisterQuestion(registered)
        let stream = JsonObject()
        stream["question_ref"] = reference
        stream["batch_size"] = 1024
        Measure(
            rows,
            "head",
            "stream_index NDJSON (StreamIndex)",
            "${o.Rows} rows, $size",
            o.Warmup,
            o.Iterations,
            float64(o.Rows),
            "rows",
            () -> {
                var bytes = 0L
                for line in service.StreamIndex(handle, stream) {
                    bytes += int64(line.Length)
                }
            }
        )
    }

    private func Family(o BenchOptions, rows List[BenchRow]) {
        let rng = Rng(o.Seed + 3)
        let d = o.Dimensions
        let tag = VectorTag("experimental:bench", "0123456789abcdef0123456789abcdef01234567", "unit", d)
        let centers = Centers(rng, o.FitClasses, d)
        let states = Clustered(rng, centers, o.FitRows, 1.0)
        let x = states.Select(r -> r.Select(v -> float64(v)).ToArray()).ToArray()
        let y = Enumerable.Range(0, o.FitRows).Select(i -> i % o.FitClasses).ToArray()
        let names = Enumerable.Range(0, o.FitClasses).Select(i -> "class$i").ToArray()
        let target = [o.FitRows]float64
        let w = Unit(rng, d)
        for i in 0 ... o.FitRows {
            target[i] = 10.0 * VectorMath.Dot(states[i], w) + rng.NextNormal() * 0.1
        }
        let size = "${o.FitRows}×$d"
        // Fits are timed without warmup except the cheap linear fit, which also warms the shared numerics.
        Measure(
            rows,
            "family",
            "linear choice fit (C=1)",
            "$size, ${o.FitClasses} classes, ${o.Folds}-fold",
            Math.Min(o.Warmup, 1),
            o.FitIterations,
            float64(o.FitRows),
            "rows",
            () -> {
                LinearChoiceFamily.Fit(
                    "bench",
                    tag,
                    x,
                    y,
                    names,
                    centers,
                    0,
                    nil,
                    nil,
                    o.Folds,
                    nil,
                    nil,
                    []float64{1.0}
                )
            }
        )
        Measure(
            rows,
            "family",
            "linear choice fit (C grid ×5)",
            "$size, ${o.FitClasses} classes, ${o.Folds}-fold",
            0,
            o.FitIterations,
            float64(o.FitRows),
            "rows",
            () -> {
                LinearChoiceFamily.Fit("bench", tag, x, y, names, centers, 0, nil, nil, o.Folds)
            }
        )
        Measure(
            rows,
            "family",
            "ridge regression fit",
            "$size, ${o.Folds}-fold ×3",
            0,
            o.FitIterations,
            float64(o.FitRows),
            "rows",
            () -> {
                RegressionFamily.Fit("bench", tag, x, target, "ridge", 0, nil, o.Folds)
            }
        )
        Measure(
            rows,
            "family",
            "kernel ridge regression fit",
            "$size, ${o.Folds}-fold ×3",
            0,
            o.FitIterations,
            float64(o.FitRows),
            "rows",
            () -> {
                RegressionFamily.Fit("bench", tag, x, target, "kernel_ridge", 0, nil, o.Folds)
            }
        )
    }

    private func FamilyDecide(o BenchOptions, rows List[BenchRow]) {
        let rng = Rng(o.Seed + 4)
        let d = o.Dimensions
        let service = Service(Head(Rng(o.Seed + 5), d, 1))
        let centers = Centers(rng, o.FitClasses, d)
        let states = Clustered(rng, centers, o.FitRows, 1.0)
        let x = states.Select(r -> r.Select(v -> float64(v)).ToArray()).ToArray()
        let y = Enumerable.Range(0, o.FitRows).Select(i -> i % o.FitClasses).ToArray()
        let labels = Enumerable.Range(0, o.FitClasses).Select(i -> "class$i").ToArray()
        let family = LinearChoiceFamily.Fit(
            "bench",
            service.TextTag,
            x,
            y,
            labels,
            centers,
            0,
            nil,
            nil,
            o.Folds,
            nil,
            nil,
            []float64{1.0}
        )
        service.CommitFamily(family)

        let question = JsonObject()
        question["type"] = "Choice"
        question["family"] = "bench"
        question["instructions_vec"] = Js.FromVector(Unit(rng, d))
        question["options"] = OptionsJson(labels, centers)
        let reference = service.RegisterQuestion(question)
        let named = JsonObject()
        named["q"] = Js.Clone(question)
        let request = JsonObject()
        let state = Clustered(rng, centers, 1, 1.0)[0]
        request["state"] = Js.FromVector(state)
        request["questions"] = named
        let answer = service.Decide(request)["answers"]!!["q"]!!
        if family.Identity == nil || Js.Str(answer["scorer_type"]) != "family" || Js.Str(
            answer["family_provenance"]
        ) != "fitted" ||
            Js.Str(answer["family_identity"]) != family.Identity {
            throw InvalidOperationException("Benchmark did not select the fitted family")
        }
        let size = "d=$d, ${o.FitClasses} classes"
        Measure(
            rows,
            "family-decide",
            "inline Choice (Decide)",
            size,
            o.Warmup,
            o.Iterations,
            1.0,
            "decisions",
            () -> {
                service.Decide(request)
            }
        )
        let prepared = JsonObject()
        prepared["question_ref"] = reference
        named["q"] = prepared
        let preparedAnswer = service.Decide(request)["answers"]!!["q"]!!
        if Js.Str(preparedAnswer["scorer_type"]) != "family" || Js.Str(
            preparedAnswer["family_provenance"]
        ) != "fitted" ||
            Js.Str(preparedAnswer["family_identity"]) != family.Identity || Js.Write(
            preparedAnswer["probabilities"]
        ) != Js.Write(answer["probabilities"]) {
            throw InvalidOperationException("Prepared benchmark did not select the fitted family")
        }
        Measure(
            rows,
            "family-decide",
            "registered Choice (Decide)",
            size,
            o.Warmup,
            o.Iterations,
            1.0,
            "decisions",
            () -> {
                service.Decide(request)
            }
        )
        let typedAnswer = service.Decide(state, reference)["answers"]!!["q"]!!
        if Js.Write(typedAnswer) != Js.Write(preparedAnswer) {
            throw InvalidOperationException("Typed benchmark did not match the registered JSON decision")
        }
        Measure(
            rows,
            "family-decide",
            "typed Choice (Decide)",
            size,
            o.Warmup,
            o.Iterations,
            1.0,
            "decisions",
            () -> {
                service.Decide(state, reference)
            }
        )
        let vectorAnswer = service.DecideVector(state, reference)
        if vectorAnswer.Answer != Js.Str(preparedAnswer["answer"]) || vectorAnswer.ScorerIdentity != Js.Str(
            preparedAnswer["scorer_identity"]
        ) ||
            vectorAnswer.Confidence != Js.Num(preparedAnswer["confidence"]) {
            throw InvalidOperationException("Vector result did not match the registered JSON decision")
        }
        Measure(
            rows,
            "family-decide",
            "typed result (DecideVector)",
            size,
            o.Warmup,
            o.Iterations,
            1.0,
            "decisions",
            () -> {
                service.DecideVector(state, reference)
            }
        )
        let pointWeights = [3 * d]float64
        for i in 0 ... d {
            pointWeights[d + i] = float64(centers[0][i])
        }
        let pointwise = PointwiseFamily("pointwise-bench", service.TextTag, pointWeights, 0.0, 1.0, false, JsonObject())
        service.CommitFamily(pointwise)
        let count = Math.Min(o.Rows, 512)
        let rankQuestion = JsonObject()
        rankQuestion["type"] = "Rank"
        rankQuestion["family"] = "pointwise-bench"
        rankQuestion["context"] = Js.FromVector(Unit(rng, d))
        rankQuestion["ids"] = Ids(count)
        let rankNamed = JsonObject()
        rankNamed["q"] = rankQuestion
        let rankRequest = JsonObject()
        rankRequest["state"] = Js.FromMatrix(Clustered(rng, centers, count, 1.0))
        rankRequest["questions"] = rankNamed
        let rankAnswer = service.Decide(rankRequest)["answers"]!!["q"]!!
        if rankAnswer["rows"]!!.AsArray().Count != count || Js.Str(
            rankAnswer["family_identity"]
        ) != pointwise.Identity {
            throw InvalidOperationException("Benchmark did not select the pointwise family")
        }
        Measure(
            rows,
            "family-decide",
            "pointwise Rank (Decide)",
            "$count candidates, d=$d",
            o.Warmup,
            o.Iterations,
            float64(count),
            "rows",
            () -> {
                service.Decide(rankRequest)
            }
        )
    }

    // Each worker owns its request; all workers score the same question on one service.
    private func ConcurrentDecisions(o BenchOptions, rows List[BenchRow]) {
        let rng = Rng(o.Seed)
        let service = Service(Head(rng, o.Dimensions, o.Hidden))
        let options = Centers(rng, o.Options, o.Dimensions)
        let labels = Enumerable.Range(0, o.Options).Select(i -> "option$i").ToArray()
        let question = JsonObject()
        question["instructions_vec"] = Js.FromVector(Unit(rng, o.Dimensions))
        question["options"] = OptionsJson(labels, options)
        let reference = service.RegisterQuestion(question)
        let request = JsonObject()
        request["state"] = Js.FromVector(Unit(rng, o.Dimensions))
        let named = JsonObject()
        let prepared = JsonObject()
        prepared["question_ref"] = reference
        named["q"] = prepared
        request["questions"] = named
        let count = Math.Max(4, o.Rows) / 4 * 4
        for mode in[]string{"inline", "prepared"} {
            if mode == "inline" {
                named["q"] = question.DeepClone()
            } else {
                named["q"] = prepared
            }
            for workers in[]int32{1, 4} {
                let requests = [workers]JsonObject
                for i in 0 ... workers {
                    requests[i] = request.DeepClone().AsObject()
                }
                let size = "$workers threads, $count decisions, d=${o.Dimensions}, h=${o.Hidden}, k=${o.Options}"
                Measure(
                    rows,
                    "concurrency",
                    "$mode Choice (Decide)",
                    size,
                    o.Warmup,
                    o.Iterations,
                    float64(count),
                    "decisions",
                    () -> {
                        using let ready = CountdownEvent(workers)
                        using let start = ManualResetEventSlim(false)
                        let tasks = [workers]Task
                        for i in 0 ... workers {
                            let input = requests[i]
                            let action Action = () -> {
                                ready.Signal()
                                start.Wait()
                                for _ in 0 ... count / workers {
                                    service.Decide(input)
                                }
                            }
                            tasks[i] = Task.Factory.StartNew(
                                action,
                                CancellationToken.None,
                                TaskCreationOptions.LongRunning,
                                TaskScheduler.Default
                            )
                        }
                        ready.Wait()
                        start.Set()
                        Task.WaitAll(tasks)
                    }
                )
            }
        }
    }

    private func Rate(row BenchRow) string {
        if row.Unit.Length == 0 || row.MeanMs <= 0 {
            return "—"
        }
        let perSecond = row.Work * 1000.0 / row.MeanMs
        return if perSecond >= 1e6 {
            "${perSecond / 1e6:F2} M ${row.Unit}/s"
        } else if perSecond >= 1e3 {
            "${perSecond / 1e3:F1} k ${row.Unit}/s"
        } else {
            "${perSecond:F1} ${row.Unit}/s"
        }
    }

    public func Cpu() string {
        try {
            if File.Exists("/proc/cpuinfo") {
                for line in File.ReadLines("/proc/cpuinfo") {
                    if line.StartsWith("model name") {
                        return line.Substring(line.IndexOf(':') + 1).Trim()
                    }
                }
            }
        } catch (e IOException) { }
        return RuntimeInformation.ProcessArchitecture.ToString()
    }

    public func Run(o BenchOptions, output TextWriter) {
        let rows = List[BenchRow]()
        let total = Stopwatch.StartNew()
        if o.Runs("geometric") {
            Geometric(o, rows)
        }
        if o.Runs("head") {
            HeadSuite(o, rows)
        }
        if o.Runs("family") {
            Family(o, rows)
        }
        if o.Runs("family-decide") {
            FamilyDecide(o, rows)
        }
        if o.Runs("concurrency") {
            ConcurrentDecisions(o, rows)
        }
        output.WriteLine("## Hyperplane benchmarks")
        output.WriteLine()
        output.WriteLine("- CPU: ${Cpu()} (${Environment.ProcessorCount} logical cores)")
        output.WriteLine(
            "- Runtime: .NET ${Environment.Version} on ${RuntimeInformation.OSDescription} (${RuntimeInformation.ProcessArchitecture})"
        )
        output.WriteLine(
            "- Data: synthetic clustered unit vectors, d=${o.Dimensions}, seed ${o.Seed}; warmup ${o.Warmup}, iterations ${o.Iterations} (fits ${o.FitIterations})"
        )
        output.WriteLine()
        output.WriteLine(
            "| Suite | Benchmark | Size | Mean ms | p50 ms | Min ms | Throughput | Bytes/op (calling thread) |"
        )
        output.WriteLine("|---|---|---|---:|---:|---:|---:|---:|")
        for r in rows {
            output.WriteLine(
                "| ${r.Suite} | ${r.Name} | ${r.Size} | ${r.MeanMs:F3} | ${r.P50Ms:F3} | ${r.MinMs:F3} | ${Rate(r)} | ${r.Bytes:F0} |"
            )
        }
        output.WriteLine()
        output.WriteLine("Total wall time: ${total.Elapsed.TotalSeconds:F1} s")
    }
}
