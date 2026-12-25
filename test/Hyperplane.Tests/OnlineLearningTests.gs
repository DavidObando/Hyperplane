package Hyperplane.Tests

import Hyperplane
import System
import System.IO
import System.Text.Json.Nodes
import System.Threading
import Xunit

public class OnlineLearningTests {
    private let tag VectorTag = VectorTag("experimental:online", "0123456789abcdef0123456789abcdef01234567", "text", 2)
    private let x[]float32 = []float32{1, 0}
    private let y[]float32 = []float32{0, 1}

    private func Trainer() OnlineChoiceTrainer -> OnlineChoiceTrainer(
        "route",
        tag,
        []string{"a", "b"},
        [][]float32{x, y},
        0.25
    )

    @Fact
    public func OneStepIsNormalizedSoftmaxAndSnapshotsAreIsolated() {
        let labels = []string{"a", "b"}
        let options = [][]float32{[]float32{1, 0}, y}
        let trainer = OnlineChoiceTrainer("route", tag, labels, options, 0.25)
        labels[0] = "edited"
        options[0][0] = 7
        Assert.Throws[InvalidOperationException](() -> trainer.Snapshot())
        trainer.Update([]float32{3, 0}, "a")
        let first = trainer.Snapshot()
        let exported = first.ToFamily()
        Assert.Equal(1.0f, exported.OptionVectors[0][0])
        Assert.Equal(0.125, exported.W[0][0], 12)
        Assert.Equal(-0.125, exported.B[1], 12)
        exported.W[0][0] = 99.0
        exported.Labels[0] = "edited"
        exported.Report.Clear()
        trainer.Update(x, "b")
        Assert.Equal(0.25, first.Bind().Logits(x)[0], 12)
        Assert.Equal(1L, OnlineChoiceTrainer.Resume(first.ToFamily()).Updates)
        Assert.True(trainer.Snapshot().Bind().Logits(x)[0] < 0.0)
    }

    @Fact
    public func RegisteredScorersRebindAndPersistedTrainingContinuesExactly() {
        let home = "online-test-" + Guid.NewGuid().ToString("N")
        let profile = EmbedderProfile(tag.Profile, "test", tag.Revision, 2, "")
        try {
            let service = DecisionService(home: home, profile: profile)
            let trainer = Trainer()
            trainer.Update(x, "a")
            service.CommitFamily(trainer.Snapshot().ToFamily())
            let question = Js.Parse(
                `{"type":"Choice","family":"route","instructions_vec":[1,0],"options":[{"label":"a","vector":[1,0]},{"label":"b","vector":[0,1]}]}`
            )!!.AsObject()
            let handle = service.RegisterQuestion(question)
            let before = service.Question(handle)!!.Scorer
            trainer.Update(x, "b")
            Assert.Equal(0, Prob.ArgMax(service.Question(handle)!!.Scorer.Logits(x)))
            let next = trainer.Snapshot().ToFamily()
            service.CommitFamily(next)
            Assert.Equal(0, Prob.ArgMax(before.Logits(x)))
            Assert.Equal(1, Prob.ArgMax(service.Question(handle)!!.Scorer.Logits(x)))
            Assert.False(next.Calibrated)
            Assert.Null(service.FamilyLineageHead("route"))
            let reopened = DecisionService(home: home, profile: profile)
            let loaded = (reopened.Family("route") as LinearChoiceFamily)!!
            Assert.Equal(next.Identity, loaded.Identity)
            Assert.Null(reopened.FamilyLineageHead("route"))
            Assert.True(Js.IsNull(loaded.Report["training_sha256"]))
            Assert.True(Js.IsNull(loaded.Report["reader_identity"]))
            let resumed = OnlineChoiceTrainer.Resume(loaded)
            loaded.B[0] += 0.1
            Assert.Throws[ContractError](() -> OnlineChoiceTrainer.Resume(loaded))
            next.Report["online"]!!["updates"] = 99
            Assert.Throws[ContractError](() -> OnlineChoiceTrainer.Resume(next))
            trainer.Update(y, "a")
            resumed.Update(y, "a")
            Assert.Equal(3L, resumed.Updates)
            Assert.Equal(trainer.Snapshot().ToFamily().Identity, resumed.Snapshot().ToFamily().Identity)
        } finally {
            if Directory.Exists(home) {
                Directory.Delete(home, true)
            }
        }
    }

    @Fact
    public func BadUpdatesLeaveTheModelIntact() {
        Assert.Throws[ContractError](() -> OnlineChoiceTrainer("route", tag, []string{"a", "a"}, [][]float32{x, y}))
        Assert.Throws[ArgumentOutOfRangeException](
            () -> OnlineChoiceTrainer("route", tag, []string{"a", "b"}, [][]float32{x, y}, Double.NaN)
        )
        let trainer = Trainer()
        trainer.Update(x, "a")
        let first = trainer.Snapshot().ToFamily()
        Assert.Throws[ContractError](() -> trainer.Update(x, "unknown"))
        Assert.Throws[ContractError](() -> trainer.Update([]float32{Single.NaN, 1}, "a"))
        Assert.Throws[ContractError](() -> trainer.Update([]float32{1}, "a"))
        Assert.Throws[ContractError](() -> trainer.Update([]float32{0, 0}, "a"))
        Assert.Equal(1L, trainer.Updates)
        Assert.Equal(first.Identity, trainer.Snapshot().ToFamily().Identity)
    }

    @Fact
    public func EvaluatesTheSampledActionNotTheGreedyAnswer() {
        let answer = Js.Parse(`{"answer":"a","action":"b","action_probability":0.25}`)!!.AsObject()
        let row = LoggedOutcome.FromAnswer(
            answer,
            3.0,
            action -> if action == "b" {
                0.75
            } else {
                0.0
            }
        )
        let estimate = OffPolicy.Estimate(
            []LoggedOutcome{LoggedOutcome("a", 0.5, -2.0, 0.5), row, LoggedOutcome("b", 0.25, 99.0, 0.0)}
        )
        Assert.Equal(7.0 / 3.0, estimate.Ips, 12)
        Assert.Equal(7.0 / 4.0, estimate.Snips, 12)
        Assert.Equal(16.0 / 10.0, estimate.EffectiveSampleSize, 12)
        Assert.Equal(2, estimate.PositiveWeightCount)
        let rare = OffPolicy.Estimate([]LoggedOutcome{LoggedOutcome("b", 1e-200, 1.0, 1.0)})
        Assert.Equal(1e200, rare.Ips)
        Assert.Equal(1.0, rare.Snips)
        Assert.Equal(1.0, rare.EffectiveSampleSize)
    }

    @Fact
    public func OffPolicyKeepsSmallWeightsWithLargeRewardsInEitherOrder() {
        let small = LoggedOutcome("a", 0.5, 1e200, 5e-201)
        let large = LoggedOutcome("b", 1e-200, 0.0, 1.0)
        for rows in[][]LoggedOutcome{[]LoggedOutcome{small, large}, []LoggedOutcome{large, small}} {
            let estimate = OffPolicy.Estimate(rows)
            Assert.Equal(0.5, estimate.Ips, 14)
            Assert.Equal(1.0, estimate.Snips / 1e-200, 14)
            Assert.Equal(1.0, estimate.EffectiveSampleSize)
        }
    }

    @Fact
    public func OffPolicyAveragesBeforeRestoringTheRewardScale() {
        let large = LoggedOutcome("a", 1.0, 1e308, 1.0)
        let estimate = OffPolicy.Estimate([]LoggedOutcome{large, large})
        Assert.Equal(1e308, estimate.Ips)
        Assert.Equal(1e308, estimate.Snips)
        Assert.Equal(2.0, estimate.EffectiveSampleSize)
    }

    @Fact
    public func OffPolicyPreservesResidualsAfterLargeSignedCancellation() {
        let positive = LoggedOutcome("a", 0.5, 1e308, 1.0)
        let negative = LoggedOutcome("b", 0.5, -1e308, 1.0)
        let residual = LoggedOutcome("c", 1.0, 3.0, 1.0)
        let estimate = OffPolicy.Estimate([]LoggedOutcome{positive, residual, negative})
        Assert.Equal(1.0, estimate.Ips, 14)
        Assert.Equal(0.6, estimate.Snips, 14)
        let cancelled = OffPolicy.Estimate([]LoggedOutcome{negative, positive})
        Assert.Equal(0.0, cancelled.Ips)
        Assert.Equal(0.0, cancelled.Snips)
    }

    @Fact
    public func OffPolicyRetainsNestedCancellationInEitherOrder() {
        let rewards = []float64{1e100, 1e60, 1, -1e60, -1e100, 0, 0, 0}
        let rows = [rewards.Length]LoggedOutcome
        for i, reward in rewards {
            rows[i] = LoggedOutcome("a", 1, reward, 1)
        }
        for _ in 0 ... 2 {
            let estimate = OffPolicy.Estimate(rows)
            Assert.Equal(0.125, estimate.Ips)
            Assert.Equal(0.125, estimate.Snips)
            Array.Reverse(rows)
        }
    }

    @Fact
    public func OffPolicyDistinguishesZeroFromUnderflow() {
        let zero = OffPolicy.Estimate([]LoggedOutcome{LoggedOutcome("a", 1.0, 0.0, 1.0)})
        Assert.Equal(0.0, zero.Ips)
        Assert.Equal(0.0, zero.Snips)
        let tiny = LoggedOutcome("a", 1.0, Double.Epsilon, 1.0)
        Assert.Equal(Double.Epsilon, OffPolicy.Estimate([]LoggedOutcome{tiny}).Ips)
        Assert.Throws[ArgumentException](
            () -> OffPolicy.Estimate([]LoggedOutcome{LoggedOutcome("a", 0.5, Double.Epsilon, 0.25)})
        )
        Assert.Throws[ArgumentException](
            () -> OffPolicy.Estimate(
                []LoggedOutcome{LoggedOutcome("a", 1.0, 1e308, 1.0), tiny, LoggedOutcome("b", 1.0, -1e308, 1.0)}
            )
        )
    }

    @Fact
    public func RejectsInvalidOrUnsupportedPolicyEstimates() {
        Assert.Throws[ArgumentException](() -> OffPolicy.Estimate([]LoggedOutcome{}))
        Assert.Throws[ArgumentException](() -> LoggedOutcome.FromAnswer(JsonObject(), 1.0, _ -> 0.5))
        for row in[]LoggedOutcome{
            LoggedOutcome("a", 0.0, 1.0, 1.0),
            LoggedOutcome("a", 0.5, 1.0, 1.1),
            LoggedOutcome("a", 1.0, 1.0, 0.2),
            LoggedOutcome("a", 0.5, 1.0, 0.0),
            LoggedOutcome("a", 0.5, Double.NaN, 1.0),
            LoggedOutcome("a", 0.5, 1.0, Double.PositiveInfinity),
            LoggedOutcome("a", Double.Epsilon, 1.0, 1.0),
            LoggedOutcome("a", 0.5, Double.MaxValue, 1.0)
        } {
            Assert.Throws[ArgumentException](() -> OffPolicy.Estimate([]LoggedOutcome{row}))
        }
    }

    @Fact
    public func DriftUsesOnlyTheLastWindowInArrivalOrderAndOwnsItsRows() {
        let reference = [][]float32{x, x, y}
        let buffered = []float32{1, 0}
        let monitor = PopulationDriftMonitor([][]float32{buffered, buffered, y}, 3)
        buffered[0] = 5
        monitor.Observe(buffered)
        monitor.Observe(y)
        Assert.Throws[InvalidOperationException](() -> monitor.Evaluate())
        Assert.Throws[ArgumentException](() -> monitor.Observe([]float32{1, Single.NaN}))
        Assert.False(monitor.Ready)
        monitor.Observe(buffered)
        monitor.Observe(x)
        buffered[0] = -3
        Assert.Equal(3, monitor.Count)
        let expected = SpaceOps.PopulationShift(reference, [][]float32{y, []float32{5, 0}, x}, 0.7, 39, 9)
        Assert.Equal(expected, monitor.Evaluate(0.7, 39, 9))
        Assert.Throws[OperationCanceledException](() -> monitor.Evaluate(cancellationToken: CancellationToken(true)))
        monitor.Reset()
        Assert.False(monitor.Ready)
        Assert.Throws[ArgumentException](() -> PopulationDriftMonitor(reference, 513))
    }
}
