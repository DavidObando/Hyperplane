package Hyperplane.Tests

import Cider
import Hyperplane
import Hyperplane.Cider
import System
import System.Threading
import Xunit

public class VectorDecisionTests {
    @Fact
    public func MediaReaderChecksTheJointSpaceAndEncoderOutput() {
        let profile = EmbedderProfile("experimental:joint", "joint", String('a', 40), 2, "v1")
        let service = DecisionService(profile: profile)
        let handle = service.RegisterVectorQuestion(
            []float32{1, 1},
            []VectorOption{VectorOption("a", []float32{1, 0}), VectorOption("b", []float32{0, 1})}
        )
        let input = MediaInput("image/png", ReadOnlyMemory[byte]([]byte{1, 2}))
        let reader = MediaReader(profile, (_, _) -> []float32{3, 0})
        Assert.Equal("a", reader.Decide(service, input, handle).Answer)
        let other = DecisionService(profile: profile.copy(Prompt: "v2"))
        Assert.Throws[ContractError](() -> reader.Decide(other, input, handle))
        Assert.Throws[ContractError](() -> MediaReader(profile, (_, _) -> []float32{0, 0}).Embed(input))
    }

    @Fact
    public func RegisteredVectorDecisionsMatchWireAnswers() {
        let service = DecisionService(embedder: DeterministicEmbedder(2))
        let options = []VectorOption{VectorOption("a", []float32{1, 0}), VectorOption("b", []float32{0, 1})}
        for kind in[]VectorQuestionKind{VectorQuestionKind.Choice, VectorQuestionKind.Score, VectorQuestionKind.Noul} {
            let handle = service.RegisterVectorQuestion([]float32{1, 1}, options, kind)
            let state = []float32{0.6F, 0.8F}
            let answer = service.DecideVector(state, handle)
            let wire = service.Decide(state, handle)["answers"]!!["q"]!!
            Assert.Equal(Js.Str(wire["answer"]), answer.Answer)
            Assert.Equal(Js.Num(wire["confidence"])!!, answer.Confidence)
            Assert.Equal(Js.Bool(wire["calibrated"])!!, answer.Calibrated)
            Assert.Equal(Js.Str(wire["scorer_identity"]), answer.ScorerIdentity)
            Assert.Equal(Js.Num(wire["probabilities"]!!["none"])!!, answer.NoneProbability)
            Assert.Equal(Js.Num(wire["expected_score"]), answer.ExpectedScore)
        }
    }

    @Fact
    public func NoulRetainsOptionMassAtLargeLogitOffsets() {
        let service = DecisionService(embedder: DeterministicEmbedder(8))
        let family = TestBadLogitFamily(service.TextTag, []float64{1e16, 1e16, 1e16})
        service.CommitFamily(family)
        let x = family.OptionVectors[0]
        let options = []VectorOption{VectorOption("a", x), VectorOption("b", family.OptionVectors[1])}
        let handle = service.RegisterVectorQuestion(x, options, VectorQuestionKind.Noul, family.Name)
        let answer = service.DecideVector(x, handle)
        Assert.Equal("in_scope", answer.Answer)
        Assert.Equal(1.0 / 3.0, answer.NoneProbability, 14)
        Assert.Equal("in_scope", Js.Str(service.Decide(x, handle)["answers"]!!["q"]!!["answer"]))
    }

    @Fact
    public func TypedPlanRebindsAfterOnlinePublicationAndDeletion() {
        let s = DecisionService(embedder: DeterministicEmbedder(2))
        let x = []float32{1, 0}
        let y = []float32{0, 1}
        let options = []VectorOption{VectorOption("a", x), VectorOption("b", y)}
        let handle = s.RegisterVectorQuestion(x, options, family: "route")
        Assert.Equal("a", s.DecideVector(x, handle).Answer)
        let trainer = OnlineChoiceTrainer("route", s.TextTag, []string{"a", "b"}, [][]float32{x, y})
        trainer.Update(x, "b")
        s.CommitFamily(trainer.Snapshot().ToFamily())
        let answer = s.DecideVector(x, handle)
        Assert.Equal("b", answer.Answer)
        Assert.Equal("family", answer.ScorerType)
        Assert.True(s.DecideVector(x, handle, 1.0).Abstained)
        s.DeleteFamily("route")
        Assert.Equal("generic", s.DecideVector(x, handle).ScorerType)
        Assert.Throws[ContractError](() -> s.DecideVector(x, handle, Double.NaN))
        Assert.Throws[ContractError](() -> s.DecideVector([]float32{0, 0}, handle))
    }

    @Fact
    public async func HybridEscalationUsesOnlyShortlistedOptions() {
        let service = DecisionService(embedder: DeterministicEmbedder(16))
        let backend = DeterministicLogitBackend()
        let client = DecisionClient(backend, "test")
        let names = []RouteOption{
            RouteOption("billing", "duplicate charge"),
            RouteOption("support", "webhook outage"),
            RouteOption("sales", "upgrade pricing")
        }
        let router = HybridRouter(service, client, "Route this ticket", names, 2)
        let input = names[0].Description
        let state = service.Embed([]string{input})[0]
        let direct = await router.RouteAsync(input, state, 0.0)
        Assert.False(direct.Escalated)
        Assert.Null(backend.LastPlannedBatch)
        let escalated = await router.RouteAsync(input, state, 1.0)
        Assert.True(escalated.Escalated)
        Assert.Equal(2, escalated.Shortlist.Length)
        Assert.Contains(escalated.Label, escalated.Shortlist)
        Assert.Equal(2, backend.LastPlannedBatch!!.Branches[0].Labels.Length)
        using let canceled = CancellationTokenSource()
        canceled.Cancel()
        await Assert.ThrowsAnyAsync[OperationCanceledException](
            () -> router.RouteAsync(input, state, 1.0, canceled.Token)
        )
    }
}
