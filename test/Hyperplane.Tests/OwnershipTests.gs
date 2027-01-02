package Hyperplane.Tests

import Hyperplane
import System
import System.Text.Json.Nodes
import Xunit

public class OwnershipTests {
    @Fact
    public async func DefaultCacheDoesNotExposeSharedVectors() {
        let reader = DeterministicEmbedder(4)
        let cache = CachedEmbedder(reader)
        let input = []string{"a", "a"}
        let expected = reader.Embed(input)[0]
        let rows = cache.Embed(input)
        rows[0][0] = 123.0F
        Assert.Equal(expected, rows[1])
        let asyncRows = await cache.EmbedAsync(input)
        Assert.Equal(expected, asyncRows[0])
        asyncRows[0][0] = 456.0F
        let info = cache.EmbedWithInfo(input)
        Assert.Equal(expected, info[0].Vector)
        info[0].Vector[0] = 789.0F
        let asyncInfo = await cache.EmbedWithInfoAsync(input)
        Assert.Equal(expected, asyncInfo[0].Vector)
        asyncInfo[0].Vector[0] = -123.0F
        Assert.Equal(expected, cache.ReadOnlyRows(input)[0].ToArray())
        Assert.Equal(1L, cache.Misses)
    }

    @Fact
    public func OutcomeFamiliesAreDetachedOnPublicationAndRetrieval() {
        let service = OutcomeService()
        let head = BilinearHead(2, 2, 1)
        head.Left[0] = 1
        head.Right[0] = 1
        let labels = []string{"a", "b"}
        let rows = [][]float32{[]float32{1, 0}, []float32{0, 1}}
        let tag = VectorTag("experimental:demo", String('a', 40), "features", 2)
        let f = OutcomeHeadFamily(head, labels, rows, tag, "bc", "maximize", JsonObject(), JsonObject())
        service.AddFamily("test", f)
        head.Left[0] = 7
        labels[0] = "other"
        rows[0][0] = -1
        f.Report["changed"] = true
        let copy = service.Family("test")
        copy.Head.Right[0] = 2
        copy.OptionVectors[0][0] = 3
        copy.MemoryQuestion["changed"] = true
        let retained = service.Family("test")
        Assert.Equal("a", retained.Options[0])
        Assert.False(retained.Report.ContainsKey("changed"))
        Assert.False(retained.MemoryQuestion.ContainsKey("changed"))
        Assert.Equal(1.0, service.HeadValues("test", [][]float32{[]float32{1, 0}})[0][0])
    }

    @Fact
    public func FiniteRewardsDoNotOverflowIntermediateSumsAndSquares() {
        Assert.Equal(Double.MaxValue, Prob.Mean([]float64{Double.MaxValue, Double.MaxValue}))
        Assert.Equal(0.0, Prob.Mean([]float64{1e308, 1e308, -1e308, -1e308}))
        Assert.Equal(1e200, Prob.Std([]float64{1e200, -1e200}))
        Assert.Equal(1e-200, Prob.Std([]float64{1e-200, -1e-200}))
        for offset in[]float64{1e16, 1e200, -1e16, -1e200} {
            let adjacent = if offset > 0.0 {
                Double.BitDecrement(offset)
            } else {
                Double.BitIncrement(offset)
            }
            let expected = Math.Abs(offset - adjacent) / 2.0
            Assert.Equal(1.0, Prob.Std([]float64{adjacent, offset}) / expected, 12)
        }
    }
}
