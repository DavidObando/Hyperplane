package Hyperplane.Tests

import Hyperplane
import System
import System.IO
import Xunit

public class HeadTests {
    private func TinyHead() CosineAbstentionHead -> CosineAbstentionHead.FromTensors(SafeTensors.Read(Fixture.Path("tiny_head.safetensors")))

    @Fact
    public func PreparedQuestionMatchesTorchLogitsAndProbabilities() {
        let f = Fixture.Load("tiny_head.json")
        let head = TinyHead()
        Assert.Equal(8, head.Dimensions)
        Assert.Equal(6, head.Hidden)
        let prepared = head.Prepare(Fixture.Vec(f["question"]), Fixture.Mat(f["options"]), 1.3)
        let expectedOptions = Fixture.Mat64(f["prepared_options"])
        for i in 0 ... expectedOptions.Length {
            Fixture.Close(expectedOptions[i], VectorMath.ToFloat64(prepared.Options[i]), 1e-6)
        }
        let states = Fixture.Mat(f["states"])
        let logits = Fixture.Mat64(f["logits"])
        let probabilities = Fixture.Mat64(f["probabilities"])
        let actual = prepared.Probabilities(states)
        for r in 0 ... states.Length {
            Fixture.Close(logits[r], prepared.Logits(states[r]), 1e-5)
            Fixture.Close(probabilities[r], actual[r], 1e-5)
        }
    }

    @Fact
    public func TemperatureFitMatchesTorch() {
        let f = Fixture.Load("tiny_head.json")
        let targets = Js.Vector64(f["fit_targets"])!!
        let t = [targets.Length]int32
        for i in 0 ... t.Length {
            t[i] = int32(targets[i])
        }
        let fitted = TemperatureCalibration.Fit(Fixture.Mat64(f["logits"]), t)
        Assert.Equal(Js.Num(f["fit_temperature"])!!, fitted, 4)
    }

    @Fact
    public func SafeTensorsRoundTrip() {
        let head = TinyHead()
        let bytes = SafeTensors.Encode(head.ToTensors())
        let again = CosineAbstentionHead.FromTensors(SafeTensors.Parse(bytes))
        Assert.Equal(head.W1, again.W1)
        Assert.Equal(head.NoneIntercept, again.NoneIntercept, 6)
    }

    @Fact
    public func HeuristicHeadHasConstantNoneLogit() {
        let bundle = HeadBundle.Heuristic(4)
        Assert.True(bundle.IsHeuristic)
        let prepared = bundle.Head.Prepare([]float32{1, 0, 0, 0}, []([]float32){[]float32{1, 0, 0, 0}, []float32{0, 1, 0, 0}})
        let logits = prepared.Logits([]float32{1, 0, 0, 0})
        Assert.Equal(HeadBundle.BaselineNoneLogitDefault / HeadBundle.BaselineTemperatureDefault, logits[2], 9)
        Assert.True(logits[0] > logits[1])
    }

    @Fact
    public func HeadBundleRejectsTamperedArtifacts() {
        let dir = Fixture.TempDir()
        File.WriteAllText(Path.Combine(dir, "config.json"), "{}")
        File.WriteAllText(Path.Combine(dir, "manifest.json"), "{\"sha256\":{\"config.json\":\"00\"}}")
        Assert.Throws[InvalidDataException](() -> HeadBundle.Verify(dir))
        File.WriteAllText(Path.Combine(dir, "manifest.json"), "{\"sha256\":{\"../x\":\"00\"}}")
        Assert.Throws[InvalidDataException](() -> HeadBundle.Verify(dir))
        Directory.Delete(dir, true)
    }

    @Fact
    public func RealVenn1HeadLoadsWhenAvailable() {
        let dir = Environment.GetEnvironmentVariable("HYPERPLANE_VENN1_DIR")
        if dir == nil || !File.Exists(Path.Combine(dir!!, "universal.safetensors")) {
            return
        }
        let bundle = HeadBundle.Load(dir!!)
        Assert.Equal(768, bundle.Head.Dimensions)
        Assert.Equal(512, bundle.Head.Hidden)
        Assert.False(bundle.IsHeuristic)
        Assert.Equal(HeadBundle.ChoiceTemperatureDefault, bundle.ChoiceTemperature, 12)
        let f = Fixture.Load("venn1_head.json")
        let prepared = bundle.Head.Prepare(Fixture.Vec(f["question"]), Fixture.Mat(f["options"]))
        let states = Fixture.Mat(f["states"])
        let logits = Fixture.Mat64(f["logits"])
        for r in 0 ... states.Length {
            Fixture.Close(logits[r], prepared.Logits(states[r]), 1e-4)
        }
    }
}
