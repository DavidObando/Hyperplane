package Hyperplane.Tests

import Hyperplane
import System
import System.IO
import System.Text.Json.Nodes
import System.Threading

public class BlockingFamily : IChoiceFamily, IChoiceScorer {
    private let tag VectorTag
    public let SaveStarted ManualResetEventSlim = ManualResetEventSlim(false)
    public let BindStarted ManualResetEventSlim = ManualResetEventSlim(false)
    public let ResumeSave ManualResetEventSlim = ManualResetEventSlim(true)
    public let ResumeBind ManualResetEventSlim = ManualResetEventSlim(true)
    public var Saved Action? = nil
    public var Bound Action? = nil

    public init(tag VectorTag) { this.tag = tag }
    public prop Name string -> "blocking"
    public prop Objective string -> "choice"
    public prop Form string -> "linear"
    public prop Tag VectorTag -> tag
    public prop Report JsonObject -> JsonObject()
    public prop Labels []string -> []string{"a", "b"}
    public prop OptionVectors [][]float32 -> [][]float32{[]float32{1, 0}, []float32{0, 1}}
    public prop Temperature float64 -> 1.0
    public prop Calibrated bool -> false
    public prop K2Fallback bool -> false
    public prop Fields bool -> false

    public func Save(basePath string) JsonObject {
        File.WriteAllText(basePath + ".weights", "staged")
        SaveStarted.Set()
        if !ResumeSave.Wait(TimeSpan.FromSeconds(10)) { throw TimeoutException("Save was not resumed") }
        if let action = Saved { action() }
        return JsonObject()
    }

    public func Bind(question []float32, labels []string, options [][]float32) IChoiceScorer {
        BindStarted.Set()
        if !ResumeBind.Wait(TimeSpan.FromSeconds(10)) { throw TimeoutException("Bind was not resumed") }
        if let action = Bound { action() }
        return this
    }

    public func Logits(state []float32) []float64 -> []float64{1, 0, -1}
}
