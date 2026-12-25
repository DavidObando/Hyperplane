package Hyperplane

import System
import System.Threading

// Single-writer rolling window against a frozen reference. Testing is explicit, not part of the ingestion path.
public class PopulationDriftMonitor {
    private let baseline[][]float32
    private let window[][]float32
    private var next int32 = 0
    private var count int32 = 0

    public init(reference[][]float32, windowSize int32) {
        if reference.Length < 2 || reference.Length > 512 || windowSize < 2 || windowSize > 512 {
            throw ArgumentException("Reference and window must each contain 2..512 rows")
        }
        if reference[0].Length == 0 || !VectorMath.CheckFeatureRows(reference, reference[0].Length) {
            throw ArgumentException("Expected finite nonempty reference vectors with matching dimensions")
        }
        baseline = [reference.Length][]float32
        for i in 0 ... reference.Length {
            baseline[i] = reference[i][..]
        }
        window = [windowSize][]float32
    }

    public prop Count int32 -> count
    public prop Ready bool -> count == window.Length

    public func Observe(vector[]float32) {
        if vector.Length != baseline[0].Length || !VectorMath.IsFinite(vector) {
            throw ArgumentException("Expected a finite vector matching the reference dimensions")
        }
        if !Ready {
            window[next] = [vector.Length]float32
            count += 1
        }
        Array.Copy(vector, window[next], vector.Length)
        next = (next + 1) % window.Length
    }

    public func Evaluate(
        bandwidth float64 = 1.0,
        permutations int32 = 199,
        seed int64 = 42,
        alpha float64 = 0.05,
        cancellationToken CancellationToken = default(CancellationToken)
    ) ShiftResult {
        if !Ready {
            throw InvalidOperationException("Fill the observation window before testing for drift")
        }
        if permutations == Int32.MaxValue {
            throw ArgumentOutOfRangeException("permutations")
        }
        let ordered = [window.Length][]float32
        for i in 0 ... window.Length {
            ordered[i] = window[(next + i) % window.Length]
        }
        return SpaceOps.PopulationShift(baseline, ordered, bandwidth, permutations, seed, alpha, cancellationToken)
    }

    public func Reset() {
        Array.Clear(window, 0, window.Length)
        next = 0
        count = 0
    }
}
