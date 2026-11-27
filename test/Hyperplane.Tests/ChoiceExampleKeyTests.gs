package Hyperplane.Tests

import Hyperplane
import System
import System.Collections.Generic
import System.Text.Json.Nodes
import Xunit
import Xunit.Abstractions

public class ChoiceExampleKeyTests {
    private let output ITestOutputHelper

    public init(output ITestOutputHelper) {
        this.output = output
    }

    @Fact
    public func StructuralComparersMatchPriorKeysAndResolveCollisions() {
        let negativeZero = BitConverter.Int64BitsToDouble(Int64.MinValue)
        let raw = [][]float64{
            []float64{1.0, negativeZero},
            []float64{1.0, negativeZero},
            []float64{1.0, 0.0},
            []float64{1.0, negativeZero},
            []float64{1.0, negativeZero},
            []float64{1.0, negativeZero},
            []float64{2.0, 0.0},
            []float64{1.0, 0.0},
            []float64{1.0, 1.0},
            []float64{1.0}
        }
        let labels = []int32{0, 0, 0, 1, 0, 0, 0, 0, 0, 0}
        let texts = []string{"a\n\"", "a\n\"", "a\n\"", "a\n\"", "other", "a\n\"", "a\n\"", "a\n\"", "a\n\"", "a\n\""}
        let groups = []string{"g1", "g1", "g1", "g2", "g1", "g2", "g1", "g1", "g1", "g1"}
        let observations = ChoiceObservationComparer(raw, labels, texts, groups)
        let linear = ChoiceStateComparer(raw, false)
        let residual = ChoiceStateComparer(raw, true)
        let labelsAndStates = ChoiceLabeledStateComparer(linear, labels)
        for i in 0 ... raw.Length {
            for j in 0 ... raw.Length {
                Assert.Equal(
                    OldObservationKey(raw, labels, texts, groups, i) == OldObservationKey(
                        raw,
                        labels,
                        texts,
                        groups,
                        j
                    ),
                    observations.Equals(i, j)
                )
                Assert.Equal(OldStateKey(raw[i], false) == OldStateKey(raw[j], false), linear.Equals(i, j))
                Assert.Equal(OldStateKey(raw[i], true) == OldStateKey(raw[j], true), residual.Equals(i, j))
                if observations.Equals(i, j) {
                    Assert.Equal(observations.GetHashCode(i), observations.GetHashCode(j))
                }
                if linear.Equals(i, j) {
                    Assert.Equal(linear.GetHashCode(i), linear.GetHashCode(j))
                }
                if residual.Equals(i, j) {
                    Assert.Equal(residual.GetHashCode(i), residual.GetHashCode(j))
                }
            }
        }
        Assert.False(observations.Equals(0, 2))
        Assert.True(linear.Equals(0, 2))
        Assert.False(linear.Equals(0, 6))
        Assert.True(residual.Equals(0, 6))
        CheckCollisions(observations, 0, 1, 2)
        CheckCollisions(linear, 0, 2, 6)
        CheckCollisions(residual, 0, 6, 8)
        CheckCollisions(labelsAndStates, 0, 2, 3)
    }

    @Fact
    public func SinglePrecisionStateComparisonMatchesNormalizedBits() {
        let negativeZero = BitConverter.Int32BitsToSingle(Int32.MinValue)
        let rows = [][]float32{
            []float32{1.0f, negativeZero, 0.0f},
            []float32{2.0f, 0.0f, negativeZero},
            []float32{1.0f, 1.0f, 0.0f},
            []float32{1e-20f, 0.0f, 0.0f},
            []float32{0.0f, 0.0f, 0.0f}
        }
        let comparer = ChoiceStateComparer(rows)
        for i in 0 ... rows.Length {
            for j in 0 ... rows.Length {
                let expected = OldFloat32Key(VectorMath.Normalize(rows[i])) == OldFloat32Key(
                    VectorMath.Normalize(rows[j])
                )
                Assert.Equal(expected, comparer.Equals(i, j))
                if expected {
                    Assert.Equal(comparer.GetHashCode(i), comparer.GetHashCode(j))
                }
            }
        }
        CheckCollisions(comparer, 0, 1, 2)
    }

    @Fact
    public func RandomizedStateComparisonMatchesPriorNormalization() {
        let random = Random(25)
        let rows64 = [96][]float64
        let rows32 = [96][]float32
        for i in 0 ... rows64.Length {
            rows64[i] = [32]float64
            rows32[i] = [32]float32
            for j in 0 ... 32 {
                let scale = if i % 4 == 0 {
                    1e-14
                } else {
                    1.0
                }
                let value = float32((random.NextDouble() - 0.5) * scale)
                rows64[i][j] = float64(value)
                rows32[i][j] = value
            }
        }
        rows64[1] = rows64[0]
        rows32[1] = rows32[0]
        let linear = ChoiceStateComparer(rows64, false)
        let residual = ChoiceStateComparer(rows64, true)
        let direct = ChoiceStateComparer(rows32)
        let expectedLinear = [rows64.Length]string
        let expectedResidual = [rows64.Length]string
        let expectedDirect = [rows64.Length]string
        for i in 0 ... rows64.Length {
            expectedLinear[i] = OldStateKey(rows64[i], false)
            expectedResidual[i] = OldStateKey(rows64[i], true)
            expectedDirect[i] = OldFloat32Key(VectorMath.Normalize(rows32[i]))
        }
        for i in 0 ... rows64.Length {
            for j in 0 ... rows64.Length {
                Assert.Equal(expectedLinear[i] == expectedLinear[j], linear.Equals(i, j))
                Assert.Equal(expectedResidual[i] == expectedResidual[j], residual.Equals(i, j))
                Assert.Equal(expectedDirect[i] == expectedDirect[j], direct.Equals(i, j))
            }
        }
    }

    @Fact
    public func MergingAndGroupingUseActualObservationsAndStates() {
        let negativeZero = BitConverter.Int64BitsToDouble(Int64.MinValue)
        let raw = [][]float64{
            []float64{1.0, negativeZero},
            []float64{1.0, negativeZero},
            []float64{1.0, 0.0},
            []float64{1.0, negativeZero},
            []float64{2.0, 0.0}
        }
        let states = [][]float64{
            []float64{1.0, negativeZero},
            []float64{1.0, negativeZero},
            []float64{1.0, 0.0},
            []float64{1.0, negativeZero},
            []float64{1.0, 0.0}
        }
        let labels = []int32{0, 0, 0, 1, 0}
        let weights = []float64{1, 1, 1, 1, 1}
        let texts = []string{"a", "a", "a", "a", "a"}
        let groups = []string{"g1", "g1", "g1", "g2", "g1"}
        let result = ChoiceExamples(raw, states, labels, weights, texts, groups, nil, false)
        Assert.Equal(4, result.Raw.Length)
        Assert.Equal(2.0, result.Weights[0])
        Assert.Equal(1.0, result.Weights[1])
        Assert.True(result.StateGrouped)
        let fitGroups = result.FitGroups!!
        for group in fitGroups {
            Assert.Equal(fitGroups[0], group)
        }
        let split = FamilySplit([]int32{0, 1, 2, 3}, []int32{}, []int32{4})
        Assert.Equal(
            "family_split",
            Assert.Throws[ContractError](
                () -> ChoiceExamples(raw, states, labels, weights, texts, groups, split, false)
            )
                .Code
        )
    }

    @Fact
    public func WideStateLookupsAllocateOnlyPerRowMetadata() {
        let count = 512
        let rows = [count][]float64
        let labels = [count]int32
        let texts = [count]string
        let weights = [count]float64
        for i in 0 ... count {
            rows[i] = [768]float64
            rows[i][0] = float64(i + 1) / 1024.0
            rows[i][1] = 1.0
            labels[i] = i % 2
            texts[i] = ""
            weights[i] = 1.0
        }
        for residual in[]bool{false, true} {
            ChoiceExamples(rows, rows, labels, weights, texts, nil, nil, residual)
            let start = GC.GetAllocatedBytesForCurrentThread()
            let result = ChoiceExamples(rows, rows, labels, weights, texts, nil, nil, residual)
            let bytes = GC.GetAllocatedBytesForCurrentThread() - start
            output.WriteLine("512 x 768 registration lookup (residual=$residual): $bytes bytes")
            Assert.Equal(count, result.Raw.Length)
            Assert.True(bytes < 1000000L, "512 x 768 lookup allocated $bytes bytes")
        }
        let singles = [count][]float32
        for i in 0 ... count {
            singles[i] = VectorMath.ToFloat32(rows[i])
        }
        let start = GC.GetAllocatedBytesForCurrentThread()
        let state64 = ChoiceStateComparer(rows, false)
        let state32 = ChoiceStateComparer(singles)
        let owners64 = Dictionary[int32, int32](state64)
        let owners32 = Dictionary[int32, int32](state32)
        let labeled = HashSet[int32](ChoiceLabeledStateComparer(state64, labels))
        for i in 0 ... count {
            owners64[i] = i
            owners32[i] = i
            labeled.Add(i)
        }
        let directBytes = GC.GetAllocatedBytesForCurrentThread() - start
        output.WriteLine("512 x 768 direct-fit lookup sets: $directBytes bytes")
        Assert.Equal(count, owners64.Count)
        Assert.Equal(count, owners32.Count)
        Assert.Equal(count, labeled.Count)
        Assert.True(directBytes < 500000L, "Direct fit lookup allocated $directBytes bytes")
    }

    private func OldObservationKey(rows[][]float64, labels[]int32, texts[]string, groups[]string, index int32) string {
        let key = JsonObject()
        key["vector"] = Js.FromVector64(rows[index])
        key["label"] = labels[index]
        key["text"] = texts[index]
        key["group"] = groups[index]
        return CanonicalJson.Serialize(key)
    }

    private func OldStateKey(row[]float64, residual bool) string {
        if residual {
            let converted = [row.Length]float32
            for i in 0 ... row.Length {
                converted[i] = float32(row[i])
            }
            return OldFloat32Key(VectorMath.Normalize(converted))
        }
        let canonical = [row.Length]float64
        for i in 0 ... row.Length {
            canonical[i] = if row[i] == 0.0 {
                0.0
            } else {
                row[i]
            }
        }
        return Convert.ToBase64String(Hashing.Float64Bytes(canonical))
    }

    private func OldFloat32Key(row[]float32) string {
        let canonical = [row.Length]float32
        for i in 0 ... row.Length {
            canonical[i] = if row[i] == 0.0f {
                0.0f
            } else {
                row[i]
            }
        }
        return Convert.ToBase64String(Hashing.Float32Bytes([][]float32{canonical}))
    }

    private func CheckCollisions(comparer IEqualityComparer[int32], first int32, equal int32, different int32) {
        let dict = Dictionary[int32, int32](ConstantHashComparer(comparer))
        dict[first] = 42
        dict[different] = 99
        Assert.Equal(2, dict.Count)
        Assert.Equal(42, dict[equal])
        Assert.Equal(99, dict[different])
    }
}

internal class ConstantHashComparer : IEqualityComparer[int32] {
    private let inner IEqualityComparer[int32]
    public init(inner IEqualityComparer[int32]) {
        this.inner = inner
    }

    public func Equals(a int32, b int32) bool -> inner.Equals(a, b)

    public func GetHashCode(index int32) int32 -> 0
}
