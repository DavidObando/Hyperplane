package Hyperplane

import System

// Deterministic, seeded xoshiro256** generator for reproducible folds, permutations and initialization.
public class Rng {
    private var s0 uint64
    private var s1 uint64
    private var s2 uint64
    private var s3 uint64
    private var spareNormal float64 = 0.0
    private var hasSpare bool = false

    public init(seed int64) {
        var x = uint64(seed)
        s0 = SplitMix(ref x)
        s1 = SplitMix(ref x)
        s2 = SplitMix(ref x)
        s3 = SplitMix(ref x)
    }

    shared {
        private func SplitMix(ref x uint64) uint64 {
            x = x + 0x9E3779B97F4A7C15UL
            var z = x
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL
            return z ^ (z >> 31)
        }

        private func Rotl(x uint64, k int32) uint64 -> (x << k) | (x >> (64 - k))
    }

    public func NextUInt64() uint64 {
        let result = Rng.Rotl(s1 * 5UL, 7) * 9UL
        let t = s1 << 17
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = Rng.Rotl(s3, 45)
        return result
    }

    // Uniform in [0, 1).
    public func NextDouble() float64 {
        return float64(NextUInt64() >> 11) * (1.0 / 9007199254740992.0)
    }

    // Uniform integer in [0, n).
    public func NextInt(n int32) int32 {
        if n <= 0 {
            throw ArgumentOutOfRangeException("n")
        }
        let bound = uint64(n)
        let limit = UInt64.MaxValue - UInt64.MaxValue % bound
        while true {
            let r = NextUInt64()
            if r < limit {
                return int32(r % bound)
            }
        }
        return 0
    }

    public func NextNormal() float64 {
        if hasSpare {
            hasSpare = false
            return spareNormal
        }
        var u = 0.0
        var v = 0.0
        var s = 0.0
        while s >= 1.0 || s == 0.0 {
            u = NextDouble() * 2.0 - 1.0
            v = NextDouble() * 2.0 - 1.0
            s = u * u + v * v
        }
        let m = Math.Sqrt(-2.0 * Math.Log(s) / s)
        spareNormal = v * m
        hasSpare = true
        return u * m
    }

    public func Shuffle[T](items []T) {
        var i = items.Length - 1
        while i > 0 {
            let j = NextInt(i + 1)
            let tmp = items[i]
            items[i] = items[j]
            items[j] = tmp
            i -= 1
        }
    }

    public func Permutation(n int32) []int32 {
        let p = [n]int32
        for i in 0 ... n {
            p[i] = i
        }
        Shuffle[int32](p)
        return p
    }

    // Draws `count` distinct values from `items` without replacement.
    public func Choice(items []int32, count int32) []int32 {
        let copy = [items.Length]int32
        Array.Copy(items, copy, items.Length)
        Shuffle[int32](copy)
        let r = [count]int32
        Array.Copy(copy, r, count)
        return r
    }
}
