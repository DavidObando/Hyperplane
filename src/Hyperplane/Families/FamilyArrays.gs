package Hyperplane

import System
import System.Collections.Generic
import System.IO
import System.Text.Json.Nodes

// Row selection, validation and float64 persistence helpers shared by the linear and regression families.
internal shared class FamilyArrays {
    public func Rows(values[][]float64, index[]int32)[][]float64 {
        let r = [index.Length][]float64
        for i in 0 ... index.Length {
            OperationScope.Check()
            r[i] = values[index[i]]
        }
        return r
    }

    public func Pick(values[]int32, index[]int32)[]int32 {
        let r = [index.Length]int32
        for i in 0 ... index.Length {
            OperationScope.Check()
            r[i] = values[index[i]]
        }
        return r
    }

    public func Pick64(values[]float64, index[]int32)[]float64 {
        let r = [index.Length]float64
        for i in 0 ... index.Length {
            OperationScope.Check()
            r[i] = values[index[i]]
        }
        return r
    }

    public func PickStrings(values[]string, index[]int32)[]string {
        let r = [index.Length]string
        for i in 0 ... index.Length {
            OperationScope.Check()
            r[i] = values[index[i]]
        }
        return r
    }

    // numpy setdiff1d: the sorted distinct values of `a` not in `b`.
    public func SetDiff(a[]int32, b[]int32)[]int32 {
        let remove = HashSet[int32](b)
        let keep = SortedSet[int32]()
        for v in a {
            if !remove.Contains(v) {
                keep.Add(v)
            }
        }
        let r = [keep.Count]int32
        keep.CopyTo(r)
        return r
    }

    public func Range(n int32)[]int32 {
        let r = [n]int32
        for i in 0 ... n {
            r[i] = i
        }
        return r
    }

    public func Ints(values[]int32) JsonArray {
        let a = JsonArray()
        for v in values {
            Js.Add(a, JsonValue.Create(v))
        }
        return a
    }

    public func Matrix64(rows[][]float64) JsonArray {
        let a = JsonArray()
        for row in rows {
            OperationScope.Check()
            Js.Add(a, Js.FromVector64(row))
        }
        return a
    }

    // Copies `rows` and divides each by max(norm, 1e-12).
    public func UnitRows(rows[][]float64)[][]float64 {
        let r = [rows.Length][]float64
        for i in 0 ... rows.Length {
            OperationScope.Check()
            var s = 0.0
            for v in rows[i] {
                s += v * v
            }
            let norm = Math.Max(Math.Sqrt(s), 1e-12)
            r[i] = [rows[i].Length]float64
            for j in 0 ... rows[i].Length {
                r[i][j] = rows[i][j] / norm
            }
        }
        return r
    }

    // Checks every row is finite with `width` columns.
    public func FiniteRows(rows[][]float64, width int32) bool {
        for row in rows {
            if row.Length != width {
                return false
            }
            for v in row {
                if !Double.IsFinite(v) {
                    return false
                }
            }
        }
        return true
    }

    // Validates caller split indices: in range and no row shared between slices.
    public func CheckSplit(split FamilySplit, count int32) {
        let seen = HashSet[int32]()
        for part in[]([]int32){split.Train, split.Selection, split.Report} {
            for i in part {
                if i < 0 || i >= count {
                    throw ContractError("family_split", "Split indices are out of range")
                }
                if !seen.Add(i) {
                    throw ContractError("family_split", "Split slices must not share rows")
                }
            }
        }
    }

    // Writes `values` as little-endian float64 and returns the SHA-256 of the bytes.
    public func WriteFloat64(path string, values[]float64) string {
        if !BitConverter.IsLittleEndian {
            throw PlatformNotSupportedException("Family weight files are little-endian")
        }
        let bytes = Hashing.Float64Bytes(values)
        let directory = Path.GetDirectoryName(Path.GetFullPath(path))
        if directory != nil {
            Directory.CreateDirectory(directory)
        }
        File.WriteAllBytes(path, bytes)
        return Hashing.Sha256Hex(bytes)
    }

    // Reads a float64 file written by WriteFloat64, verifying its length and SHA-256.
    public func ReadFloat64(path string, count int32, sha256 string?)[]float64 {
        if !BitConverter.IsLittleEndian {
            throw PlatformNotSupportedException("Family weight files are little-endian")
        }
        if count < 0 || int64(count) * 8L > int64(Int32.MaxValue) {
            throw InvalidDataException("Family weights checksum mismatch")
        }
        let bytes = File.ReadAllBytes(path)
        if int64(bytes.Length) != int64(count) * 8L || sha256 == nil || Hashing.Sha256Hex(bytes) != sha256 {
            throw InvalidDataException("Family weights checksum mismatch")
        }
        let values = [count]float64
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length)
        return values
    }

    public func Strings(node JsonNode?)[]string {
        guard let a = Js.Arr(node) else {
            throw InvalidDataException("Expected a string array in the family manifest")
        }
        let r = [a.Count]string
        for i in 0 ... r.Length {
            r[i] = Js.Str(a[i]) ?? throw InvalidDataException("Expected a string array in the family manifest")
        }
        return r
    }
}
