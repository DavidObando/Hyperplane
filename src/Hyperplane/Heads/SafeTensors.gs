package Hyperplane

import System
import System.Buffers.Binary
import System.Collections.Generic
import System.IO
import System.Text
import System.Text.Json
import System.Text.Json.Nodes

// A dense tensor read from a safetensors file, converted to float32.
public data class SafeTensor(Name string, Shape[]int64, Data[]float32) {
    public prop Count int64 {
        get {
            var n int64 = 1
            for s in Shape {
                n *= s
            }
            return n
        }
    }
}

// Minimal safetensors codec: 8-byte little-endian header length, JSON header, then raw little-endian tensors.
// Reads F32, F64, F16 and BF16; writes F32.
public shared class SafeTensors {
    public func Read(path string) Dictionary[string, SafeTensor] -> Parse(File.ReadAllBytes(path))

    public func Parse(bytes[]byte) Dictionary[string, SafeTensor] {
        if bytes.Length < 8 {
            throw InvalidDataException("safetensors file is too short")
        }
        let headerLength = BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan[byte](bytes, 0, 8))
        if headerLength > uint64(bytes.Length - 8) || headerLength > 100000000 {
            throw InvalidDataException("safetensors header length is invalid")
        }
        let start = 8 + int32(headerLength)
        var header JsonNode? = nil
        try {
            header = JsonNode.Parse(Encoding.UTF8.GetString(bytes, 8, int32(headerLength)))
        } catch (JsonException) {
            throw InvalidDataException("safetensors header is not valid JSON")
        }
        guard let obj = Js.Obj(header) else {
            throw InvalidDataException("safetensors header must be a JSON object")
        }
        let result = Dictionary[string, SafeTensor]()
        let payloadLength = int64(bytes.Length - start)
        try {
            for kv in obj {
                if kv.Key == "__metadata__" {
                    continue
                }
                guard let spec = Js.Obj(kv.Value), let dtype = Js.Str(Js.Get(spec, "dtype")), let shapeArr = Js.Arr(
                    Js.Get(spec, "shape")
                ),
                let offsets = Js.Arr(Js.Get(spec, "data_offsets")) else {
                    throw InvalidDataException("Invalid safetensors entry '${kv.Key}'")
                }
                if offsets.Count != 2 {
                    throw InvalidDataException("Invalid safetensors offsets for '${kv.Key}'")
                }
                guard let begin = Js.Int64(offsets[0]), let end = Js.Int64(offsets[1]) else {
                    throw InvalidDataException("Invalid safetensors offsets for '${kv.Key}'")
                }
                let width int64 = if dtype == "F32" {
                    4
                } else if dtype == "F64" {
                    8
                } else if dtype == "F16" || dtype == "BF16" {
                    2
                } else {
                    throw InvalidDataException("Unsupported safetensors dtype '$dtype'")
                }
                if begin < 0 || end < begin || end > payloadLength {
                    throw InvalidDataException("safetensors data for '${kv.Key}' is out of range")
                }
                let byteCount = end - begin
                if byteCount % width != 0 {
                    throw InvalidDataException("safetensors data for '${kv.Key}' is out of range")
                }
                let expectedCount = byteCount / width
                if expectedCount > int64(Array.MaxLength) {
                    throw InvalidDataException("safetensors data for '${kv.Key}' is out of range")
                }
                let shape = [shapeArr.Count]int64
                var count int64 = 1
                var hasZero = false
                var overflow = false
                for i in 0 ... shapeArr.Count {
                    guard let dim = Js.Int64(shapeArr[i]) else {
                        throw InvalidDataException("Invalid safetensors shape for '${kv.Key}'")
                    }
                    if dim < 0 {
                        throw InvalidDataException("Invalid safetensors shape for '${kv.Key}'")
                    }
                    shape[i] = dim
                    if dim == 0 {
                        hasZero = true
                    } else if !overflow {
                        if count > Int64.MaxValue / dim {
                            overflow = true
                        } else {
                            count *= dim
                        }
                    }
                }
                if hasZero {
                    count = 0
                } else if overflow {
                    throw InvalidDataException("safetensors data for '${kv.Key}' is out of range")
                }
                if count != expectedCount {
                    throw InvalidDataException("safetensors data for '${kv.Key}' is out of range")
                }
                let n = int32(expectedCount)
                let data = [n]float32
                let base = start + int32(begin)
                for i in 0 ... n {
                    if dtype == "F32" {
                        data[i] = BinaryPrimitives.ReadSingleLittleEndian(ReadOnlySpan[byte](bytes, base + i * 4, 4))
                    } else if dtype == "F64" {
                        data[i] = float32(
                            BinaryPrimitives.ReadDoubleLittleEndian(ReadOnlySpan[byte](bytes, base + i * 8, 8))
                        )
                    } else if dtype == "F16" {
                        data[i] = float32(
                            BinaryPrimitives.ReadHalfLittleEndian(ReadOnlySpan[byte](bytes, base + i * 2, 2))
                        )
                    } else {
                        let bits = uint32(
                            BinaryPrimitives.ReadUInt16LittleEndian(ReadOnlySpan[byte](bytes, base + i * 2, 2))
                        ) << 16
                        data[i] = BitConverter.Int32BitsToSingle(int32(bits))
                    }
                }
                result[kv.Key] = SafeTensor(kv.Key, shape, data)
            }
        } catch (ArgumentException) {
            throw InvalidDataException("safetensors header has duplicate keys")
        }
        return result
    }

    public func Write(path string, tensors IEnumerable[SafeTensor]) {
        File.WriteAllBytes(path, Encode(tensors))
    }

    // Encodes tensors as F32 in name order (deterministic bytes).
    public func Encode(tensors IEnumerable[SafeTensor])[]byte {
        let list = List[SafeTensor](tensors)
        list.Sort((a, b) -> String.CompareOrdinal(a.Name, b.Name))
        let header = JsonObject()
        let seen = HashSet[string](StringComparer.Ordinal)
        var offset int64 = 0
        for t in list {
            if t.Name.Length == 0 || t.Name == "__metadata__" || !seen.Add(t.Name) {
                throw ArgumentException("Invalid or duplicate safetensors tensor name '${t.Name}'")
            }
            var count int64 = 1
            var hasZero = false
            var overflow = false
            for s in t.Shape {
                if s < 0 {
                    throw ArgumentException("Invalid safetensors shape for '${t.Name}'")
                }
                if s == 0 {
                    hasZero = true
                } else if !overflow {
                    if count > Int64.MaxValue / s {
                        overflow = true
                    } else {
                        count *= s
                    }
                }
            }
            if hasZero {
                count = 0
            } else if overflow {
                throw ArgumentException("safetensors shape overflows for '${t.Name}'")
            }
            if count != int64(t.Data.Length) {
                throw ArgumentException("safetensors data length does not match shape for '${t.Name}'")
            }
            let byteCount = int64(t.Data.Length) * 4
            if byteCount > int64(Int32.MaxValue) || offset > Int64.MaxValue - byteCount {
                throw ArgumentException("safetensors payload exceeds maximum size")
            }
            let spec = JsonObject()
            spec["dtype"] = "F32"
            let shape = JsonArray()
            for s in t.Shape {
                Js.Add(shape, JsonValue.Create(s))
            }
            spec["shape"] = shape
            let offs = JsonArray()
            Js.Add(offs, JsonValue.Create(offset))
            Js.Add(offs, JsonValue.Create(offset + byteCount))
            spec["data_offsets"] = offs
            header[t.Name] = spec
            offset += byteCount
        }
        var headerBytes = Encoding.UTF8.GetBytes(Js.Write(header))
        let pad = (8 - headerBytes.Length % 8) % 8
        if pad > 0 {
            let padded = [headerBytes.Length + pad]byte
            Array.Copy(headerBytes, padded, headerBytes.Length)
            for i in headerBytes.Length ... padded.Length {
                padded[i] = 32
            }
            headerBytes = padded
        }
        let totalLength = 8L + int64(headerBytes.Length) + offset
        if totalLength > int64(Array.MaxLength) {
            throw ArgumentException("safetensors payload exceeds maximum array length")
        }
        let output = [int32(totalLength)]byte
        BinaryPrimitives.WriteUInt64LittleEndian(Span[byte](output, 0, 8), uint64(headerBytes.Length))
        Array.Copy(headerBytes, 0, output, 8, headerBytes.Length)
        var position = 8 + headerBytes.Length
        for t in list {
            if BitConverter.IsLittleEndian {
                Buffer.BlockCopy(t.Data, 0, output, position, t.Data.Length * 4)
                position += t.Data.Length * 4
            } else {
                for v in t.Data {
                    BinaryPrimitives.WriteSingleLittleEndian(Span[byte](output, position, 4), v)
                    position += 4
                }
            }
        }
        return output
    }
}
