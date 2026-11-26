package Hyperplane

import System
import System.Buffers.Binary
import System.Collections.Generic
import System.IO
import System.Text
import System.Text.Json
import System.Text.Json.Nodes

// A dense tensor read from a safetensors file, converted to float32.
public data class SafeTensor(Name string, Shape []int64, Data []float32) {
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

    public func Parse(bytes []byte) Dictionary[string, SafeTensor] {
        if bytes.Length < 8 {
            throw InvalidDataException("safetensors file is too short")
        }
        let headerLength = BinaryPrimitives.ReadUInt64LittleEndian(ReadOnlySpan[byte](bytes, 0, 8))
        if headerLength > uint64(bytes.Length - 8) || headerLength > 100000000 {
            throw InvalidDataException("safetensors header length is invalid")
        }
        let start = 8 + int32(headerLength)
        let header = JsonNode.Parse(Encoding.UTF8.GetString(bytes, 8, int32(headerLength)))
        guard let obj = Js.Obj(header) else {
            throw InvalidDataException("safetensors header must be a JSON object")
        }
        let result = Dictionary[string, SafeTensor]()
        for kv in obj {
            if kv.Key == "__metadata__" {
                continue
            }
            guard let spec = Js.Obj(kv.Value),
                let dtype = Js.Str(Js.Get(spec, "dtype")),
                let shapeArr = Js.Arr(Js.Get(spec, "shape")),
                let offsets = Js.Arr(Js.Get(spec, "data_offsets")) else {
                throw InvalidDataException("Invalid safetensors entry '${kv.Key}'")
            }
            let shape = [shapeArr.Count]int64
            var count int64 = 1
            for i in 0 ... shapeArr.Count {
                shape[i] = int64(Js.Num(shapeArr[i]) ?? -1.0)
                if shape[i] < 0 {
                    throw InvalidDataException("Invalid safetensors shape for '${kv.Key}'")
                }
                count *= shape[i]
            }
            if offsets.Count != 2 {
                throw InvalidDataException("Invalid safetensors offsets for '${kv.Key}'")
            }
            let begin = int64(Js.Num(offsets[0]) ?? -1.0)
            let end = int64(Js.Num(offsets[1]) ?? -1.0)
            let width int64 = if dtype == "F32" {
                4
            } else if dtype == "F64" {
                8
            } else if dtype == "F16" || dtype == "BF16" {
                2
            } else {
                throw InvalidDataException("Unsupported safetensors dtype '$dtype'")
            }
            if begin < 0 || end < begin || int64(start) + end > int64(bytes.Length) || end - begin != count * width {
                throw InvalidDataException("safetensors data for '${kv.Key}' is out of range")
            }
            let n = int32(count)
            let data = [n]float32
            let base = start + int32(begin)
            for i in 0 ... n {
                if dtype == "F32" {
                    data[i] = BinaryPrimitives.ReadSingleLittleEndian(ReadOnlySpan[byte](bytes, base + i * 4, 4))
                } else if dtype == "F64" {
                    data[i] = float32(BinaryPrimitives.ReadDoubleLittleEndian(ReadOnlySpan[byte](bytes, base + i * 8, 8)))
                } else if dtype == "F16" {
                    data[i] = float32(BinaryPrimitives.ReadHalfLittleEndian(ReadOnlySpan[byte](bytes, base + i * 2, 2)))
                } else {
                    let bits = uint32(BinaryPrimitives.ReadUInt16LittleEndian(ReadOnlySpan[byte](bytes, base + i * 2, 2))) << 16
                    data[i] = BitConverter.Int32BitsToSingle(int32(bits))
                }
            }
            result[kv.Key] = SafeTensor(kv.Key, shape, data)
        }
        return result
    }

    public func Write(path string, tensors IEnumerable[SafeTensor]) {
        File.WriteAllBytes(path, Encode(tensors))
    }

    // Encodes tensors as F32 in name order (deterministic bytes).
    public func Encode(tensors IEnumerable[SafeTensor]) []byte {
        let list = List[SafeTensor](tensors)
        list.Sort((a, b) -> String.CompareOrdinal(a.Name, b.Name))
        let header = JsonObject()
        var offset int64 = 0
        for t in list {
            let spec = JsonObject()
            spec["dtype"] = "F32"
            let shape = JsonArray()
            for s in t.Shape {
                Js.Add(shape, JsonValue.Create(s))
            }
            spec["shape"] = shape
            let offs = JsonArray()
            Js.Add(offs, JsonValue.Create(offset))
            Js.Add(offs, JsonValue.Create(offset + int64(t.Data.Length) * 4))
            spec["data_offsets"] = offs
            header[t.Name] = spec
            offset += int64(t.Data.Length) * 4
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
        let output = [8 + headerBytes.Length + int32(offset)]byte
        BinaryPrimitives.WriteUInt64LittleEndian(Span[byte](output, 0, 8), uint64(headerBytes.Length))
        Array.Copy(headerBytes, 0, output, 8, headerBytes.Length)
        var position = 8 + headerBytes.Length
        for t in list {
            Buffer.BlockCopy(t.Data, 0, output, position, t.Data.Length * 4)
            position += t.Data.Length * 4
        }
        return output
    }
}
