package Hyperplane

import System
import System.IO
import System.Text
import System.Text.Json
import System.Text.Json.Nodes

// Track consumed UTF-8 bytes independently of stream read-ahead. An unterminated
// last line is never committed, even when it happens to contain valid JSON.
internal class OutcomeCaseReader(input Stream) {
    private let chunk[]byte = [65536]byte
    private let line MemoryStream = MemoryStream()
    private var next int32 = 0
    private var end int32 = 0
    private var consumed int64 = 0L

    public prop Position int64 -> consumed

    public func ReadLine() string? {
        line.SetLength(0L)
        var length = 0L
        while true {
            OperationScope.Check()
            if next == end {
                end = input.Read(chunk, 0, chunk.Length)
                next = 0
                if end == 0 {
                    return nil
                }
            }
            let newline = Array.IndexOf[byte](chunk, byte(10), next, end - next)
            let count = if newline < 0 {
                end - next
            } else {
                newline - next
            }
            length += int64(count)
            if length <= OutcomeStoreFiles.MaxRecordBytes {
                line.Write(chunk, next, count)
            }
            next += count
            if newline >= 0 {
                OutcomeStoreFiles.CheckRecordSize(length)
                next += 1
                let text = Encoding.UTF8.GetString(line.GetBuffer(), 0, int32(length))
                let first = consumed == 0L
                consumed += length + 1L
                if first && text.Length > 0 && text[0] == char(0xFEFF) {
                    return text.Substring(1)
                }
                return text
            }
        }
    }
}

internal shared class OutcomeStoreFiles {
    public const MaxRecordBytes = 16777216L

    public func CheckRecordSize(length int64) {
        if length > MaxRecordBytes {
            throw InvalidDataException("Outcome manifest or case exceeds the 16 MiB record limit")
        }
    }

    public func ReadManifest(directory string, expected VectorTag?)(VectorTag, OutcomeExactMatchPolicy) {
        using let input = File.OpenRead(Path.Combine(directory, "store.json"))
        CheckRecordSize(input.Length)
        guard let manifest = Js.Obj(JsonNode.Parse(input)) else {
            throw InvalidDataException("Invalid outcome store manifest")
        }
        let tag = VectorTag.Parse(Js.Get(manifest, "tag"))
        if let t = expected {
            tag.Check(t)
        }
        let version = if manifest.ContainsKey("format_version") {
            Js.Int(Js.Get(manifest, "format_version")) ?? 0
        } else {
            1
        }
        if version == 1 && !manifest.ContainsKey("exact_match_policy") {
            return tag, OutcomeExactMatchPolicy.VennFloat16
        }
        if version == 2 && Js.Str(Js.Get(manifest, "exact_match_policy")) == "float32" {
            return tag, OutcomeExactMatchPolicy.Float32
        }
        throw InvalidDataException("Unknown outcome store format or exact-match policy")
    }

    public func Load(directory string, memory InMemoryOutcomeStore, initialize bool, repair bool) {
        let casesPath = Path.Combine(directory, "cases.jsonl")
        let vectorsPath = Path.Combine(directory, "vectors.f32")
        let casesExist = File.Exists(casesPath)
        let vectorsExist = File.Exists(vectorsPath)
        if !initialize && !casesExist && !vectorsExist {
            return
        }
        let (caseLength, vectorLength) = ReadPrefix(casesPath, vectorsPath, casesExist, vectorsExist, memory)
        let fixVectors = !vectorsExist || FileInfo(vectorsPath).Length != vectorLength
        let fixCases = !casesExist || FileInfo(casesPath).Length != caseLength
        if !repair && (fixCases || fixVectors) {
            throw InvalidDataException("Incomplete outcome store; open with FileOutcomeStore to repair before mapping")
        }
        if fixVectors {
            using let output = FileStream(vectorsPath, FileMode.OpenOrCreate, FileAccess.Write)
            output.SetLength(vectorLength)
            output.Flush(true)
        }
        if fixCases {
            let pending = casesPath + "." + Guid.NewGuid().ToString("N") + ".pending"
            try {
                WritePrefix(casesPath, pending, caseLength)
                File.Move(pending, casesPath, true)
            } finally {
                File.Delete(pending)
            }
        }
    }

    private func ReadPrefix(
        casesPath string,
        vectorsPath string,
        casesExist bool,
        vectorsExist bool,
        memory InMemoryOutcomeStore
    )(int64, int64) {
        using let cases Stream = if casesExist {
            File.OpenRead(casesPath)
        } else {
            Stream.Null
        }
        using let vectors Stream = if vectorsExist {
            File.OpenRead(vectorsPath)
        } else {
            Stream.Null
        }
        let reader = OutcomeCaseReader(cases)
        let dimensions = memory.Tag.Dimensions
        let bytes = [dimensions * 4]byte
        let rowBytes = int64(bytes.Length)
        var caseLength = 0L
        var vectorLength = 0L
        while let line = reader.ReadLine() {
            if !String.IsNullOrWhiteSpace(line) {
                if vectors.Length - vectorLength < rowBytes {
                    break
                }
                try {
                    guard let obj = Js.Obj(JsonNode.Parse(line)), let id = Js.Str(Js.Get(obj, "id")),
                    let option = Js.Str(Js.Get(obj, "option")), let outcome = Js.Num(Js.Get(obj, "outcome")) else {
                        break
                    }
                    let metadata = Js.Obj(Js.Get(obj, "metadata"))
                    obj.Remove("metadata")
                    let vector = [dimensions]float32
                    vectors.ReadExactly(bytes, 0, bytes.Length)
                    Buffer.BlockCopy(bytes, 0, vector, 0, bytes.Length)
                    memory.AppendRow(id, option, vector, outcome, metadata, vectorLength)
                } catch (JsonException) {
                    break
                } catch (ArgumentException) {
                    break
                } catch (ContractError) {
                    break
                }
                vectorLength += rowBytes
            }
            caseLength = reader.Position
        }
        return caseLength, vectorLength
    }

    private func WritePrefix(path string, pending string, length int64) {
        using let output = FileStream(pending, FileMode.CreateNew, FileAccess.Write)
        if length > 0L {
            using let input = File.OpenRead(path)
            let buffer = [65536]byte
            var remaining = length
            while remaining > 0L {
                let count = int32(Math.Min(remaining, int64(buffer.Length)))
                input.ReadExactly(buffer, 0, count)
                output.Write(buffer, 0, count)
                remaining -= int64(count)
            }
        }
        output.Flush(true)
    }
}
