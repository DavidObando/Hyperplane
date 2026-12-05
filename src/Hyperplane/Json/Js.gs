package Hyperplane

import System
import System.Collections.Generic
import System.Globalization
import System.IO
import System.Text
import System.Text.Encodings.Web
import System.Text.Json
import System.Text.Json.Nodes

// Reflection-free JSON helpers over System.Text.Json.Nodes (NativeAOT safe).
public shared class Js {
    public func Parse(text string) JsonNode? {
        return JsonNode.Parse(text)
    }

    public func Kind(node JsonNode?) JsonValueKind {
        if let n = node {
            return n.GetValueKind()
        }
        return JsonValueKind.Null
    }

    public func IsNull(node JsonNode?) bool -> Kind(node) == JsonValueKind.Null

    public func Str(node JsonNode?) string? {
        if Kind(node) == JsonValueKind.String {
            return node!!.GetValue[string]()
        }
        return nil
    }

    public func Num(node JsonNode?) float64? {
        if Kind(node) == JsonValueKind.Number {
            return Number(node!!.AsValue())
        }
        return nil
    }

    // Reads a JSON number whatever CLR type backs the node (parsed element, double, integer or decimal).
    private func Number(v JsonValue) float64 {
        if v.TryGetValue[float64](out let d) {
            return d
        }
        if v.TryGetValue[int64](out let l) {
            return float64(l)
        }
        if v.TryGetValue[int32](out let i) {
            return float64(i)
        }
        if v.TryGetValue[float32](out let f) {
            return float64(f)
        }
        if v.TryGetValue[uint64](out let u) {
            return float64(u)
        }
        if v.TryGetValue[decimal](out let m) {
            return float64(m)
        }
        if v.TryGetValue[JsonElement](out let e) {
            return e.GetDouble()
        }
        throw InvalidOperationException("Unsupported JSON number representation")
    }

    // Integer value (JSON number with no fractional part that fits in int32); booleans are rejected.
    public func Int(node JsonNode?) int32? {
        if let v = Num(node) {
            if Math.Floor(v) == v && v >= float64(Int32.MinValue) && v <= float64(Int32.MaxValue) {
                return int32(v)
            }
        }
        return nil
    }

    // Reads integral JSON numbers without rounding through float64, including decimal/exponent notation.
    public func Int64(node JsonNode?) int64? {
        if Kind(node) != JsonValueKind.Number {
            return nil
        }
        let value = node!!.AsValue()
        var text = ""
        if value.TryGetValue[JsonElement](out let element) {
            text = element.GetRawText()
        } else if value.TryGetValue[int64](out let longValue) {
            return longValue
        } else if value.TryGetValue[int32](out let intValue) {
            return int64(intValue)
        } else if value.TryGetValue[uint64](out let unsignedValue) {
            if unsignedValue > uint64(System.Int64.MaxValue) {
                return nil
            }
            return int64(unsignedValue)
        } else if value.TryGetValue[decimal](out let decimalValue) {
            text = decimalValue.ToString(CultureInfo.InvariantCulture)
        } else if value.TryGetValue[float64](out let doubleValue) {
            return FloatInt64(doubleValue)
        } else if value.TryGetValue[float32](out let floatValue) {
            return FloatInt64(float64(floatValue))
        } else {
            return nil
        }
        let exponentAt = text.IndexOfAny([]char{'e', 'E'})
        let mantissa = if exponentAt < 0 {
            text
        } else {
            text.Substring(0, exponentAt)
        }
        let negative = mantissa.StartsWith("-", StringComparison.Ordinal)
        let unsigned = if negative {
            mantissa.Substring(1)
        } else {
            mantissa
        }
        let dot = unsigned.IndexOf('.')
        let fractional = if dot < 0 {
            0
        } else {
            unsigned.Length - dot - 1
        }
        var digits = unsigned.Replace(".", "").TrimStart('0')
        if digits.Length == 0 {
            return 0L
        }
        var exponent = 0
        if exponentAt >= 0 && !Int32.TryParse(
            text.Substring(exponentAt + 1),
            NumberStyles.AllowLeadingSign,
            CultureInfo.InvariantCulture,
            out exponent
        ) {
            return nil
        }
        let shift = int64(exponent) - int64(fractional)
        if shift >= 0 {
            if shift > 19 || int64(digits.Length) + shift > 19 {
                return nil
            }
            digits += String('0', int32(shift))
        } else {
            let remove = -shift
            if remove >= digits.Length {
                return nil
            }
            let start = digits.Length - int32(remove)
            for i in start ... digits.Length {
                if digits[i] != '0' {
                    return nil
                }
            }
            digits = digits.Substring(0, start)
        }
        let signed = if negative {
            "-" + digits
        } else {
            digits
        }
        if System.Int64.TryParse(signed, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out let result) {
            return result
        }
        return nil
    }

    private func FloatInt64(value float64) int64? {
        if !Double.IsFinite(value) || Math.Floor(value) != value ||
            value < -9223372036854775808.0 ||
            value >= 9223372036854775808.0 {
            return nil
        }
        return int64(value)
    }

    public func Bool(node JsonNode?) bool? {
        let k = Kind(node)
        if k == JsonValueKind.True {
            return true
        }
        if k == JsonValueKind.False {
            return false
        }
        return nil
    }

    public func Obj(node JsonNode?) JsonObject? {
        if Kind(node) == JsonValueKind.Object {
            return node!!.AsObject()
        }
        return nil
    }

    public func Arr(node JsonNode?) JsonArray? {
        if Kind(node) == JsonValueKind.Array {
            return node!!.AsArray()
        }
        return nil
    }

    // A flat array of finite numbers, or nil.
    public func Vector(node JsonNode?)[]?float32 {
        guard let a = Arr(node) else {
            return nil
        }
        let r = [a.Count]float32
        for i in 0 ... a.Count {
            guard let v = Num(a[i]) else {
                return nil
            }
            r[i] = float32(v)
            if !Single.IsFinite(r[i]) {
                return nil
            }
        }
        return r
    }

    public func Vector64(node JsonNode?)[]?float64 {
        guard let a = Arr(node) else {
            return nil
        }
        let r = [a.Count]float64
        for i in 0 ... a.Count {
            guard let v = Num(a[i]) else {
                return nil
            }
            r[i] = v
        }
        return r
    }

    // A 2-D array of finite numbers, or nil.
    public func Matrix(node JsonNode?)[]?[]float32 {
        guard let a = Arr(node) else {
            return nil
        }
        let r = [a.Count][]float32
        for i in 0 ... a.Count {
            guard let row = Vector(a[i]) else {
                return nil
            }
            r[i] = row
        }
        return r
    }

    public func Has(obj JsonObject, key string) bool -> obj.ContainsKey(key)

    public func Get(obj JsonObject, key string) JsonNode? {
        if obj.TryGetPropertyValue(key, out let v) {
            return v
        }
        return nil
    }

    public func Num(value float64) JsonNode -> JsonValue.Create(value)

    // Appends through the non-generic JsonArray.Add(JsonNode?) overload. Calling array.Add(x) with a concrete node,
    // string or number binds the reflection-based Add<T>, which is not trim/NativeAOT safe (IL2026/IL3050).
    public func Add(array JsonArray, node JsonNode?) {
        array.Add(node)
    }

    public func FromVector(values[]float32) JsonArray {
        let a = JsonArray()
        for v in values {
            Js.Add(a, JsonValue.Create(float64(v)))
        }
        return a
    }

    public func FromVector64(values[]float64) JsonArray {
        let a = JsonArray()
        for v in values {
            Js.Add(a, JsonValue.Create(v))
        }
        return a
    }

    public func FromMatrix(rows[][]float32) JsonArray {
        let a = JsonArray()
        for row in rows {
            Js.Add(a, FromVector(row))
        }
        return a
    }

    public func FromStrings(values IEnumerable[string]) JsonArray {
        let a = JsonArray()
        for v in values {
            Js.Add(a, JsonValue.Create(v))
        }
        return a
    }

    public func Clone(node JsonNode?) JsonNode? {
        if let n = node {
            return n.DeepClone()
        }
        return nil
    }

    // Serializes a node. With sortKeys, object keys are written in ordinal order (canonical form).
    public func Write(node JsonNode?, sortKeys bool = false, indented bool = false) string {
        using let stream = MemoryStream()
        let options = JsonWriterOptions()
        options.Indented = indented
        options.Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
        using let writer = Utf8JsonWriter(stream, options)
        WriteNode(writer, node, sortKeys)
        writer.Flush()
        return Encoding.UTF8.GetString(stream.GetBuffer(), 0, int32(stream.Length))
    }

    public func WriteNode(writer Utf8JsonWriter, node JsonNode?, sortKeys bool) {
        guard let n = node else {
            writer.WriteNullValue()
            return
        }
        let kind = n.GetValueKind()
        if kind == JsonValueKind.Object {
            writer.WriteStartObject()
            let obj = n.AsObject()
            if sortKeys {
                let keys = List[string](obj.Count)
                for kv in obj {
                    keys.Add(kv.Key)
                }
                keys.Sort(StringComparer.Ordinal)
                for key in keys {
                    writer.WritePropertyName(key)
                    WriteNode(writer, obj[key], true)
                }
            } else {
                for kv in obj {
                    writer.WritePropertyName(kv.Key)
                    WriteNode(writer, kv.Value, false)
                }
            }
            writer.WriteEndObject()
        } else if kind == JsonValueKind.Array {
            writer.WriteStartArray()
            for item in n.AsArray() {
                WriteNode(writer, item, sortKeys)
            }
            writer.WriteEndArray()
        } else if kind == JsonValueKind.String {
            writer.WriteStringValue(n.GetValue[string]())
        } else if kind == JsonValueKind.Number {
            let value = n.AsValue()
            if value.TryGetValue[JsonElement](out let element) {
                if !Double.IsFinite(element.GetDouble()) {
                    throw ContractError("nonfinite_json", "JSON numbers must be finite", 500)
                }
                writer.WriteRawValue(element.GetRawText())
                return
            }
            if value.TryGetValue[int64](out let signed) {
                writer.WriteNumberValue(signed)
                return
            }
            if value.TryGetValue[uint64](out let unsigned) {
                writer.WriteNumberValue(unsigned)
                return
            }
            if value.TryGetValue[decimal](out let exactDecimal) {
                writer.WriteNumberValue(exactDecimal)
                return
            }
            let v = Number(value)
            if !Double.IsFinite(v) {
                throw ContractError("nonfinite_json", "JSON numbers must be finite", 500)
            }
            if v == 0 && Double.IsNegative(v) {
                writer.WriteRawValue("-0.0")
            } else if Math.Floor(v) == v && Math.Abs(v) < 9007199254740992.0 {
                writer.WriteNumberValue(int64(v))
            } else {
                writer.WriteNumberValue(v)
            }
        } else if kind == JsonValueKind.True {
            writer.WriteBooleanValue(true)
        } else if kind == JsonValueKind.False {
            writer.WriteBooleanValue(false)
        } else {
            writer.WriteNullValue()
        }
    }
}
