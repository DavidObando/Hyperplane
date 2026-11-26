package Hyperplane

import System
import System.Globalization
import System.Collections.Generic
import System.Text
import System.Text.Json
import System.Text.Json.Nodes

// Canonical JSON identical to Python `json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
// allow_nan=False)`, so content hashes agree with Venn. Integers stay integers; floats use Python `repr`.
public shared class CanonicalJson {
    // `spaced` uses Python's default separators (", " and ": ") instead of the compact ones.
    public func Serialize(node JsonNode?, spaced bool = false) string {
        let sb = StringBuilder()
        Append(sb, node, 0, spaced)
        return sb.ToString()
    }

    public func Sha256(node JsonNode?) string -> Hashing.Sha256Hex(Serialize(node))

    private func Append(sb StringBuilder, node JsonNode?, depth int32, spaced bool) {
        if depth > 512 {
            throw ContractError("json", "JSON nesting is too deep")
        }
        if node == nil {
            sb.Append("null")
            return
        }
        let kind = node!!.GetValueKind()
        switch kind {
        case JsonValueKind.Object {
            let obj = node!!.AsObject()
            let keys = List[string]()
            for kv in obj {
                keys.Add(kv.Key)
            }
            keys.Sort(StringComparer.Ordinal)
            sb.Append("{")
            for i in 0 ... keys.Count {
                if i > 0 {
                    sb.Append(if spaced {
                        ", "
                    } else {
                        ","
                    })
                }
                AppendString(sb, keys[i])
                sb.Append(if spaced {
                    ": "
                } else {
                    ":"
                })
                Append(sb, obj[keys[i]], depth + 1, spaced)
            }
            sb.Append("}")
        }
        case JsonValueKind.Array {
            let arr = node!!.AsArray()
            sb.Append("[")
            for i in 0 ... arr.Count {
                if i > 0 {
                    sb.Append(if spaced {
                        ", "
                    } else {
                        ","
                    })
                }
                Append(sb, arr[i], depth + 1, spaced)
            }
            sb.Append("]")
        }
        case JsonValueKind.String {
            AppendString(sb, node!!.GetValue[string]())
        }
        case JsonValueKind.True {
            sb.Append("true")
        }
        case JsonValueKind.False {
            sb.Append("false")
        }
        case JsonValueKind.Null {
            sb.Append("null")
        }
        case JsonValueKind.Number {
            AppendNumber(sb, node!!.AsValue())
        }
        default {
            throw ContractError("json", "Unsupported JSON value")
        }
        }
    }

    private func AppendNumber(sb StringBuilder, v JsonValue) {
        if v.TryGetValue[int64](out let l) {
            sb.Append(l.ToString(CultureInfo.InvariantCulture))
            return
        }
        if v.TryGetValue[int32](out let i) {
            sb.Append(i.ToString(CultureInfo.InvariantCulture))
            return
        }
        if v.TryGetValue[uint64](out let u) {
            sb.Append(u.ToString(CultureInfo.InvariantCulture))
            return
        }
        if v.TryGetValue[JsonElement](out let e) {
            let raw = e.GetRawText()
            if raw.IndexOfAny([]char{'.', 'e', 'E'}) < 0 {
                // Python keeps arbitrary-precision integers exactly.
                sb.Append(raw.TrimStart('+'))
                return
            }
            sb.Append(PythonFloat(e.GetDouble()))
            return
        }
        guard let d = Js.Num(v) else {
            throw ContractError("json", "Unsupported JSON number")
        }
        sb.Append(PythonFloat(d))
    }

    // Python `repr(float)`: shortest round-trip digits, scientific when exponent < -4 or >= 16.
    public func PythonFloat(value float64) string {
        if !Double.IsFinite(value) {
            throw ContractError("json", "JSON requires finite numbers")
        }
        if value == 0 {
            return if Double.IsNegative(value) {
                "-0.0"
            } else {
                "0.0"
            }
        }
        let r = value.ToString("R", CultureInfo.InvariantCulture)
        let negative = r.StartsWith("-")
        var body = if negative {
            r.Substring(1)
        } else {
            r
        }
        var exponent = 0
        let ePos = body.IndexOfAny([]char{'E', 'e'})
        if ePos >= 0 {
            exponent = Int32.Parse(body.Substring(ePos + 1), CultureInfo.InvariantCulture)
            body = body.Substring(0, ePos)
        }
        let dot = body.IndexOf('.')
        var intPart = if dot >= 0 {
            body.Substring(0, dot)
        } else {
            body
        }
        let fracPart = if dot >= 0 {
            body.Substring(dot + 1)
        } else {
            ""
        }
        // Normalize to digits d1d2... with decimal exponent: value = 0.d1d2... × 10^point.
        var digits = intPart + fracPart
        var point = intPart.Length + exponent
        let lead = digits.Length - digits.TrimStart('0').Length
        digits = digits.TrimStart('0')
        point -= lead
        digits = digits.TrimEnd('0')
        if digits.Length == 0 {
            digits = "0"
        }
        let sci = point - 1
        let sb = StringBuilder()
        if negative {
            sb.Append("-")
        }
        if sci < -4 || sci >= 16 {
            sb.Append(digits[0])
            if digits.Length > 1 {
                sb.Append(".")
                sb.Append(digits.Substring(1))
            }
            sb.Append("e")
            sb.Append(if sci < 0 {
                "-"
            } else {
                "+"
            })
            let mag = Math.Abs(sci)
            sb.Append(if mag < 10 {
                "0$mag"
            } else {
                mag.ToString(CultureInfo.InvariantCulture)
            })
        } else if point <= 0 {
            sb.Append("0.")
            sb.Append(String('0', -point))
            sb.Append(digits)
        } else if point >= digits.Length {
            sb.Append(digits)
            sb.Append(String('0', point - digits.Length))
            sb.Append(".0")
        } else {
            sb.Append(digits.Substring(0, point))
            sb.Append(".")
            sb.Append(digits.Substring(point))
        }
        return sb.ToString()
    }

    private func AppendString(sb StringBuilder, s string) {
        sb.Append('"')
        for c in s {
            switch c {
            case '"' {
                sb.Append("\\\"")
            }
            case '\\' {
                sb.Append("\\\\")
            }
            case '\n' {
                sb.Append("\\n")
            }
            case '\r' {
                sb.Append("\\r")
            }
            case '\t' {
                sb.Append("\\t")
            }
            case '\b' {
                sb.Append("\\b")
            }
            case '\f' {
                sb.Append("\\f")
            }
            default {
                if c < ' ' {
                    sb.Append("\\u")
                    sb.Append(int32(c).ToString("x4", CultureInfo.InvariantCulture))
                } else {
                    sb.Append(c)
                }
            }
            }
        }
        sb.Append('"')
    }
}
