package Hyperplane.Tests

import Hyperplane
import System
import System.IO
import System.Text.Json.Nodes
import Xunit

public shared class Fixture {
    public func Path(name string) string -> System.IO.Path.Combine(AppContext.BaseDirectory, "Fixtures", name)

    public func Load(name string) JsonObject -> JsonNode.Parse(File.ReadAllText(Path(name)))!!.AsObject()

    public func Vec(node JsonNode?) []float32 -> Js.Vector(node)!!

    public func Vec64(node JsonNode?) []float64 -> Js.Vector64(node)!!

    public func Mat(node JsonNode?) [][]float32 -> Js.Matrix(node)!!

    public func Mat64(node JsonNode?) [][]float64 {
        let a = Js.Arr(node)!!
        let r = [a.Count][]float64
        for i in 0 ... a.Count {
            r[i] = Js.Vector64(a[i])!!
        }
        return r
    }

    public func Close(expected []float64, actual []float64, tolerance float64 = 1e-5) {
        Assert.Equal(expected.Length, actual.Length)
        for i in 0 ... expected.Length {
            if !Double.IsFinite(actual[i]) || Math.Abs(expected[i] - actual[i]) > tolerance * Math.Max(1.0, Math.Abs(expected[i])) {
                Assert.Fail("Index $i: expected ${expected[i]}, actual ${actual[i]}")
            }
        }
    }

    // Structural JSON equality with numeric tolerance; keys in `ignore` are skipped at any depth.
    public func JsonClose(expected JsonNode?, actual JsonNode?, ignore []string, path string = "$", tolerance float64 = 1e-4) {
        let kind = Js.Kind(expected)
        if kind == System.Text.Json.JsonValueKind.Number {
            guard let a = Js.Num(actual) else {
                Assert.Fail("$path: expected a number, got ${Js.Write(actual)}")
                return
            }
            let e = Js.Num(expected)!!
            if !Double.IsFinite(a) || Math.Abs(e - a) > tolerance * Math.Max(1.0, Math.Abs(e)) {
                Assert.Fail("$path: expected $e, actual $a")
            }
            return
        }
        if let eo = Js.Obj(expected) {
            guard let ao = Js.Obj(actual) else {
                Assert.Fail("$path: expected an object, got ${Js.Write(actual)}")
                return
            }
            for kv in eo {
                if Array.IndexOf(ignore, kv.Key) >= 0 {
                    continue
                }
                if !ao.ContainsKey(kv.Key) {
                    Assert.Fail("$path: missing key ${kv.Key} in ${Js.Write(ao)}")
                }
                JsonClose(kv.Value, ao[kv.Key], ignore, path + "." + kv.Key, tolerance)
            }
            for kv in ao {
                if Array.IndexOf(ignore, kv.Key) < 0 && !eo.ContainsKey(kv.Key) {
                    Assert.Fail("$path: unexpected key ${kv.Key}")
                }
            }
            return
        }
        if let ea = Js.Arr(expected) {
            guard let aa = Js.Arr(actual) else {
                Assert.Fail("$path: expected an array, got ${Js.Write(actual)}")
                return
            }
            Assert.True(ea.Count == aa.Count, "$path: expected ${ea.Count} items, got ${aa.Count}")
            for i in 0 ... ea.Count {
                JsonClose(ea[i], aa[i], ignore, "$path[$i]", tolerance)
            }
            return
        }
        Assert.True(Js.Write(expected) == Js.Write(actual), "$path: expected ${Js.Write(expected)}, actual ${Js.Write(actual)}")
    }

    public func TempDir() string {
        let d = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "hyperplane-tests-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory(d)
        return d
    }
}
