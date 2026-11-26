package Hyperplane.Tests

import Hyperplane
import System
import System.Text.Json.Nodes
import Xunit

public class HistoryTests {
    @Fact
    public func PythonFloatReprMatches() {
        let f = Fixture.Load("history.json")
        let floats = Js.Arr(f["floats"])!!
        let reprs = Js.Arr(f["reprs"])!!
        for i in 0 ... floats.Count {
            Assert.Equal(Js.Str(reprs[i]), CanonicalJson.PythonFloat(Js.Num(floats[i])!!))
        }
    }

    @Fact
    public func EventIdsMatchVenn() {
        let f = Fixture.Load("history.json")
        let events = Js.Arr(f["events"])!!
        let h = EventHistory()
        var parent string? = nil
        for i in 0 ... events.Count {
            let provenance = JsonObject()
            provenance["source"] = "fixture"
            provenance["revision"] = "r1"
            let payload = JsonNode.Parse(Js.Str(events[i]!!["payload"])!!)
            let id = h.Append("main", "k$i", payload, provenance, i == 0, parent)
            Assert.Equal(Js.Str(events[i]!!["id"]), id)
            parent = id
        }
        let lineage = h.Lineage(parent!!)
        Assert.Equal(2, lineage.Count)
        Assert.Equal(Js.Str(events[0]!!["id"]), Js.Str(lineage[0]["id"]))
        Assert.True(Js.Bool(lineage[0]["observed"])!!)
    }

    @Fact
    public func RejectsUnknownParentsAndMissingProvenance() {
        let h = EventHistory()
        let provenance = JsonObject()
        provenance["source"] = "s"
        Assert.Throws[ContractError](() -> h.Append("main", "k", nil, provenance, true))
        provenance["revision"] = "r"
        Assert.Throws[ContractError](() -> h.Append("main", "k", nil, provenance, true, "missing"))
        Assert.Throws[ContractError](() -> EventHistory(16).Append("main", "kind", JsonValue.Create("a long payload"), provenance, true))
    }
}
