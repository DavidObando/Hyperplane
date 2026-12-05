package Hyperplane.Server

import Hyperplane
import System
import System.Text.Json.Nodes

// A CPU quickstart (port of `venn quickstart`): register an outcome store, ask one question, read the evidence.
// Nothing is downloaded. The vectors are authored coordinates rather than text embeddings, so this
// demonstrates the API, not semantic accuracy.
public shared class Quickstart {
    public func Run() JsonObject {
        let tag = VectorTag.Text
        let store = InMemoryOutcomeStore(tag)
        let rng = Rng(0)
        // Past tickets were handled by two teams; each case records how well it went (0..1).
        let teams = []string{"account", "billing"}
        let cases = [][]string{
            []string{"acct-101", "acct-102", "acct-103"},
            []string{"bill-201", "bill-202", "bill-203"}
        }
        let outcomes = [][]float64{[]float64{0.9, 0.8, 1.0}, []float64{0.4, 0.5, 0.3}}
        for t in 0 ... teams.Length {
            for c in 0 ... cases[t].Length {
                let v = [tag.Dimensions]float32
                for j in 0 ... v.Length {
                    v[j] = float32(rng.NextNormal() * 0.02)
                }
                v[0] += 1 // All past tickets sit in one region of the space.
                store.Add(cases[t][c], teams[t], v, outcomes[t][c])
            }
        }
        let service = OutcomeService(0)
        let handle = service.RegisterStore(store)
        let ticket = [tag.Dimensions]float32
        ticket[0] = 1 // A new ticket in the same region as the past cases.
        let state = JsonObject()
        state["vector"] = Js.FromVector(ticket)
        state["tag"] = tag.ToJson()
        let states = JsonArray()
        Js.Add(states, state)
        let q = JsonObject()
        q["type"] = "nearest_outcome"
        q["store"] = handle
        q["options"] = Js.FromStrings(teams)
        q["k"] = 3
        q["min_support"] = 1
        q["goal"] = "maximize"
        let questions = JsonObject()
        questions["team"] = q
        let response = service.DecideBatch(states, questions, nil, Rng(0))
        let answer = response["results"]!![0]!!["answers"]!!["team"]!!.AsObject()
        let options = JsonObject()
        for kv in answer["options"]!!.AsObject() {
            let stats = JsonObject()
            stats["mean"] = Math.Round(Js.Num(kv.Value["mean"])!!, 2)
            stats["count"] = Js.Clone(kv.Value["count"])
            stats["evidence_ids"] = Js.Clone(kv.Value["evidence_ids"])
            options[kv.Key] = stats
        }
        let result = JsonObject()
        result["answer"] = Js.Clone(answer["answer"])
        result["options"] = options
        result["note"] = "authored vectors, not text embeddings; nothing was downloaded"
        if Js.Str(result["answer"]) != "account" {
            throw InvalidOperationException("Unexpected quickstart result")
        }
        return result
    }
}
