# Learning and monitoring a live decision stream

Use `OnlineChoiceTrainer` when labels arrive one at a time. Publish a snapshot only when you want serving to change. Use `OffPolicy` for a separate question: how would a different action policy have performed on logged outcomes? `PopulationDriftMonitor` checks whether the input vectors themselves have changed. None of these APIs requires a reader, native runtime, or server.

## Update and publish a Choice model

This G# example uses a synthetic two-dimensional profile. In production use your actual vector tag and a matching `DecisionService` profile.

```gsharp
import Hyperplane

let tag = VectorTag("experimental:online", "0123456789abcdef0123456789abcdef01234567", "text", 2)
let profile = EmbedderProfile(tag.Profile, "test", tag.Revision, 2, "")
let service = DecisionService(home: "route-registry", profile: profile)
let x = []float32{1, 0}
let y = []float32{0, 1}
let trainer = OnlineChoiceTrainer("route", tag, []string{"a", "b"}, [][]float32{x, y}, 0.25)

trainer.Update(x, "a")
trainer.Update(y, "b")
let snapshot = trainer.Snapshot()
let scorer = snapshot.Bind()
let logits = scorer.Logits(x) // a, b, then the linear family's fixed "none" logit
service.CommitFamily(snapshot.ToFamily())
```

`Update(state, label)` makes **one** multinomial logistic gradient step on a normalized vector, including the intercept. It does not retain or replay earlier rows. Work and model storage are proportional to labels × dimensions. Repeated rows count repeatedly; order matters. This is not the batch cross-validated fit. Start with a fixed vocabulary of 2–256 distinct nonempty labels excluding `none`, finite nonzero option and state vectors matching the tag, and a learning rate in `(0, 1]` (default `0.1`).

Serialize calls on the trainer. After at least one update, `Snapshot()` freezes the current model and `Updates` count. `Bind()` scores all labels in their original order. `ToFamily()` exports a fresh, mutable `LinearChoiceFamily`; edits cannot change the snapshot. `CommitFamily` publishes a private copy and rebinds registered questions. Fetch `service.Question(handle)!!.Scorer` again to use the new version; previously obtained scorers keep their old weights.

### Resume after restart

```gsharp
let reopened = DecisionService(home: "route-registry", profile: profile)
if let saved = reopened.Family("route") as LinearChoiceFamily {
    let resumed = OnlineChoiceTrainer.Resume(saved)
    resumed.Update(x, "b")
    reopened.CommitFamily(resumed.Snapshot().ToFamily())
}
```

Only committed updates survive a restart. Coordinate your input offset with publication to avoid dropping or replaying observations. `Resume` checks the online algorithm, count, learning rate, parameter bounds and model identity against checkpoint metadata. The checksum detects accidental changes, not forgery; trust the registry as you would the model itself.

These are **uncalibrated** vector models. A checkpoint does not establish reader identity, reproduce batch training/split hashes, or create verified training lineage. The registry reports `caller` at publication and `legacy` after reload. Model identity describes the scoring model, not the history of examples. Use held-out data for calibration and deployment decisions.

## Estimate a target policy from logged outcomes

Keep the sampled `action` and its `action_probability` from each `OutcomeService.DecideBatch` answer, plus the original context needed to evaluate the target policy. Join the action to its eventual observed outcome. Do **not** substitute the greedy `answer`, `exploratory` flag, confidence, or a predicted utility. The logged probability already includes exploration and ties.

```gsharp
// One logged answer object (not the entire batch response).
let answer = Js.Parse(`{"answer":"a","action":"b","action_probability":0.25}`)!!.AsObject()
let first = LoggedOutcome.FromAnswer(answer, 3.0, action -> if action == "b" { 0.75 } else { 0.25 })
let estimate = OffPolicy.Estimate([]LoggedOutcome{
    first,
    LoggedOutcome("a", 0.5, -2.0, 0.5),
    LoggedOutcome("b", 0.25, 99.0, 0.0)
})
```

`LoggedOutcome(action, actionProbability, outcome, targetProbability)` uses the probability assigned to that same action by each policy **in that row's context**. With weights `w = targetProbability / actionProbability` and outcomes `r`:

| Result | Formula | Example |
| --- | --- | --- |
| `Ips` | `sum(w*r) / Count` | 7/3 |
| `Snips` | `sum(w*r) / sum(w)` | 7/4 |
| `EffectiveSampleSize` | `sum(w)^2 / sum(w^2)` | 1.6 |
| `PositiveWeightCount`, `Count`, `MaxWeight` | overlap and weight diagnostics | 2, 3, 3 |

Zero target probability still counts in the IPS denominator. There is no clipping or sign change for costs. `Estimate` rejects nonfinite inputs/results, invalid probabilities, zero logging propensity, a target disagreeing with a deterministic logger, and empty or all-zero-weight samples.

IPS and SNIPS scale weighted rewards separately from the weights used for effective sample size. For example, two unit-weight rewards of `1e308` average to `1e308` even though their sum would overflow. `Estimate` throws `ArgumentException` if a nonzero result would round to zero or if scaling would discard a nonzero term in a sum with both signs. Exact cancellation still returns zero.

**Check overlap before estimating.** Every action the target may take must have positive logging probability in that context. Observed actions alone cannot prove this. Use representative logs with complete outcomes and a target fixed independently of those outcomes. Large maximum weights or low effective sample size indicate unstable estimates, not confidence bounds.

## Monitor a bounded window

```gsharp
let monitor = PopulationDriftMonitor(referenceVectors, windowSize: 128)
for vector in incomingVectors {
    monitor.Observe(vector)
    if monitor.Ready {
        let shift = monitor.Evaluate(bandwidth: 1.0, permutations: 199, seed: 42, alpha: 0.05)
        Console.WriteLine("MMD=${shift.EffectSize}, p=${shift.PValue}, shifted=${shift.Shifted}")
        monitor.Reset() // optional: collect a fresh, disjoint window
    }
}
```

The fixed baseline and rolling window each hold 2–512 vectors. Inputs are copied, must be finite, and must share dimensions and representation. `Count` saturates at the window size. `Evaluate` requires a full window and delegates to `SpaceOps.PopulationShift` in arrival order. Without `Reset`, each new vector evicts the oldest. Serialize observations, tests and resets; choose your test cadence explicitly. `Evaluate` and `OffPolicy.Estimate` accept a cancellation token.

The permutation p-value is **not** the probability that drift occurred. Repeated tests increase false alarms; overlapping windows also share observations. Choose an alert rule before monitoring. Input drift alone does not show a loss of model quality or trigger training.

See [ADR-0018](adr/0018-online-learning.md) for the design trade-offs.
