"""Generate golden parity fixtures for Hyperplane from the Venn Python reference.

Run once, with numpy, torch, scikit-learn and safetensors installed, and the venn-vdm source on PYTHONPATH:

    PYTHONPATH=/path/to/venn-vdm python scripts/gen_fixtures.py

The fixtures are small JSON files under test/Hyperplane.Tests/Fixtures. They cover deterministic math only;
seeded training paths use a different random generator and are tested by behaviour, not by bit parity.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

OUT = Path(__file__).resolve().parent.parent / "test" / "Hyperplane.Tests" / "Fixtures"


def unit(rows):
    rows = np.asarray(rows, dtype=np.float64)
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def dump(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")


def numerics():
    from torch.nn import functional as F

    x = [-3.0, -0.5, 0.0, 0.25, 1.0, 2.5, 7.0]
    t = torch.tensor(x, dtype=torch.float64)
    dump("numerics.json", {
        "x": x,
        "gelu": F.gelu(t).tolist(),
        "softmax": torch.softmax(t / 0.7, -1).tolist(),
        "logsumexp": float(torch.logsumexp(t, 0)),
        "quantiles": {str(q): float(np.quantile(x, q)) for q in (0.1, 0.5, 0.9, 0.95)},
    })


def head():
    from venn.heads.abstention import CosineAbstention
    from venn.heads.calibration import fit_temperature
    from venn.index.apply import PreparedQuestion

    torch.manual_seed(7)
    d, hidden = 8, 6
    model = CosineAbstention(0.07, 0.3, dimensions=d, hidden=hidden).eval()
    with torch.no_grad():
        for p in model.none.parameters():
            p.copy_(torch.randn_like(p) * 0.3)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(OUT / "tiny_head.safetensors"))
    rng = np.random.default_rng(3)
    question = rng.normal(size=d).astype(np.float32)
    options = rng.normal(size=(4, d)).astype(np.float32)
    states = unit(rng.normal(size=(5, d))).astype(np.float32)
    prepared = PreparedQuestion(model, torch.tensor(question), torch.tensor(options), temperature=1.3)
    logits = prepared.logits(torch.tensor(states)).double()
    probs = torch.cat([p for _, p in prepared.stream(states)]).double()
    targets = [0, 2, 1, 3, 4]
    dump("tiny_head.json", {
        "question": question.tolist(), "options": options.tolist(), "states": states.tolist(),
        "logits": logits.tolist(), "probabilities": probs.tolist(),
        "prepared_options": prepared.options.double().tolist(),
        "fit_targets": targets,
        "fit_temperature": fit_temperature(logits.numpy(), targets),
    })


def venn1(directory):
    """Real venn-1 head logits for seeded random inputs (the test runs only when HYPERPLANE_VENN1_DIR is set)."""
    from venn.heads.abstention import CosineAbstention
    from venn.index.apply import PreparedQuestion
    from venn.runtime import load_weights

    config = json.loads((Path(directory) / "config.json").read_text())
    model = CosineAbstention(config["baseline"]["temperature"], config["baseline"]["none_logit"]).eval()
    model.load_state_dict(load_weights(Path(directory) / "universal.safetensors"))
    rng = np.random.default_rng(11)
    question = unit(rng.normal(size=768)).astype(np.float32)
    options = unit(rng.normal(size=(3, 768))).astype(np.float32)
    states = unit(rng.normal(size=(2, 768)) + options[:2]).astype(np.float32)
    prepared = PreparedQuestion(model, torch.tensor(question), torch.tensor(options))
    dump("venn1_head.json", {
        "question": [round(float(v), 7) for v in question], "options": np.round(options, 7).tolist(),
        "states": np.round(states, 7).tolist(),
        "logits": prepared.logits(torch.tensor(np.round(states, 7))).double().tolist(),
    })


def outcome_head():
    """Fixed Venn forward/loss/gradient weights, including PyTorch's state-dict digest order."""
    import hashlib
    from torch.nn import functional as F
    from venn.heads.outcome import BilinearHead, digest

    rng = np.random.default_rng(505)
    states = unit(rng.standard_normal((240, 12))).astype(np.float32)
    options = unit(rng.standard_normal((4, 12))).astype(np.float32)
    scores = states @ options.T
    chosen = np.array([int(np.argmax(scores[i])) if i % 4 != 0 else int(rng.integers(0, 4))
                       for i in range(240)], dtype=np.int64)
    # Preserve the independent reference's RNG sequence before drawing fixed model weights.
    for i in range(240):
        rng.standard_normal()
    left = rng.standard_normal((4, 12)) * 0.1
    right = rng.standard_normal((4, 12)) * 0.1
    bias = float(rng.standard_normal() * 0.05)
    model = BilinearHead(12, 12, 4).double()
    with torch.no_grad():
        model.left.weight.copy_(torch.tensor(left))
        model.right.weight.copy_(torch.tensor(right))
        model.bias.fill_(bias)
    x = torch.tensor(states[:20], dtype=torch.float64)
    a = torch.tensor(options, dtype=torch.float64)
    y = torch.tensor(chosen[:20])
    weights = torch.linspace(0.5, 2.0, 20, dtype=torch.float64)
    result = {"states": states[:20].tolist(), "options": options.tolist(), "labels": chosen[:20].tolist(),
              "left": left.tolist(), "right": right.tolist(), "bias": bias, "weights": weights.tolist(),
              "logits": model(x, a).detach().tolist()}
    for name, weighted in (("u", False), ("w", True)):
        model.zero_grad()
        losses = F.cross_entropy(model(x, a), y, reduction="none")
        loss = (losses * weights).sum() / weights.sum() if weighted else losses.mean()
        loss.backward()
        result["loss_" + name] = float(loss.detach())
        result["grad_" + name] = {"left": model.left.weight.grad.tolist(),
                                  "right": model.right.weight.grad.tolist(), "bias": [float(model.bias.grad)]}
    result["digest"] = digest(model.float())
    result["legacy_digest"] = hashlib.sha256(
        left.astype(np.float32).tobytes() + right.astype(np.float32).tobytes()
        + np.array([bias], dtype=np.float32).tobytes()).hexdigest()
    dump("outcome_head.json", result)


def venn1_decisions(directory):
    """Real-head native/API golden answers; the corresponding tests are artifact-gated."""
    from venn.heads.abstention import CosineAbstention
    from venn.runtime import load_weights
    from venn.server import DecisionService
    from venn.index.apply import PreparedQuestion

    config = json.loads((Path(directory) / "config.json").read_text())
    head = CosineAbstention(config["baseline"]["temperature"], config["baseline"]["none_logit"], 768, 512)
    head.load_state_dict(load_weights(Path(directory) / "universal.safetensors"))
    head.eval()
    rng = np.random.default_rng(101)
    q = unit(rng.standard_normal(768)).astype(np.float32)
    options = unit(rng.standard_normal((5, 768))).astype(np.float32)
    states = unit(rng.standard_normal((6, 768))).astype(np.float32)
    service = DecisionService.__new__(DecisionService)
    service.head = service.registration_universal = head
    service.generic = float(config["choice_temperature"])
    service.calibrations, service.families, service.questions = {}, {}, {}
    service.prepared, service.indices = {}, {}
    service.prewarm_count, service.dimensions, service.device, service.embedder = 0, 768, "cpu", None
    labels = ["alpha", "beta", "gamma", "delta", "epsilon"]
    opts = [{"label": label, "vector": vector.tolist()} for label, vector in zip(labels, options)]
    questions = {}
    for name, kind, extra in [
        ("choice", "Choice", {}), ("choice_thr", "Choice", {"threshold": 0.99}),
        ("score_custom", "Score", {"scores": [-2.0, -0.5, 0.0, 1.5, 4.0]}),
        ("score_default", "Score", {}), ("noul", "Noul", {}), ("noul_thr", "Noul", {"threshold": 0.25}),
    ]:
        questions[name] = {"type": kind, "instructions_vec": q.tolist(), "options": opts, **extra}
    answers = service.decide({"state": {"vector": states[0].tolist()}, "questions": questions})["answers"]
    with torch.inference_mode():
        binary = PreparedQuestion(head, torch.tensor(q), torch.tensor(options[:2])).logits(torch.tensor(states[:1]))
        api_noul_probability = float((binary[:, :2] / service.generic).softmax(-1)[0, 1])
    dump("venn1_decisions.json", {"question": q.tolist(), "options": options.tolist(),
                                  "state": states[0].tolist(), "answers": answers,
                                  "api_noul_probability": api_noul_probability})


def history():
    from venn.history import EventHistory

    floats = [0.1, 1.0, -2.5, 1e-05, 0.0001, 123456789012345.6, 1e16, 1.5e-300, 3.141592653589793, 1e22, -0.0, 2.0**60]
    raws = [
        r'{"decision": {"answer": "a", "probability": 0.25}, "note": "caf\u00e9 \"quoted\"\\n", "values": [1, 2.0, 1e-7, true, null]}',
        r'{"z": 1, "a": {"y": [], "b": {}}, "tab": "\t", "big": 12345678901234567890}',
    ]
    events = []
    h = EventHistory()
    parent = None
    for i, raw in enumerate(raws):
        provenance = {"source": "fixture", "revision": "r1"}
        event_id = h.append(parent=parent, branch="main", kind=f"k{i}", payload=json.loads(raw),
                            provenance=provenance, observed=i == 0)
        events.append({"payload": raw, "id": event_id})
        parent = event_id
    dump("history.json", {"floats": floats, "reprs": [repr(f) for f in floats], "events": events})


def decisions():
    """End-to-end DecisionService.decide and Decisions API answers over the tiny head with a table embedder."""
    import hashlib

    from safetensors.torch import load_file

    from venn import decisions as api
    from venn.heads.abstention import CosineAbstention
    from venn.outcomes import OutcomeService
    from venn.reader import REVISION
    from venn.server import DecisionService

    d = 8
    model = CosineAbstention(0.07, 0.3, dimensions=d, hidden=6).eval()
    model.load_state_dict(load_file(str(OUT / "tiny_head.safetensors")))
    service = object.__new__(DecisionService)
    service.head, service.generic, service.dimensions = model, 0.9, d
    service.calibrations = {"/Score": 0.8, "/NearestReference": 0.05}
    service.indexes, service.questions, service.prepared, service.families = {}, {}, {}, {}
    service.prewarm_count, service.embed_count, service.embedder = 0, 0, None
    service.outcome_service = OutcomeService()
    table = {}

    def embed(texts, prompt="Classification"):
        rows = []
        for t in texts:
            if t not in table:
                seed = int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)
                table[t] = np.random.default_rng(seed).normal(size=d).astype(np.float32).round(6).tolist()
            rows.append(np.array(table[t], dtype=np.float32))
        return np.array(rows)

    service.embed = embed
    rng = np.random.default_rng(21)

    def vec(n=None):
        shape = (d,) if n is None else (n, d)
        return np.round(rng.normal(size=shape), 6).tolist()

    options = [{"label": name, "vector": vec()} for name in ("red", "green", "blue")]
    ids = [f"doc-{i}" for i in range(12)]
    index_rows = vec(12)
    index_outcomes = ["cat", "dog", "bird"] * 4
    handle = service.register_index(index_rows, ids, index_outcomes)
    cluster = (np.array(vec(9)) * 0.2 + 1.0).round(6).tolist()
    requests = [
        {"state": vec(), "questions": {
            "pick": {"type": "Choice", "instructions_vec": vec(), "options": options},
            "pick_threshold": {"type": "Choice", "instructions_vec": vec(), "options": options, "threshold": 0.9},
            "rate": {"type": "Score", "instructions_vec": vec(), "options": options, "scores": [1, 5, 10]},
            "rate_default": {"type": "Score", "instructions_vec": vec(), "options": options},
            "scope": {"type": "Noul", "instructions_vec": vec(), "options": options[:2]},
            "near": {"type": "NearestReference", "index_ref": "$INDEX", "k": 4},
            "member": {"type": "SetMembership", "members": cluster},
        }},
        {"state": {"vectors": vec(6)}, "questions": {
            "apply": {"type": "IndexApply", "instructions_vec": vec(), "options": options, "row_cap": 4, "batch_size": 3},
            "odd": {"type": "SetMembership"},
            "odd_knn": {"type": "SetMembership", "method": "knn5", "outliers": 1},
            "shift": {"type": "PopulationShift", "batch_b": (np.array(vec(5)) + 2).round(6).tolist()},
        }},
        {"state": {"index_ref": "$INDEX"}, "questions": {
            "apply": {"type": "IndexApply", "instructions_vec": vec(), "options": options, "threshold": 0.6},
        }},
        {"state": "a short note about the weather", "model": "google/embeddinggemma-2", "questions": {
            "topic": {"type": "Choice", "options": ["weather", "sports", "finance"]},
        }},
    ]
    cases = []
    for request in requests:
        native = json.loads(json.dumps(request).replace("$INDEX", handle))
        response = service.decide(native)
        response = json.loads(json.dumps(response).replace(handle, "$INDEX"))
        cases.append({"request": request, "response": response})
    api_requests = [
        {"model": "venn-1", "state": "The invoice is overdue by two weeks", "questions": {
            "kind": {"type": "choice", "instructions": "What is this about?", "criteria": {"billing": "Money owed", "support": "A technical problem", "other": None}},
            "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["not urgent", "somewhat", "very urgent"]},
            "late": {"type": "noul", "instructions": "Is a payment late?"},
            "noul_criteria": {"type": "noul", "instructions": "Q", "criteria": {"true": {"b": 1, "a": [1.5, "x"]}, "false": "no"}},
        }},
        {"model": "venn-latest", "state": {"z": 1, "a": "b"}, "questions": {
            "pick": {"type": "choice", "instructions": "Pick", "criteria": {"none": "Nothing at all", "x": "Something"}},
        }},
    ]
    api_cases = []
    for request in api_requests:
        response = api.decide(service, json.loads(json.dumps(request)))
        response.pop("id")
        api_cases.append({"request": request, "response": response})
    dump("decisions.json", {"dimensions": d, "generic_temperature": 0.9, "calibrations": service.calibrations,
                            "index": {"vectors": index_rows, "ids": ids, "outcomes": index_outcomes},
                            "table": table, "cases": cases, "api_cases": api_cases})
def linear():
    """Multinomial logistic regression solutions for fixed penalties (the CV path uses numpy's generator; not compared)."""
    from venn.heads.linear_choice import fit_multinomial, logits

    rng = np.random.default_rng(5)
    n, d, classes = 60, 6, 3
    y = np.arange(n) % classes
    centres = rng.normal(size=(classes, d))
    X = unit(centres[y] + 1.2 * rng.normal(size=(n, d)))
    weights = 0.5 + rng.random(n)
    test = unit(rng.normal(size=(5, d)))
    fits = []
    for C, w in ((0.1, None), (1.0, None), (10.0, weights)):
        W, b = fit_multinomial(X, y, classes, C, w)
        fits.append({"C": C, "weighted": w is not None, "W": W.tolist(), "b": b.tolist(), "test_logits": logits(test, W, b).tolist()})
    dump("linear_family.json", {"X": X.tolist(), "y": y.tolist(), "weights": weights.tolist(), "classes": classes,
                                "test": test.tolist(), "fits": fits})


def regression():
    """Closed-form ridge and kernel ridge, design, input features, interval offsets, Wilson, Spearman and checksums."""
    from venn.heads import regression as r

    rng = np.random.default_rng(9)
    n, d = 40, 5
    X = unit(rng.normal(size=(n, d)))
    y = X @ rng.normal(size=d) * 3 + 0.3 * rng.normal(size=n) + 1.5
    test = unit(rng.normal(size=(4, d)))
    coef, intercept = r.fit_ridge(X, y, 0.5)
    dual, mu = r.fit_kernel(X, y, 0.1, 1.0)
    kernel = {"form": "kernel_ridge", "X": X, "dual": dual, "mu": mu, "gamma": 1.0}
    texts = ["one", "two words", "  three   spaced words ", "", "a much longer sentence with quite a few words in it"]
    names = ["log_words", "log_chars"]
    features = r.input_features(texts, names)
    extra = rng.normal(size=(n, 2))
    stats = (extra.mean(0), extra.std(0) + 1e-9)
    designed = r.design(X, extra, stats, 0.3)
    extended_ridge = r._fit("ridge", designed, y, 1.0, None)
    residuals = rng.normal(size=25)
    ties_a = [1.0, 2.0, 2.0, 3.0, 5.0, 5.0, 5.0, 0.5]
    ties_b = [0.3, 0.1, 0.4, 0.4, 0.9, 1.2, 0.2, 0.0]
    head = {"form": "kernel_ridge", "X": X, "dual": dual, "mu": mu, "gamma": 1.0, "extra_mean": stats[0], "extra_sd": stats[1],
            "scale": 0.3, "inputs": names, "offsets": [-0.25, 0.5], "calibrated": False}
    dump("regression_family.json", {
        "X": X.tolist(), "y": y.tolist(), "test": test.tolist(),
        "ridge_alpha": 0.5, "coef": coef.tolist(), "intercept": intercept, "ridge_test": r.predict(coef, intercept, test).tolist(),
        "ridge_checksum": r.checksum(coef, intercept),
        "kernel_alpha": 0.1, "kernel_gamma": 1.0, "dual": dual.tolist(), "mu": mu, "kernel_test": r.predict_head(kernel, test).tolist(),
        "texts": texts, "input_names": names, "features": features.tolist(),
        "extra": extra.tolist(), "extra_mean": stats[0].tolist(), "extra_sd": stats[1].tolist(), "design_scale": 0.3,
        "design_row0": designed[0].tolist(),
        "extended_coef": extended_ridge["coef"].tolist(), "extended_intercept": extended_ridge["intercept"],
        "residuals": residuals.tolist(), "offsets": r.interval(residuals, 0)[0],
        "wilson": r.wilson(17, 25), "rmse": r.rmse(y, r.predict(coef, intercept, X)),
        "ties_a": ties_a, "ties_b": ties_b, "spearman": r.spearman(ties_a, ties_b),
        "head_offsets": head["offsets"], "head_scale": head["scale"], "extended_checksum": r.extended_checksum(head),
    })


def residual():
    """Tiny FamilyScorer (bilinear and MLP variants) in float64: logits, weighted CE loss and every parameter gradient."""
    from torch.nn import functional as F

    from venn.heads.abstention import CosineAbstention
    from venn.heads.family import FamilyScorer

    torch.manual_seed(11)
    d, hu = 8, 6
    universal = CosineAbstention(0.07, 0.3, dimensions=d, hidden=hu)
    with torch.no_grad():
        for p in universal.none.parameters():
            p.copy_(torch.randn_like(p) * 0.3)
    universal = universal.double().eval()
    rng = np.random.default_rng(5)
    question = rng.normal(size=d).astype(np.float32)
    option_vectors = unit(rng.normal(size=(5, d))).astype(np.float32)
    states = unit(rng.normal(size=(4, d))).astype(np.float32)
    rows = [0, 1, 2, 3]
    options = [[0, 1, 2, 3], [4, 2, 4, 4], [1, 3, 4, 1], [2, 0, 1, 3]]
    mask = [[True] * 4, [True, True, False, False], [True, True, True, False], [True] * 4]
    targets = [2, 4, 0, 1]
    weights = [1.0, 0.5, 2.0, 1.0]
    bound = [3, 1, 4]
    s = torch.tensor(states, dtype=torch.float64)[rows]
    q = torch.tensor(question, dtype=torch.float64).expand(len(rows), -1)
    o = torch.tensor(option_vectors, dtype=torch.float64)[torch.tensor(options)]
    m = torch.tensor(mask)
    t = torch.tensor(targets)
    w = torch.tensor(weights, dtype=torch.float64)
    variants = {}
    for variant, examples in (("bilinear", 10), ("mlp", 5000)):
        torch.manual_seed(13)
        model = FamilyScorer(examples, d, rank=3, hidden=5)
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(torch.randn_like(p) * 0.4)
        model = model.double()
        out = model(s, q, o, m, universal)
        loss = (F.cross_entropy(out, t, reduction="none") * w).sum() / w.sum()
        loss.backward()
        with torch.no_grad():
            bs = torch.tensor(states, dtype=torch.float64)
            bound_logits = model(bs, torch.tensor(question, dtype=torch.float64).expand(len(bs), -1),
                                 torch.tensor(option_vectors[bound], dtype=torch.float64).expand(len(bs), -1, -1),
                                 torch.ones(len(bs), len(bound), dtype=torch.bool), universal)
        variants[variant] = {
            "params": {k: v.detach().flatten().tolist() for k, v in model.named_parameters()},
            "grads": {k: v.grad.flatten().tolist() for k, v in model.named_parameters()},
            "logits": out.detach().tolist(), "loss": float(loss.detach()), "bound_logits": bound_logits.tolist(),
        }
    head = {k: v.flatten().tolist() for k, v in universal.state_dict().items()}
    baseline = universal(s, q, o, m).detach().tolist()
    dump("residual.json", {
        "dimensions": d, "universal_hidden": hu, "universal": head, "universal_logits": baseline,
        "question": question.tolist(), "option_vectors": option_vectors.tolist(), "states": states.tolist(),
        "rows": rows, "options": options, "mask": mask, "targets": targets, "weights": weights, "bound": bound,
        "rank": 3, "hidden": 5, "variants": variants,
    })


if __name__ == "__main__":
    import os
    import sys

    numerics()
    head()
    history()
    decisions()
    linear()
    regression()
    residual()
    outcome_head()
    if os.environ.get("HYPERPLANE_VENN1_DIR"):
        venn1(os.environ["HYPERPLANE_VENN1_DIR"])
        venn1_decisions(os.environ["HYPERPLANE_VENN1_DIR"])
    else:
        print("HYPERPLANE_VENN1_DIR not set; keeping the existing venn1_head.json", file=sys.stderr)
    print(f"wrote fixtures to {OUT}")
