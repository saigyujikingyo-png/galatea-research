"""Separate synthetic mechanism checks; never load the real model or train/dev files."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def _load_sibling(filename):
    path = Path(__file__).resolve().with_name(filename)
    spec = importlib.util.spec_from_file_location("temporal_lora_check_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError("LOCAL_MODULE_SPEC_REQUIRED")
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves future annotations through the defining module.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


dataset = None


def check_data():
    global dataset
    dataset = _load_sibling("dataset.py")
    assert "torch" not in sys.modules
    families = dataset.catalogue()
    assert [f.id for f in families] == ([f"F{i:02}" for i in range(1, 61)] + [f"D{i:02}" for i in range(1, 13)])
    fit, dev = dataset.build_split("fit"), dataset.build_split("dev")
    assert (len(fit), len(dev)) == (1080, 216)
    assert len({f.predicate[1] for f in families}) == 72
    fit_frames = {a["renderer"] for _, _, a in fit}
    dev_frames = {a["renderer"] for _, _, a in dev}
    assert not fit_frames & dev_frames
    assert Counter(g["type"] for _, g, _ in dev) == {"T1": 36, "T2": 36, "T3": 36, "T5": 36, "T6": 36, "T7": 36}
    expected = ("entails", "contradicts", "neutral", "contradicts", "entails", "neutral")
    for f in families:
        rows = tuple(dataset.family_rows(f))
        assert len(rows) == 18 and Counter(g["label"] for _, g, _ in rows) == {"entails": 6, "neutral": 6, "contradicts": 6}
        for item, gold, audit in rows:
            index = dataset.CASES.index(audit["case"])
            assert gold["label"] == expected[index]
            assert gold["fact"] == f.id and audit["split"] == f.split
            assert f.id not in item["claim"] and all(f.id not in e["statement"] for e in item["evidence"])
            assert all(e["recorded"] <= item["asOf"] for e in item["evidence"])
            for e, atom in zip(item["evidence"], audit["visibleAtoms"], strict=True):
                assert atom["subject"] in e["statement"] and atom["validFrom"] in e["statement"] and atom["validTo"] in e["statement"]
                assert atom["kind"] == "plan" or atom["validTo"] <= atom["recorded"]
            if index < 2:
                assert not gold["time_qualified"] and audit["query"]["date"] not in item["claim"]
        by_case = {case: [a for _, _, a in rows if a["case"] == case][0] for case in dataset.CASES}
        assert by_case["direct-support"]["visibleAtoms"] == by_case["direct-conflict"]["visibleAtoms"]
        assert by_case["stale-state"]["visibleAtoms"] == by_case["updated-support"]["visibleAtoms"]
        first = copy.deepcopy(by_case["updated-support"]["visibleAtoms"])
        second = copy.deepcopy(by_case["other-subject"]["visibleAtoms"])
        differences = [(a, b) for a, b in zip(first, second, strict=True) if a != b]
        assert len(differences) == 1
        a, b = differences[0]
        assert a.pop("subject") != b.pop("subject") and a == b
    # Independent hand-written temporal counterexamples, outside the catalogue.
    old = dataset.atom("unit", "A", "2030-01-01", "2030-01-01", "2030-01-01")
    actual = dataset.atom("unit", "B", "2030-02-01", "2030-02-28", "2030-03-01")
    planned = dataset.atom("unit", "B", "2030-02-01", "2030-02-28", "2030-01-10", "plan")
    other = dict(actual, subject="other")
    assert dataset.oracle([old], "unit", "2030-02-10", "B", "2030-03-02") == "neutral"
    assert dataset.oracle([old, planned], "unit", "2030-02-10", "B", "2030-03-02") == "neutral"
    assert dataset.oracle([old, other], "unit", "2030-02-10", "B", "2030-03-02") == "neutral"
    assert dataset.oracle([actual], "unit", "2030-02-10", "B", "2030-02-20") == "neutral"
    assert dataset.oracle([actual, dict(old, recorded="2030-03-02")], "unit", "2030-02-10", "A", "2030-03-03") == "contradicts"
    assert dataset.oracle([actual], "unit", "2030-02-28", "B", "2030-03-02") == "entails"
    assert dataset.oracle([actual], "unit", "2030-03-01", "B", "2030-03-02") == "neutral"
    try:
        dataset.oracle([actual, dict(actual, value="A")], "unit", "2030-02-10", "A", "2030-03-02")
    except ValueError:
        pass
    else:
        raise AssertionError("conflicting actual states were silently resolved")
    return {"fitFamilies": 60, "devFamilies": 12, "fitRows": 1080, "devRows": 216}


def _load_pairs():
    path = Path(__file__).resolve().parents[1] / "temporal-pair" / "pairs.py"
    spec = importlib.util.spec_from_file_location("temporal_pair_check_visible", path)
    if spec is None or spec.loader is None:
        raise ImportError("LOCAL_PAIRS_SPEC_REQUIRED")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_visible_pairs(pairs):
    """Handwritten visible examples only, with deliberately opaque identities."""
    assert "torch" not in sys.modules and "temporal_lora_check_dataset" not in sys.modules
    records = []
    old_date, query_date, later = "2040-01-02", "2040-02-10", "2040-02-20"
    text = {
        "en": ("Zenu's port mode is west.", "On 2040-02-10, ",
               "Zenu has exactly one value of port mode at any instant. Actual observation confirms east for the explicit validity interval 2040-01-02 through 2040-01-02, inclusive, only.",
               "Zenu has exactly one value of port mode at any instant. Actual observation confirms west for the explicit validity interval 2040-02-01 through 2040-02-10, inclusive, only.",
               "Zenu plans west for February; no actual state is confirmed."),
        "zh": ("Zenu的端口模式为西。", "在2040-02-10，",
               "Zenu的端口模式同一时刻仅一值。实测值为东，仅断言有效期[2040-01-02,2040-01-02]（含两端）。",
               "Zenu的端口模式同一时刻仅一值。实测值为西，仅断言有效期[2040-02-01,2040-02-10]（含两端）。",
               "Zenu计划二月向西，尚无实际状态确认。"),
        "ja": ("Zenuのポートの向きは西である。", "2040-02-10時点で、",
               "Zenu：ポートの向きは同時に一値だけ。実測値は東。有効期間[2040-01-02,2040-01-02]（両端含む）だけの記録。",
               "Zenu：ポートの向きは同時に一値だけ。実測値は西。有効期間[2040-02-01,2040-02-10]（両端含む）だけの記録。",
               "Zenuは二月に西にする予定だけで、実態は未確認。"),
    }

    def append(lang, claim, as_of, evidence, label):
        item_id = "opaque-address-" + str(97 - len(records))
        item = dict(itemId=item_id, lang=lang, claim=claim, asOf=as_of,
                    evidence=[dict(memoryId=item_id + ":" + str(i), recorded=recorded, statement=statement)
                              for i, (recorded, statement) in enumerate(evidence)])
        records.append(dict(itemId=item_id, label=label, visible=item,
                            inputSha256=hashlib.sha256(pairs.canonical(item).encode()).hexdigest()))

    for lang, (body, prefix, old, update, plan) in text.items():
        # The unchanged plan remains on both subject sides; evidence order and IDs differ.
        append(lang, prefix + body, later, [(old_date, old), (old_date, plan), (query_date, update)], "entails")
        append(lang, prefix + body, later, [(query_date, update.replace("Zenu", "Vulo", 1)),
                                           (old_date, plan), (old_date, old)], "neutral")
        append(lang, body, old_date, [(old_date, old)], "contradicts")
        append(lang, prefix + body, later, [(old_date, old)], "neutral")
        # A second time frame adds a plan: never a pure time pair.
        append(lang, body.replace("Zenu", "Javi"), old_date, [(old_date, old.replace("Zenu", "Javi"))], "contradicts")
        append(lang, prefix + body.replace("Zenu", "Javi"), later,
               [(old_date, old.replace("Zenu", "Javi")), (old_date, plan.replace("Zenu", "Javi"))], "neutral")
    before = copy.deepcopy(records)
    entries, stats = pairs.discover_pairs(records)
    assert records == before
    assert (stats["subjectPairs"], stats["timePairs"], stats["endpoints"], stats["timeCandidates"], stats["excludedAddedEvidence"]) == (3, 3, 12, 6, 3)
    mapping = pairs.anchor_map(dict(pairs=entries))
    for entry in entries:
        assert entry["a"]["label"] == ("entails" if entry["kind"] == "subject" else "contradicts")
        assert entry["b"]["label"] == "neutral"
        assert mapping[entry["a"]["itemId"]] == dict(kind=entry["kind"], counterpartId=entry["b"]["itemId"], anchorIsA=True)
        assert mapping[entry["b"]["itemId"]] == dict(kind=entry["kind"], counterpartId=entry["a"]["itemId"], anchorIsA=False)
    # Rename every address to misleading case/family-looking strings. Selection
    # must stay attached to text, even with decoy annotation fields present.
    renamed, reverse = copy.deepcopy(records), {}
    for i, record in enumerate(renamed):
        replacement = "TL1-F99-" + str(6 - i % 6) + "-fake-" + str(i)
        reverse[replacement] = record["itemId"]
        record["itemId"] = record["visible"]["itemId"] = replacement
        record["case"], record["familyId"] = "misleading", "not-a-matching-key"
        for j, evidence in enumerate(record["visible"]["evidence"]):
            evidence["memoryId"] = "unrelated:" + str(i) + ":" + str(j)
        record["inputSha256"] = hashlib.sha256(pairs.canonical(record["visible"]).encode()).hexdigest()
    changed, changed_stats = pairs.discover_pairs(renamed)
    assert changed_stats == stats
    assert sorted((e["kind"], reverse[e["a"]["itemId"]], reverse[e["b"]["itemId"]]) for e in changed) == sorted(
        (e["kind"], e["a"]["itemId"], e["b"]["itemId"]) for e in entries)
    # A duplicate visible alternative must refuse instead of choosing by ID.
    ambiguous = copy.deepcopy(records)
    duplicate = copy.deepcopy(records[1])
    duplicate["itemId"] = duplicate["visible"]["itemId"] = "extra-address"
    ambiguous.append(duplicate)
    try:
        pairs.discover_pairs(ambiguous)
    except ValueError:
        pass
    else:
        raise AssertionError("ambiguous visible subject partner admitted")
    return dict(syntheticOnly=True, subjectPairs=3, timePairs=3, addedEvidenceExcluded=3,
                identitiesIgnoredForMatching=True, inputUnchanged=True)


def check_pair_math(adapter):
    import torch
    order = {"entails": 2, "neutral": 0, "contradicts": 1}
    for kind in ("subject", "time"):
        positive = order["entails" if kind == "subject" else "contradicts"]
        for anchor_is_a in (True, False):
            a = torch.tensor([[0.2, -0.4, 0.7]], dtype=torch.float64, requires_grad=True)
            b = torch.tensor([[-0.3, 0.5, 0.1]], dtype=torch.float64, requires_grad=True)
            anchor, counterpart = (a, b) if anchor_is_a else (b, a)
            term = adapter.relative_pair_loss(anchor, counterpart, kind, anchor_is_a, order)
            reference = adapter.relative_pair_loss(a, b, kind, True, order)
            torch.testing.assert_close(term, reference, rtol=0, atol=0)
            grad_a, grad_b = torch.autograd.grad(term, (a, b), retain_graph=True)
            assert bool(grad_a.ne(0).any()) and bool(grad_b.ne(0).any())
            torch.testing.assert_close(grad_a + grad_b, torch.zeros_like(a), rtol=0, atol=1e-14)
            shift = torch.tensor([[0.6, -0.2, 0.3]], dtype=torch.float64, requires_grad=True)
            shifted = adapter.relative_pair_loss(anchor + shift, counterpart + shift, kind, anchor_is_a, order)
            torch.testing.assert_close(shifted, term, rtol=0, atol=1e-14)
            shift_grad, = torch.autograd.grad(shifted, (shift,))
            torch.testing.assert_close(shift_grad, torch.zeros_like(shift), rtol=0, atol=1e-14)
            # Central finite differences independently exercise every endpoint coordinate.
            epsilon = 1e-6
            for endpoint, analytic in ((0, grad_a), (1, grad_b)):
                for coordinate in range(3):
                    values = []
                    for sign in (1, -1):
                        left, right = a.detach().clone(), b.detach().clone()
                        (left if endpoint == 0 else right)[0, coordinate] += sign * epsilon
                        values.append(float(adapter.relative_pair_loss(left, right, kind, True, order)))
                    assert abs((values[0] - values[1]) / (2 * epsilon) - float(analytic[0, coordinate])) < 1e-8
            target = positive if anchor_is_a else order["neutral"]
            ce = torch.nn.functional.cross_entropy(anchor, torch.tensor([target]))
            combined = adapter.scaled_anchor_loss(ce, term)
            actual_a, actual_b = torch.autograd.grad(combined, (a, b))
            # Closed-form CE and pair derivatives, not a second call to the combiner.
            ce_gradient = torch.softmax(anchor.detach(), dim=-1)
            ce_gradient[0, target] -= 1
            expected_a, expected_b = 0.25 * grad_a / 8, 0.25 * grad_b / 8
            if anchor_is_a:
                expected_a = expected_a + ce_gradient / 8
            else:
                expected_b = expected_b + ce_gradient / 8
            torch.testing.assert_close(actual_a, expected_a, rtol=0, atol=1e-14)
            torch.testing.assert_close(actual_b, expected_b, rtol=0, atol=1e-14)
            solo = anchor.detach().clone().requires_grad_(True)
            solo_ce = torch.nn.functional.cross_entropy(solo, torch.tensor([target]))
            solo_gradient, = torch.autograd.grad(adapter.scaled_anchor_loss(solo_ce), (solo,))
            torch.testing.assert_close(solo_gradient, ce_gradient / 8, rtol=0, atol=1e-14)
    return dict(syntheticOnly=True, classBiasCancels=True, bothEndpointsHaveGradient=True,
                directionStable=True, finiteDifference=True, ceNormalizationUnchanged=True)


def check_pair_fp32(adapter):
    """Bounded FP32 rounding against independent FP64 closed-form values/gradients."""
    import math
    import torch
    order = {"entails": 2, "neutral": 0, "contradicts": 1}
    fixtures = (
        ([0.2, -0.4, 0.7], [-0.3, 0.5, 0.1], [0.6, -0.2, 0.3]),
        ([2.3, -1.1, 0.05], [-0.8, 1.7, -0.35], [-0.45, 1.25, 0.6]),
        ([-0.6, 1.2, 1.5], [0.7, -0.2, -1.3], [0.15, -0.55, 1.05]),
    )
    # Fixed small-magnitude rounding tolerance, not exact equality or FP32 FD.
    rtol, atol = 2e-6, 5e-7
    cases = 0
    for kind in ("subject", "time"):
        positive, neutral = order["entails" if kind == "subject" else "contradicts"], order["neutral"]
        for anchor_is_a in (True, False):
            for left, right, offsets in fixtures:
                a = torch.tensor([left], dtype=torch.float32, requires_grad=True)
                b = torch.tensor([right], dtype=torch.float32, requires_grad=True)
                shift = torch.tensor([offsets], dtype=torch.float32, requires_grad=True)
                assert a.dtype == b.dtype == shift.dtype == torch.float32
                # Python floats represent the actual quantized inputs in double
                # precision; this reference never calls the adapter loss.
                av, bv = a.detach().tolist()[0], b.detach().tolist()[0]
                margin = 1.0 - ((av[positive] - av[neutral]) - (bv[positive] - bv[neutral]))
                value = max(margin, 0.0) + math.log1p(math.exp(-abs(margin)))
                slope = 1.0 / (1.0 + math.exp(-margin))
                reference = torch.tensor(value, dtype=torch.float64)
                reference_a = torch.zeros((1, 3), dtype=torch.float64)
                reference_a[0, positive], reference_a[0, neutral] = -slope, slope
                results = []
                for shifted in (False, True):
                    xa, xb = (a + shift, b + shift) if shifted else (a, b)
                    anchor, counterpart = (xa, xb) if anchor_is_a else (xb, xa)
                    term = adapter.relative_pair_loss(anchor, counterpart, kind, anchor_is_a, order)
                    gradients = torch.autograd.grad(term, (a, b, shift) if shifted else (a, b))
                    grad_a, grad_b = gradients[:2]
                    assert anchor.dtype == counterpart.dtype == term.dtype == torch.float32
                    assert all(g.dtype == torch.float32 and bool(torch.isfinite(g).all()) for g in gradients)
                    assert bool(torch.isfinite(term)) and bool(grad_a.ne(0).any()) and bool(grad_b.ne(0).any())
                    torch.testing.assert_close(term.double(), reference, rtol=rtol, atol=atol)
                    torch.testing.assert_close(grad_a.double(), reference_a, rtol=rtol, atol=atol)
                    torch.testing.assert_close(grad_b.double(), -reference_a, rtol=rtol, atol=atol)
                    torch.testing.assert_close(grad_a + grad_b, torch.zeros_like(a), rtol=0, atol=atol)
                    if shifted:
                        torch.testing.assert_close(gradients[2], torch.zeros_like(shift), rtol=0, atol=atol)
                    results.append((term.detach(), grad_a, grad_b))
                for unshifted, shifted in zip(results[0], results[1], strict=True):
                    torch.testing.assert_close(shifted, unshifted, rtol=rtol, atol=atol)
                cases += 1
    return dict(syntheticOnly=True, dtype="float32", cases=cases, rtol=rtol, atol=atol,
                fp64ClosedFormReference=True, approximateOffsetCancellation=True,
                bothEndpointsHaveGradient=True, directionStable=True)


def check_pair_packages(out, adapter):
    """Serialization/admission fixtures; counters are fabricated, not training receipts."""
    import torch
    weights = {name: torch.zeros((8, 768) if name.endswith(".lora_A") else (768, 8), dtype=torch.float32)
               for name in sorted(adapter.adapter_parameter_names())}
    first_b = next(name for name in weights if name.endswith(".lora_B"))
    weights[first_b][0, 0] = 0.001

    class ParameterFixture:
        def named_parameters(self):
            return iter(weights.items())

    common = dict(updates=270, presentations=2160, epochs=2, seed=adapter.SEED,
                  baseBefore="b" * 64, baseAfter="b" * 64, fitPins=["a" * 64] * 6)
    accounting = dict(ceAnchors=2160, anchorForwards=2160, extraSubjectForwards=720,
                      extraTimeForwards=480, totalForwards=3360, anchorTokens=28080,
                      extraTokens=13200, totalTokens=41280, subjectPairTerms=720, timePairTerms=480)
    paired = dict(common, objective=copy.deepcopy(adapter.PAIR_OBJECTIVE), pairIndexSha256="c" * 64,
                  accounting=accounting)
    v1_path, v2_path = out / "synthetic-v1.pt", out / "synthetic-v2.pt"
    v1_sha = adapter.export_final(ParameterFixture(), v1_path, common)
    v2_sha = adapter.export_final(ParameterFixture(), v2_path, paired, version=adapter.PAIR_VERSION)
    v1 = adapter.read_package(v1_path, v1_sha, adapter.BASE_ASSETS)
    v2 = adapter.read_package(v2_path, v2_sha, adapter.BASE_ASSETS)
    assert v1["version"] == "TEMPORAL_NLI_QV_LORA/1" and v1["training"] == common
    assert v2["version"] == adapter.PAIR_VERSION and v2["training"] == paired
    state_sha = adapter.state_digest(weights)
    assert adapter.state_digest(v1["state"]) == adapter.state_digest(v2["state"]) == state_sha
    cold_code = """
import importlib.util,json,pathlib,sys
spec=importlib.util.spec_from_file_location('cold_pair_adapter',pathlib.Path(sys.argv[1]))
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
results=[]
for offset in (2,4):
    package=module.read_package(pathlib.Path(sys.argv[offset]),sys.argv[offset+1],module.BASE_ASSETS)
    results.append(dict(version=package['version'],training=package['training'],stateSha256=module.state_digest(package['state'])))
print(json.dumps(results))
"""
    child = subprocess.run([sys.executable, "-I", "-B", "-c", cold_code, str(Path(adapter.__file__).resolve()),
                            str(v1_path), v1_sha, str(v2_path), v2_sha], cwd=out,
                           capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert child.returncode == 0, "cold synthetic package read failed: " + child.stderr[-300:]
    assert json.loads(child.stdout) == [dict(version=v1["version"], training=common, stateSha256=state_sha),
                                      dict(version=v2["version"], training=paired, stateSha256=state_sha)]
    malformed = [dict(v2, version="TEMPORAL_NLI_QV_LORA/1"), dict(v1, version=adapter.PAIR_VERSION),
                 dict(v2, training=dict(paired, pairIndexSha256="not-a-sha"))]
    for field, value in (("extraSubjectForwards", 719), ("extraTimeForwards", 481), ("totalForwards", 2160),
                         ("subjectPairTerms", 0), ("ceAnchors", 2161), ("anchorTokens", True), ("totalTokens", 28080)):
        malformed.append(dict(v2, training=dict(paired, accounting=dict(accounting, **{field: value}))))
    for field, value in (("weight", 0.5), ("margin", 2.0), ("normalization", "PAIR_MEAN"),
                         ("directions", {"subject": ["neutral", "entails"], "time": ["contradicts", "neutral"]})):
        malformed.append(dict(v2, training=dict(paired, objective=dict(adapter.PAIR_OBJECTIVE, **{field: value}))))
    for i, package in enumerate(malformed):
        path = out / f"synthetic-pair-refused-{i}.pt"
        with path.open("xb") as stream:
            torch.save(package, stream)
        try:
            adapter.read_package(path, adapter.sha(path.read_bytes()), adapter.BASE_ASSETS)
        except ValueError:
            pass
        else:
            raise AssertionError("malformed recipe/counts/version admitted")
    try:
        adapter.read_package(v2_path, v1_sha, adapter.BASE_ASSETS)
    except ValueError:
        pass
    else:
        raise AssertionError("V2 accepted with V1 artifact pin")
    return dict(syntheticOnly=True, fabricatedMetadataNotTrainingEvidence=True, v1Compatible=True,
                v2ColdRead=True, accountingTamperingRefused=True, sameTensorFormat=True)


def check_pair_only(approved_root, output):
    pairs = _load_pairs()
    loader = pairs.training_module()  # This imports no Torch or generator.
    out = loader.fresh_directory(approved_root, output)
    with (out / "INDEX").open("x", encoding="utf-8") as stream:
        stream.write("Handwritten visible pairing, synthetic logits and V1/V2 package checks only. No original corpus or model.\n")
    result = dict(status="STARTED", syntheticOnly=True)
    try:
        result["visible"] = check_visible_pairs(pairs)
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        adapter = _load_sibling("adapter.py")
        result["math"] = check_pair_math(adapter)
        result["fp32"] = check_pair_fp32(adapter)
        result["packages"] = check_pair_packages(out, adapter)
        assert "temporal_lora_check_dataset" not in sys.modules
        result["status"] = "PASS"
    except Exception as error:
        result.update(status="FAILED", errorType=type(error).__name__, error=str(error)[:500])
        raise
    finally:
        with (out / "check.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream)
    return result


def check_torch(out):
    import torch
    adapter = _load_sibling("adapter.py")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    class TinyNli(torch.nn.Module):
        """Synthetic 24-linear fixture, not a transformer or the pinned NLI model."""
        def __init__(self):
            super().__init__()
            self.deberta = torch.nn.Module()
            self.deberta.encoder = torch.nn.Module()
            self.deberta.encoder.layer = torch.nn.ModuleList()
            for _ in range(12):
                layer = torch.nn.Module()
                layer.attention = torch.nn.Module()
                attention = torch.nn.Module()
                attention.query_proj = torch.nn.Linear(768, 768)
                attention.value_proj = torch.nn.Linear(768, 768)
                layer.attention.add_module("self", attention)
                self.deberta.encoder.layer.append(layer)
            self.classifier = torch.nn.Linear(768, 3)

        def forward(self, x):
            combined = sum(self.get_submodule(name)(x) for name in adapter.TARGETS) / 24
            return self.classifier(combined)

    def fresh():
        torch.manual_seed(73)
        return TinyNli().eval()

    model = fresh()
    x = torch.linspace(-1, 1, 1536, dtype=torch.float32).reshape(2, 768)
    off = model(x).detach().clone()
    before = adapter.base_digest(model)
    adapter.install(model)
    torch.testing.assert_close(model(x), off, rtol=0, atol=0)
    initial = adapter.state_digest(adapter.state(model))
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params) == 48 and sum(p.numel() for p in params) == 294912
    optimizer = torch.optim.AdamW(params, lr=1e-4, betas=(.9, .999), eps=1e-8, weight_decay=.01, foreach=False, fused=False)
    loss = torch.nn.functional.cross_entropy(model(x), torch.tensor([0, 2]))
    loss.backward()
    assert all(p.grad is None for n, p in model.named_parameters() if n not in adapter.adapter_parameter_names())
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in params)
    assert any(bool(p.grad.ne(0).any()) for n, p in model.named_parameters() if n.endswith(".lora_B"))
    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert adapter.base_digest(model) == before
    learned = adapter.state(model)
    assert adapter.state_digest(learned) != initial
    torch.save(learned, out / "micro-state.pt")
    cold = fresh()
    adapter.install(cold)
    adapter.apply_state(cold, torch.load(out / "micro-state.pt", map_location="cpu", weights_only=True))
    torch.testing.assert_close(model(x), cold(x), rtol=0, atol=0)
    # Clearly synthetic metadata exercises file admission, not proof of 270 real updates.
    package = dict(version="TEMPORAL_NLI_QV_LORA/1", base=dict(modelId=adapter.BASE_ID, revision=adapter.BASE_REVISION,
                   assetsSha256=adapter.BASE_ASSETS), config=adapter.CONFIG, targets=list(adapter.TARGETS), state=learned,
                   training=dict(updates=270, presentations=2160, epochs=2, seed=adapter.SEED, baseBefore=before,
                                 baseAfter=before, fitPins=["a" * 64] * 6))
    fixture = out / "synthetic-package.pt"
    torch.save(package, fixture)
    checksum = adapter.sha(fixture.read_bytes())
    assert set(adapter.read_package(fixture, checksum, adapter.BASE_ASSETS)["state"]) == adapter.adapter_parameter_names()
    bad_cases = [dict(package, targets=list(adapter.TARGETS)[:-1]), dict(package, base={}),
                 dict(package, state={}), dict(package, config=dict(adapter.CONFIG, rank=4))]
    for kind in ("shape", "dtype", "nonfinite"):
        bad = dict(learned)
        key = next(iter(bad))
        bad[key] = bad[key][:-1] if kind == "shape" else bad[key].half() if kind == "dtype" else torch.full_like(bad[key], float("nan"))
        bad_cases.append(dict(package, state=bad))
    for index, bad in enumerate(bad_cases):
        path = out / f"synthetic-refused-{index}.pt"
        torch.save(bad, path)
        try:
            adapter.read_package(path, adapter.sha(path.read_bytes()), adapter.BASE_ASSETS)
        except ValueError:
            pass
        else:
            raise AssertionError("malformed adapter admitted")
    try:
        adapter.read_package(fixture, "0" * 64, adapter.BASE_ASSETS)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong file SHA admitted")
    return {"syntheticOnly": True, "zeroInitEquivalent": True, "baseUnchanged": True,
            "oneUpdateChangedAdapter": True, "coldReadEquivalent": True, "malformedRefused": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--pair-only", action="store_true")
    parser.add_argument("--approved-root")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if args.pair_only:
        if args.data_only or args.approved_root is None or args.out is None:
            parser.error("pair-only requires approved-root/out and cannot run data-only")
        print(json.dumps(check_pair_only(args.approved_root, args.out), separators=(",", ":")))
        return
    result = {"data": check_data()}
    if args.data_only:
        if args.approved_root is not None or args.out is not None:
            parser.error("data-only writes no artifacts")
    else:
        if args.approved_root is None or args.out is None:
            parser.error("Torch synthetic checks require --approved-root and --out")
        out = dataset.fresh_directory(args.approved_root, args.out)
        (out / "INDEX").write_text("Synthetic 24-linear checks only. Metadata fixtures are NOT actual training/model evidence.\n", encoding="utf-8")
        result["torch"] = check_torch(out)
        with (out / "check.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream)
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
