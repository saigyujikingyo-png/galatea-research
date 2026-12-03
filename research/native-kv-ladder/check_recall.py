"""CPU checks of archive selection, revocation and clean-coordinate RoPE with the pinned vLLM arithmetic."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from event_index import Event, EventIndex, SourceRevision
from native_attention import EventKV, GLOBAL
from relocate import relocate_event


def source_method(path, sha, cls, function, extras=None):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"reference source changed: {path.name}")
    node = next(x for x in ast.parse(raw).body if isinstance(x, ast.ClassDef) and x.name == cls)
    fn = next(x for x in node.body if isinstance(x, ast.FunctionDef) and x.name == function)
    fn.decorator_list = []
    scope = {"torch": torch, **(extras or {})}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    return scope[function]


def must_reject(fn):
    try:
        fn()
    except (ValueError, TypeError):
        return
    raise AssertionError("invalid case was admitted")


def check_recall():
    first, other = SourceRevision("public-catalog", 3), SourceRevision("public-box", 1)
    grants, clock, installed = {first, other}, [100], {}
    idx = EventIndex("A+B-public-epoch-1", grants.__contains__, lambda: clock[0])
    a = Event("history-a", 1, frozenset({first}), frozenset({"red", "station"}), "a"*64, 200)
    b = Event("history-b", 1, frozenset({other}), frozenset({"green", "station"}), "b"*64, 200)
    derived = Event("both", 1, frozenset(grants), frozenset({"derived"}), "c"*64, 200)
    for record in (a, b, derived):
        idx.register(record)
    idx.register(a)
    def query(identity, cue, access=grants):
        return idx.select(identity, [cue], access, 160)
    def mount(selection):
        def install():
            installed[selection.name] = selection.digest
            return lambda: installed.pop(selection.name)
        idx.mount(selection, selection.digest, install)
    assert query("ambiguous", "station") is None and query("absent", "white") is None
    assert query("scope", "red", {other}) is None
    assert idx.select("wrong-event", ["red"], grants, 160, expected=(b.name, b.version)) is None
    sa, sb, sc = query("one", "RED"), query("two", "green"), query("both", "derived")
    race = query("in-flight", "red")
    must_reject(lambda: idx.mount(sa, b.digest, lambda: None))
    for selection in (sa, sb, sc):
        mount(selection)
    must_reject(lambda: idx.register(sa))
    must_reject(lambda: mount(sa))
    assert idx.consume(sa, lambda: installed[sa.name]) == a.digest
    assert idx.withdraw(first) == 2 and list(installed) == [sb.name]
    must_reject(lambda: mount(race))
    must_reject(lambda: idx.consume(sa, lambda: True))
    must_reject(lambda: idx.consume(sc, lambda: True))
    must_reject(lambda: idx.register(a))
    must_reject(lambda: query("in-flight", "green"))
    assert idx.consume(sb, lambda: installed[sb.name]) == b.digest
    fresh = SourceRevision(first.source, 4)
    grants.add(fresh)
    corrected = Event(a.name, 2, frozenset({fresh}), a.cues, "d"*64, a.expires_ns)
    idx.register(corrected)
    fixed = query("corrected", "red")
    assert fixed.version == 2
    mount(fixed)
    grants.remove(fresh)
    must_reject(lambda: idx.consume(fixed, lambda: True))
    assert installed == {sb.name: b.digest}
    clock[0] = 160
    must_reject(lambda: idx.consume(sb, lambda: True))
    assert not installed
    return {"wrong_event": "rejected", "ambiguous": "no evidence", "direct_and_derived_revoked": 2,
            "in_flight_revoked": True, "unrelated_preserved": True, "revision_and_expiry_checked": True}


def check_single_event():
    source = SourceRevision("shared-owner", 4)
    bank = EventIndex("test-pair-2", lambda ref: ref == source, lambda: 10)
    mounts = set()
    def event(name, version=1, parents=()):
        return Event(name, version, frozenset({source}), frozenset({name}),
                     hashlib.sha256((name+str(version)).encode()).hexdigest(), 888,
                     frozenset(parents))
    def request(name, rid):
        return bank.select(rid, [name], {source}, 700)
    def mount(s):
        def install():
            mounts.add(s.name)
            return lambda: mounts.remove(s.name)
        bank.mount(s, s.digest, install)
    for e in (event("a"), event("b"), event("c", parents=[("a",1)]),
              event("d", parents=[("c",1)])):
        bank.register(e)
    a,b,c,d = (request(k,k) for k in ("a","b","c","d"))
    pending = request("a","late")
    for s in (a,b,c,d):
        mount(s)
    assert bank.retract_event("a",1) == 3 and bank.retract_event("a",1) == 0
    assert mounts == {"b"} and bank.consume(b, lambda: "b") == "b"
    for s in (a,c,d):
        must_reject(lambda: bank.consume(s, lambda: True))
    must_reject(lambda: mount(pending))
    must_reject(lambda: bank.register(event("a")))
    bank.register(event("a",2))
    assert bank.retract_event("a",1) == 0
    assert request("a","corrected").version == 2
    bank.retract_event("future",1)
    must_reject(lambda: bank.register(event("future")))
    raced = request("a","during-mount")
    def install_while_retracted():
        mounts.add("a")
        bank.retract_event("a",2)
        return lambda: mounts.remove("a")
    must_reject(lambda: bank.mount(raced, raced.digest, install_while_retracted))
    assert mounts == {"b"} and bank.withdraw(source) == 1 and not mounts
    return {"same_source_sibling_preserved":True, "event_and_transitive_descendants":3,
            "withdraw_during_mount_cleaned":True, "late_old_version_and_duplicate":True,
            "new_version_preserved":True, "source_withdraw_cleared_remaining_sibling":True}


def check_rotary(image_base, upstream):
    base_sha = "c81804498f08f072356a26b41967f211475df2694dabf5da9f488c074d1fdef5"
    common = source_method(upstream/"rotary-common.py",
        "af4825138c1d8ee3823bfad04dadd91f6657818f867756c676faeb9d14d64f02", "ApplyRotaryEmb", "forward_static")
    forward = source_method(image_base, base_sha, "RotaryEmbedding", "forward_static",
                            {"ApplyRotaryEmb": SimpleNamespace(forward_static=common)})
    inv_local = source_method(image_base, base_sha, "RotaryEmbeddingBase", "_compute_inv_freq")
    inv_full = source_method(upstream/"gemma4_rope.py",
        "b181e6e49d76feb3c82cf5486deb869322a35062b7e0e96d6785e64b451ffd31", "Gemma4RotaryEmbedding", "_compute_inv_freq")
    make_cache = source_method(image_base, base_sha, "RotaryEmbeddingBase", "_compute_cos_sin_cache")
    cfg = json.loads((upstream/"public-config.json").read_bytes())["text_config"]
    source = torch.arange(4, 389)
    target = torch.arange(1021, 1406)
    generator = torch.Generator().manual_seed(20261202)
    rows = []
    for depth in range(1, 31):
        full = depth in GLOBAL
        params = cfg["rope_parameters"]["full_attention" if full else "sliding_attention"]
        dim = cfg["global_head_dim" if full else "head_dim"]
        heads = 2 if full else cfg["num_key_value_heads"]
        angles = int(dim * params.get("partial_rotary_factor", 1.)) // 2
        rope = SimpleNamespace(rotary_dim=dim, head_size=dim, max_position_embeddings=1406,
            base=params["rope_theta"], is_neox_style=True, rope_angles=angles, nope_angles=dim//2-angles)
        rope._compute_inv_freq = lambda base: (inv_full if full else inv_local)(rope, base)
        rope.cos_sin_cache = make_cache(rope).to(torch.bfloat16)
        def clean(x, positions):
            return forward(positions, x, None, dim, dim, rope.cos_sin_cache, True)[0]
        pre = torch.randn(len(source), heads, dim, generator=generator).bfloat16()
        value = torch.randn(pre.shape, generator=generator).bfloat16()
        before = EventKV(clean(pre, source), value, source)
        moved = relocate_event(before, target, rope)
        truth = clean(pre, target)
        delta = moved.key.float() - truth.float()
        rel = float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(truth.float()))
        peak = float(delta.abs().max() / truth.abs().float().max())
        bad = clean(torch.roll(pre, 1, dims=0), target).float()
        wrong = float(torch.linalg.vector_norm(moved.key.float()-bad) / torch.linalg.vector_norm(bad))
        assert moved.value is value and torch.equal(moved.positions, target)
        assert torch.equal(relocate_event(before, source, rope).key.view(torch.int16), before.key.view(torch.int16))
        if full:
            for offset in (0, dim//2):
                region = slice(offset+angles, offset+dim//2)
                assert torch.equal(moved.key[...,region].view(torch.int16), pre[...,region].view(torch.int16))
        if depth == 1:
            must_reject(lambda: relocate_event(before, target.flip(0), rope))
            must_reject(lambda: relocate_event(before, target+1, rope))
        rows.append({"layer":depth,"elements":delta.numel(),"matched_rel":rel,"matched_peak":peak,
                     "wrong_rel":wrong,"within_1_over_256_and_1_over_64":rel<=1/256 and peak<=1/64})
    return {"tokens":len(source),"cpu_clean_reference":"pinned vLLM forward_static on original pre-RoPE K",
            "position_ranges":[[4,389],[1021,1406]],"layers":rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-base", type=Path, required=True)
    ap.add_argument("--upstream", type=Path, required=True)
    opt = ap.parse_args()
    print(json.dumps({"synthetic":True, "recall":check_recall(), "single_event":check_single_event(), "coordinate":check_rotary(opt.image_base,opt.upstream)}))
