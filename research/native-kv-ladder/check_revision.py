"""CPU checks for the r02 hooks using an independent dense attention and fixed source coordinates."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from check_reference import FakeInner, reject
from native_attention import DEPTHS, GLOBAL, EventKV, enabled_depths, install_prefill
from worker import NativeLadderWorker


def check():
    torch.manual_seed(20261201)
    ids = [2,105,2364,107,255999,258880,258882,55,19,38,811,101]
    start, end, n = 4, 8, len(ids)
    pos = torch.arange(n)
    sampling = SimpleNamespace(max_tokens=1, extra_args={"native_kv_nonce":"n"})
    runner = SimpleNamespace(input_batch=SimpleNamespace(req_ids=["u"],num_computed_tokens_cpu=[0]),
                             requests={"u": SimpleNamespace(prompt_token_ids=ids,sampling_params=sampling)},
                             query_start_loc=SimpleNamespace(np=[0,n]))
    inner = FakeInner()
    donors = {}
    def capture(depth):
        def hook(module, args):
            _, k, v = args
            donors[depth] = EventKV(k[start:end].reshape(-1,2,4).clone(),
                                    v[start:end].reshape(-1,2,4).clone(), pos[start:end].clone())
        return hook
    rng = torch.get_rng_state()
    with ExitStack() as stack:
        for depth, host in enumerate(inner.layers, 1):
            stack.callback(host.self_attn.attn.register_forward_pre_hook(capture(depth)).remove)
        stock = inner(ids,pos)

    def forward(arm, sources):
        stats = {}
        stack, all_layers = install_prefill(inner, runner, ids=ids, nonce="n", start=start,end=end,
                                            arm=arm, donors=sources, kv_diffs=stats)
        with stack:
            torch.set_rng_state(rng)
            actual = inner(ids,pos)
            assert all_layers()
        return actual, stats

    five = {d:donors[d] for d in GLOBAL}
    replay, replay_stats = forward("self_feed", {})
    external, external_stats = forward("C0", five)
    assert replay_stats == external_stats and set(replay_stats) == set(GLOBAL)
    assert all(torch.equal(x,y) for x,y in zip(replay,external,strict=True))
    assert all(torch.equal(stock[d-1], replay[d-1]) for d in DEPTHS if d not in GLOBAL)
    full, full_stats = forward("L0",donors)
    assert set(full_stats)==set(DEPTHS)
    for depth in DEPTHS:
        assert torch.equal(stock[depth-1][:end], full[depth-1][:end])
        for tensor in ("K","V"):
            assert full_stats[depth][tensor] == {"elements":32,"mean_abs":0.,"max_abs":0.,"unequal":0}
    for arm in ("L1","L2"):
        supplied = {d:donors[d] for d in enabled_depths(arm)}
        _, stats = forward(arm, supplied)
        assert set(stats)==set(supplied)

    layer = donors[6]
    reject(lambda: forward("self_feed",five))
    reject(lambda: forward("C0",{**five,6:EventKV(layer.key,layer.value,layer.positions+1)}))
    reject(lambda: forward("L0",{**donors,6:EventKV(layer.key[:-1],layer.value[:-1],layer.positions[:-1])}))
    sliding = donors[1]
    reject(lambda: forward("L0",{**donors,1:EventKV(sliding.key[:-1],sliding.value[:-1],
                                                    sliding.positions[:-1])}))
    # An element permutation with unchanged coordinate labels must be visible in the measurements.
    rolled = layer.key.roll(1,0)
    changed = layer.value.clone()
    changed[0,0,0] = 16.
    modified, differences = forward("C0",{**five,6:EventKV(rolled,changed,layer.positions)})
    assert not torch.equal(external[5][end:], modified[5][end:])
    for name, left, right in (("K", rolled, layer.key),("V", changed, layer.value)):
        errors = [abs(a-b) for a,b in zip(left.flatten().tolist(),right.flatten().tolist(),strict=True)]
        measured = differences[6][name]
        assert abs(measured["mean_abs"] - sum(errors)/len(errors)) < 1e-6
        assert measured["max_abs"]==max(errors) and measured["unequal"]==sum(e!=0 for e in errors)

    # Use the real worker's arm dispatch and hook ownership, with only the legacy observer stubbed.
    worker = NativeLadderWorker()
    worker.model_runner=runner
    worker._pilot_capture=SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(model=inner),
                                                                  compute_logits=lambda h:h))
    worker._native_ladder={"active":None,"nonces":set(),"events":{"ev-original":{
        "ids":ids,"start":start,"end":end,"layers":donors}}}
    pilot = SimpleNamespace(gemma_pilot=lambda owner,action,data: True)
    with patch.dict(sys.modules,{"pilot_worker":SimpleNamespace(PilotWorker=pilot)}):
        for arm,expected in (("repeat",()),("self_feed",GLOBAL),("C0",GLOBAL),("L0",DEPTHS)):
            nonce="worker-"+arm
            sampling.extra_args["native_kv_nonce"]=nonce
            wire=dict(arm=arm,row_id="ev-original-current-original",event="ev-original",ids=ids,
                      nonce=nonce,start=start,end=end)
            assert worker.native_ladder("arm",wire)
            active=worker._native_ladder["active"]
            with active["stack"]:
                torch.set_rng_state(rng)
                inner(ids,pos)
                assert active["row_id"]==wire["row_id"] and active["complete_layers"]()
                assert set(active["kv_diffs"])==set(expected)
            worker._native_ladder["active"]=None
            reject(lambda: worker.native_ladder("arm",wire))
    return {"self_feed_matches_joint_source_partition":True,"self_feed_layers":5,"external_full_layers":30,
            "shifted_positions_rejected":True,"missing_last_position_rejected":True,
            "same_labels_shifted_values_detected":True,"worker_arms_checked":["repeat","self_feed","C0","L0"],
            "synthetic":True,"model_forwards":0}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    with args.out.open("x") as out:
        json.dump(check(),out,sort_keys=True,indent=2)
        out.write("\n")
