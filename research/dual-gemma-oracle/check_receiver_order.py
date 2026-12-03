"""CPU-only independent controls. Paths are supplied by the holder of the signed originals."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from fixed_o300_records import require, sha, source_kit, verified, write
from receiver_order_data import CONDITIONS, ORDERS, presentations, stem_order
from receiver_order_score import tally


def run_cli(entry, args, out):
    command = [sys.executable, "-B", str(entry), *map(str,args), "--out", str(out)]
    with (out.parent/(out.name+".log")).open("xb") as log:
        result = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    require(result.returncode==0,(out.parent/(out.name+".log")).read_text(encoding="utf-8",errors="replace")[-1500:])
    return json.loads((out/"complete.json").read_bytes())


def formal_inputs(a, tokenizer, train):
    import torch
    from campaign_cache import render
    from campaign_model import current_boundary
    from campaign_plan import TRAIN, raw_index
    from pilot_inputs import CHOICES
    from pilot_worker import tensor_sha
    material = verified(a.fit12/"materials.json","81047122c05b1ad0d117929f48f2b6a2bd4d6de9896985ae4b6a5964d154054a")
    selection = verified(a.fit12/"selection.json",material["selection_sha256"])
    cache = verified(a.fit12/"receiver/complete.json","e58f20ac0e5c2cc6d12c929d997082b6c57490d73bf016a944a960e7a9b91a12")
    raw,_ = raw_index(train,TRAIN)
    for k in selection["pairs"]:
        f = a.fit12/"receiver"/(k+".pt")
        require(sha(f)==cache["items"][k]["sha256"]==material["files"]["receiver/"+f.name]["sha256"],"old fit12 capture")
        q,ids = presentations(tokenizer,raw[k],torch.load(f,map_location="cpu",weights_only=True))
        require(q["stem_option_order"]=="none", "wrong fit12 panel")
    plan = verified(a.physical_plan,"51c6faefc2e17b25ff2c08409f5505df117069400793e2b761f00101aaa9eccb")
    originals = {}
    for path,digest in zip(a.previous_physical,("02071b81c77fb2cc8e6f312d43e7030afb18bfde269ac2aa1f008729821b6455",
                            "4d0d293db6cae73ca7b04806741ca56cf020d89b8f17a1823d0e61a021abab1d"),strict=True):
        c = verified(path,digest)
        f = path.parent/"rows.jsonl"
        require(sha(f) == c["rows_sha256"],"bad original physical rows")
        for line in f.read_bytes().splitlines():
            row=json.loads(line)
            key=row["pair"]
            if key not in originals:
                originals[key]=[]
            originals[key].append((row["question_uid"],row["blind_ids_sha256"],row["physical"]["first_affected"],
                                   row["physical"]["read_position"]))
    require(set(originals)==set(plan["calibration_pairs"]) and all(len(x)==12 and len(set(x))==1 for x in originals.values()),
            "incomplete old physical observations")
    counted = Counter()
    for key,refs in originals.items():
        q=raw[key]
        digests=[]
        for order in ORDERS:
            opts=q["options"] if order=="original" else q["options"][::-1]
            body=f"{q['left']}\nA. {opts[0]}\nB. {opts[1]}\n请只答 A 或 B。"
            p=render(tokenizer,"question",body,key,pair=key)
            ids=p.lexical
            require(all(tokenizer(p.rendered+l,add_special_tokens=False).input_ids == ids+[t]
                        for l,t in zip("AB",CHOICES,strict=True)), "candidate token changed on public calibration")
            boundary=current_boundary(tokenizer,p.rendered,ids)
            actual=tensor_sha(torch.tensor([ids],dtype=torch.long));digests.append(actual)
            if order=="original":
                require((actual,boundary,len(ids)-1)==refs[0][1:], "registered physical ID, position or boundary mismatch")
        require(digests[0]!=digests[1],"no physical input difference")
        counted[stem_order(q["left"],q["options"])]+=1
    return {"fit12_registered_pairs":len(selection["pairs"]),"calibration_original_ID_sha_matches":len(originals),
            "calibration_original_independent_rows":sum(map(len,originals.values())),"calibration_stem":dict(counted),
            "total_contextual_letter_checks":(len(selection["pairs"])+len(originals))*4,
            "actual_new_full_size_forwards":0}


def score_controls():
    # Five distinct pair outcomes, including an originally non-strict pair that becomes strict.
    ref={"orders":{"original":{"expected_letters":[0,1]},"reversed":{"expected_letters":[1,0]}}}
    def votes(strict):
        return [0,1,1,0] if strict else [1,0,0,1]
    elections=[(votes(True),votes(False)),(votes(True),votes(True)),(votes(True),[0,0,0,0]),
               (votes(True),[None,0,0,0]),([0,0,0,0],votes(False))]
    cells=[]
    for orig,rev in elections:
        facts={}
        for order,seq in zip(ORDERS,(orig,rev),strict=True):
            for i,v in enumerate(seq):
                facts[order,CONDITIONS[i//2],i%2]={"candidate":[1,1] if v is None else [2,1] if v==0 else [1,2]}
        cells.append((ref,facts))
    got=tally(cells)["paired"]
    require(got==dict(original_strict=4,follows_content=1,keeps_old_letters=1,mixed=1,any_tie=1,
                      original_nonstrict=1,nonstrict_to_strict=1),"direction/denominator")
    return got


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("fixture-root","previous-fixture","fit12","physical-plan","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--previous-physical",type=Path,nargs=2,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    old=a.fixture_root
    o,s=old/"cpu-o-packed-01",old/"cpu-s-packed-01"
    actual=json.loads((o/"started.json").read_bytes())["requested_args"]
    get=lambda n:Path(actual[actual.index("--"+n)+1])
    kit=old/"release-01/unpacked"
    entry=Path(__file__).with_name("receiver_order.py")
    rv=a.out/"run"
    raw=run_cli(entry,["run","--source-kit",kit,"--plan",get("plan"),"--index",get("index"),"--train",get("train"),
                "--pilot",get("pilot"),"--model",get("model"),"--cpu-fixture","--o",o,"--s",s,"--run","receiver-order-cpu"],rv)
    end=rv/"complete.json"; certified=sha(end)
    stats=run_cli(entry,["score","--receipt",end,"--receipt-sha256",certified],a.out/"score")
    source_kit(kit)
    import torch
    from transformers import AutoProcessor
    from pilot_inputs import inputs_identity
    from receiver_order import single_call
    from receiver_order_score import score, validated_input
    from types import SimpleNamespace
    inputs_identity(get("model"),weights=False)
    proc=AutoProcessor.from_pretrained(str(get("model")),local_files_only=True,trust_remote_code=False)
    large=formal_inputs(a,proc.tokenizer,get("train"))
    previous=verified(a.previous_fixture,json.loads((a.previous_fixture.parent.parent/"verified.json").read_bytes())["new_receipts"]["unobserved"])
    historic=a.previous_fixture.parent/"rows.jsonl"
    require(sha(historic)==previous["rows_sha256"],"wrong CPU reference")
    source_rows=[json.loads(l) for l in (rv/"rows.jsonl").read_bytes().splitlines()]
    index=lambda row:tuple(row[k] for k in ("pair","wire","condition","member"))
    baseline={index(r):r for r in map(json.loads,historic.read_bytes().splitlines())}
    originals={index(r):r for r in source_rows if r["order"]=="original"}
    altered={index(r):r for r in source_rows if r["order"]=="reversed"}
    require(set(originals)==set(altered)==set(baseline) and all(r["logits_sha256"]==baseline[k]["logits_sha256"]
            and r["candidate"]==baseline[k]["candidate"] for k,r in originals.items()),"original output differs")
    changed=sum(r["logits_sha256"]!=altered[k]["logits_sha256"] for k,r in originals.items())
    require(len(baseline)==144 and changed>0 and len(source_rows)==288, "missing real alternate rows")
    prompts=[json.loads(l) for l in (rv/"inputs.jsonl").read_bytes().splitlines()]
    def bad(fn, text):
        try:
            fn()
        except ValueError as exc:
            require(text in str(exc),repr(exc));return True
        raise AssertionError(text+" was admitted")
    from copy import deepcopy
    wrong=deepcopy(prompts[0]);wrong["orders"]["reversed"]=deepcopy(wrong["orders"]["original"])
    controls={"offline_label_only_rejected":bad(lambda:validated_input(wrong),"correspondence"),
              "different_outer_receipt_rejected":bad(lambda:score(end,"0"*64),"incorrect file SHA")}
    class Net(torch.nn.Module):
        def forward(self, **kwargs):
            return None
    net=Net();v=prompts[0]["orders"]["reversed"];expected=torch.tensor([v["ids"]])
    def wrong_forward(*_args,**_kw):
        net(input_ids=torch.tensor([prompts[0]["orders"]["original"]["ids"]]),use_cache=False,
            mm_token_type_ids=torch.zeros_like(expected))
    with patch("campaign_model.forward",wrong_forward):
        controls["old_tokens_at_actual_network_rejected"]=bad(lambda:single_call(net,None,SimpleNamespace(),torch.device("cpu"),
                                            expected,v,None,"matched",{}),"executing model")
    negative=a.out/"wrong-wire";negative.mkdir()
    import shutil
    shutil.copyfile(rv/"inputs.jsonl",negative/"inputs.jsonl")
    wrong_rows=deepcopy(source_rows);wrong_rows[0]["source"]["uid"]+="-different"
    with (negative/"rows.jsonl").open("x",encoding="utf-8") as f:
        for record in wrong_rows: f.write(json.dumps(record,ensure_ascii=False)+"\n")
    write(negative/"complete.json",{**raw,"rows_sha256":sha(negative/"rows.jsonl")})
    controls["resealed_changed_source_rejected"]=bad(lambda:score(negative/"complete.json",sha(negative/"complete.json")),"different actual use")
    wrong_panel=a.out/"wrong-registered-order";wrong_panel.mkdir()
    shutil.copyfile(rv/"rows.jsonl",wrong_panel/"rows.jsonl")
    with (wrong_panel/"inputs.jsonl").open("xb") as f:
        for row in reversed((rv/"inputs.jsonl").read_bytes().splitlines(keepends=True)):
            f.write(row)
    write(wrong_panel/"complete.json",{**raw,"selected":raw["selected"][::-1],
          "inputs_sha256":sha(wrong_panel/"inputs.jsonl")})
    controls["resealed_reordered_panel_rejected"]=bad(
        lambda:score(wrong_panel/"complete.json",sha(wrong_panel/"complete.json")),"different registered calibration IDs or order")
    result={"status":"PASS","cpu_complete_sha256":certified,"score_sha256":sha(a.out/"score/complete.json"),
            "fixture_forwards":len(source_rows),"fixture_original_full_rows_equal":len(baseline),
            "fixture_reversed_full_rows_changed":changed,"fixture_updates":raw["actual_updates"],
            "published_fields":list(stats["by_wire"]),"controls":controls,"all_category_examples":score_controls(),**large}
    write(a.out/"result.json",result)


if __name__=="__main__":
    main()
