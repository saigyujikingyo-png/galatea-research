"""Books and native stage for an owner-admitted Spark B eager worker. No automatic reservation."""
import argparse
import hashlib
import inspect
import io
import json
import math
from pathlib import Path
from uuid import uuid4

from PIL import Image
import torch

from controls import c0_row
from native_attention import enabled_depths, GLOBAL
from pilot02 import encoded
from register import NEW_BOOK, checked

IMAGE_BLOCK=[255999]+[258880]*256+[258882]
PHYSICAL_INPUT_SHA="d8fd3ce7002381de496333ddb8f39bf78258f52aa7e009ca54a227836278a995"
REGISTER_SHA="b1605505dedd67cdf217a86af5aa004261dbe54c97185232ac72c621ed5d20ae"
SELF_FEED_IDS = (
    "5bc061da48f249d5222f88b8-original-current-original",
    "5bc061da48f249d5222f88b8-swapped-first-reversed",
    "88dca330928aa5febddba26e-original-first-original",
    "88dca330928aa5febddba26e-swapped-current-reversed",
    "c3b5a55b766e676ae78ce192-original-current-reversed",
    "c3b5a55b766e676ae78ce192-swapped-first-original",
    "dfa1ca16f19e2a366e180c3d-original-first-reversed",
    "dfa1ca16f19e2a366e180c3d-swapped-current-original",
)
SELF_FEED_SHA = "9770c37a9794aedd94739b2bf140e0311cf16cf37ed0b8827b366e9e6759e879"


def make_inputs(book_path,reg_path):
    b=json.loads(checked(book_path,NEW_BOOK))
    r=json.loads(checked(reg_path,REGISTER_SHA))
    inputs={"capture":{},"questions":[]}
    for row in b["rows"]:
        if row["mode"]=="free": continue
        entry=r["rows"]["pilot02/"+row["id"]]
        ids=row["expanded_ids"]
        start,end=entry["preserve_self_n"],entry["end_exclusive"]
        if ids[start:start+len(IMAGE_BLOCK)]!=IMAGE_BLOCK or (start,end)!=(4,389):
            raise ValueError("changed multimodal event boundary")
        key=row["event"]+"-"+row["order"]
        lex=row["lexical_ids"]
        if (lex[:4]+IMAGE_BLOCK+lex[5:])!=ids:
            raise ValueError("different lexical image placement")
        blind=ids[:end]+[106,107]
        right={"event":key,"start":start,"end":end,"ids":blind,"lex":blind[:start]+[258880]+blind[start+258:]}
        if inputs["capture"].setdefault(key,right)!=right:
            raise ValueError("conflicting blind event")
        inputs["questions"].append({"id":row["id"],"event":key,"start":start,"end":end,"ids":ids,"lex":lex})
    if len(inputs["capture"])!=8 or len(inputs["questions"])!=32:
        raise ValueError("incomplete choice panel")
    return inputs


def compare_rows(stock, trial):
    result = {}
    for field in ("native_logits", "sampler_logits"):
        try:
            result[field] = c0_row(stock[field], trial[field], stock["argmax"], trial["argmax"])
        except ValueError as exc:
            result[field] = {"passed": False, "error": str(exc)}
    return result


def check_layer_differences(state, row):
    arm = state["arm"]
    expected = () if arm in ("stock", "repeat", "capture") else enabled_depths(arm)
    entries = state["kv_diffs"]
    if set(entries) != set(expected):
        raise ValueError("missing or extra K/V layer receipt")
    for depth, entry in entries.items():
        if (entry["start"], entry["end"]) != (row["start"], row["end"]):
            raise ValueError("unexpected K/V comparison positions")
        count = (row["end"] - row["start"]) * (1024 if depth in GLOBAL else 2048)
        for name in ("K", "V"):
            stats = entry[name]
            mean, maximum, unequal = stats["mean_abs"], stats["max_abs"], stats["unequal"]
            if (stats["elements"] != count or type(unequal) is not int or not 0 <= unequal <= count
                    or not math.isfinite(mean) or not math.isfinite(maximum) or not 0 <= mean <= maximum
                    or (unequal == 0 and maximum != 0) or (arm == "self_feed" and unequal != 0)):
                raise ValueError("invalid K/V comparison statistics")


async def evaluate(engine, inputs, png_path, out, *, reservation, assert_live, can_start_arm=None):
    """Caller provides the original operator's admission/lease check and already bound engine.
    Exclusive new output directory. A partial return is never replayed.
    """
    if hashlib.sha256(encoded(inputs)).hexdigest()!=PHYSICAL_INPUT_SHA:
        raise ValueError("device input differs from the registered 8+32 book")
    if hashlib.sha256(("\n".join(SELF_FEED_IDS)+"\n").encode()).hexdigest() != SELF_FEED_SHA:
        raise ValueError("different self-feed panel")
    admission = inspect.signature(assert_live)
    try:
        admission.bind(reservation, arm="capture", row_id="")
        with_row = True
    except TypeError:
        admission.bind(reservation)
        with_row = False
    from vllm import SamplingParams
    png=checked(png_path,"25204c2e092ce3412394c5d1679ddc4a5c2618881b117239173d6acb0a9cd652")
    with Image.open(io.BytesIO(png)) as src: image=src.convert("RGB")
    if image.size!=(192,192) or hashlib.sha256(image.tobytes()).hexdigest()!="096be96d917a56f94571991d8d533e42d33e25443b549660f3ff7958f90ec8d7":
        raise ValueError("wrong public pixels")
    def ledger(stream,record):
        stream.write(encoded(record))
        stream.flush()
    async def rpc(action,data):
        r=await engine.collective_rpc("native_ladder",args=(action,data))
        if len(r)!=1: raise ValueError("one GB10 worker required")
        return r[0]
    status = {"outcome": None, "arm": None, "row_id": None, "intents": 0, "returned": 0,
              "c0_pass": None, "l0_pass": None, "completed_arms": []}

    def save(name, content):
        with (out/name).open("xb") as stream:
            stream.write(encoded(content))

    async def one(arm,row):
        row_id = row["id"] if arm!="capture" else row["event"]
        name = ("c0" if arm=="C0" else arm) + "-" + row_id
        status.update(arm=arm, row_id=row_id)
        if with_row:
            assert_live(reservation, arm=arm, row_id=row_id)
        else:
            assert_live(reservation)
        nonce=uuid4().hex
        uid=f"native-kv-{name}-{nonce}"
        receipt = {"row_id":row_id, "uid":uid, "nonce":nonce, "arm":arm, "event":row["event"]}
        wire={"arm":arm,"nonce":nonce,"row_id":row_id,**{k:row[k] for k in ("event","ids","start","end")}}
        ledger(rows,{"request":name, **receipt})
        status["intents"] += 1
        await rpc("arm",wire)
        sample=SamplingParams(n=1,max_tokens=1,temperature=0,detokenize=False,
                    extra_args={"gemma_pilot":nonce,"native_kv_nonce":nonce})
        prompt={"prompt_token_ids":row["lex"],"cache_salt":nonce,"multi_modal_data":{"image":image},
                "multi_modal_uuids":{"image":nonce}}
        stream=engine.generate(prompt,sample,uid)
        response=None
        async for response in stream: pass
        raw=await rpc("take",{})
        digest=hashlib.sha256(raw).hexdigest()
        with (out/(name+".pt")).open("xb") as f: f.write(raw)
        state=torch.load(io.BytesIO(raw),weights_only=True,map_location="cpu")
        if (response is None or not response.finished or response.request_id!=uid or len(response.outputs)!=1
            or not (state["uid"]==uid or state["uid"].startswith(uid+"-"))
            or state["nonce"]!=nonce or state["arm"]!=arm or state["event"]!=row["event"] or state["row_id"]!=row_id
            or state["last_position"]!=len(row["ids"])-1 or list(response.outputs[0].token_ids)!=[state["argmax"]]):
            raise ValueError("mismatched physical emission/worker request")
        if arm != "capture" and (any(state[k].numel()!=262144 for k in ("native_logits","sampler_logits"))
                or int(state["sampler_logits"].argmax()) != state["argmax"]):
            raise ValueError("incomplete vocabulary or incorrect actual sampler emission")
        check_layer_differences(state, row)
        ledger(rows,{"returned":name, **receipt, "worker_uid":state["uid"], "sha256":digest,"argmax":state["argmax"]})
        status["returned"] += 1
        return state

    questions = {row["id"]: row for row in inputs["questions"]}
    stocks, replay = {}, {}
    c0_tests = {name: {} for name in questions}
    replay_diagnostics = {}

    async def run_arms():
        for row in inputs["capture"].values():
            await one("capture", row)
        status["completed_arms"].append("capture")
        for name, row in questions.items():
            stocks[name] = await one("stock", row)
            repeat = await one("repeat", row)
            c0_tests[name]["repeat"] = compare_rows(stocks[name], repeat)
        status["completed_arms"].extend(("stock", "repeat"))
        for name in SELF_FEED_IDS:
            replay[name] = await one("self_feed", questions[name])
            c0_tests[name]["self_feed"] = compare_rows(stocks[name], replay[name])
        status["completed_arms"].append("self_feed")
        for name, row in questions.items():
            external = await one("C0", row)
            c0_tests[name]["external"] = compare_rows(stocks[name], external)
            if name in replay:
                replay_diagnostics[name] = compare_rows(replay[name], external)
        passed = all(v["passed"] for tests in c0_tests.values() for pair in tests.values() for v in pair.values())
        save("c0.json", {"pass": passed, "measured": len(c0_tests), "planned": 32, "rows": c0_tests,
                         "self_feed_rows": list(SELF_FEED_IDS), "self_vs_external": replay_diagnostics})
        status["completed_arms"].append("C0")
        status["c0_pass"] = passed
        if not passed:
            return "numerical_stop"
        for arm in ("L0", "L1", "L2"):
            status.update(arm=arm, row_id=None)
            if can_start_arm is not None:
                allowed = can_start_arm(arm)
                if type(allowed) is not bool:
                    raise ValueError("expected a boolean optional-stage admission")
                if not allowed:
                    return "boundary_stop"
            l0_tests = {}
            for name, row in questions.items():
                trial = await one(arm, row)
                if arm == "L0":
                    pair = compare_rows(stocks[name], trial)
                    l0_tests[name] = pair
                    if not all(v["passed"] for v in pair.values()):
                        status["l0_pass"] = False
                        save("l0.json", {"pass": False, "measured": len(l0_tests), "planned": 32,
                                         "failed_row": name, "rows": l0_tests})
                        return "numerical_stop"
            if arm == "L0":
                status["l0_pass"] = True
                save("l0.json", {"pass": True, "measured": len(l0_tests), "planned": 32, "rows": l0_tests})
            status["completed_arms"].append(arm)
        return "complete"

    out.mkdir(parents=False,exist_ok=False)
    try:
        assert_live(reservation)
        attached = False
        with (out/"receipts.jsonl").open("xb") as rows:
            try:
                ident=await rpc("attach",{})
                attached=True
                if (ident["global_sites"]!=[6,12,18,24,30] or ident["model_class"]!="Gemma4ForConditionalGeneration"
                    or ident["device_capability"]!=[12,1] or not any("expert" in k for k in ident["packed_methods"])):
                    raise ValueError("wrong live model or topology")
                ledger(rows,{"reservation":reservation,"identity":ident})
                status["outcome"] = await run_arms()
            finally:
                if attached:
                    await rpc("detach",{})
    except BaseException as exc:
        status.update(outcome="interrupted", error=type(exc).__name__, detail=str(exc))
        save("wave-status.json", status)
        raise
    save("wave-status.json", status)
    return status["outcome"] != "numerical_stop"


if __name__=="__main__":
    p=argparse.ArgumentParser(description="Prepare immutable public C0 inputs on CPU.")
    for k in ("book","register","out"): p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    with a.out.open("xb") as f: f.write(encoded(make_inputs(a.book,a.register)))
