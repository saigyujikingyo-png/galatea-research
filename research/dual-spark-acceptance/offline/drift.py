"""Ordinary-dialogue noninferiority, locked to the original K-bank and true emitted tokens."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from latency import rank

OCCUPANCIES = (0,1,16)
VOCAB = 262144
LOCK_PATH = Path(__file__).with_name("a5-origin.json")


def vector(row, artifacts, vocab):
    root = artifacts.resolve()
    path = (root / row["vector_file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("vector outside return directory")
    data = path.read_bytes()
    dtype = {"f32le":"<f4","bf16le":"<u2","f16le":"<f2"}[row["dtype"]]
    if (len(data) != vocab*np.dtype(dtype).itemsize or row["vocab"] != vocab or
        hashlib.sha256(data).hexdigest() != row["vector_sha256"] or row["column"] != "native_pre_sampler"):
        raise ValueError("native full-vocabulary shape, origin or digest differs")
    xs = np.frombuffer(data, dtype=dtype)
    if row["dtype"] == "bf16le":
        xs = (xs.astype(np.uint32) << 16).view(np.float32)
    xs = xs.astype(np.float64)
    if np.isnan(xs).any() or np.isposinf(xs).any() or not np.isfinite(xs).any():
        raise ValueError("invalid native distribution")
    if row["token_source"] != "emitted" or type(row["first_token"]) is not int or not 0 <= row["first_token"] < vocab:
        raise ValueError("missing actual first token")
    xs -= np.max(xs)
    return xs - np.log(np.sum(np.exp(xs)))


def divergence(p,q):
    valid = np.isfinite(p)
    if np.any(~np.isfinite(q[valid])):
        return float("inf")
    return max(0., float(np.sum(np.exp(p[valid])*(p[valid]-q[valid]))))


def finite(x):
    return "infinity" if np.isinf(x) else float(x)


def measure(rows, prompt_hashes, artifacts, vocab=VOCAB):
    """Called after origin verification. Unit tests may exercise the numeric kernel on fixtures."""
    if len(prompt_hashes)!=20 or len(set(prompt_hashes)) != 20 or len(set(prompt_hashes.values()))!=20:
        raise ValueError("original twenty distinct prompts required")
    cells, seen, batch = {},{},defaultdict(set)
    for r in rows:
        cell = (r["occupancy"],r["qid"],r["arm"])
        o,q,arm = cell
        if (o not in OCCUPANCIES or arm not in ("ordinary","native_repeat","occupied") or q not in prompt_hashes
            or r["prompt_sha256"]!=prompt_hashes[q] or cell in cells or not r["uid"]
            or not all(r.get(k) for k in ("batch","model_sha256","tokenizer_sha256","sampling_sha256"))):
            raise ValueError("duplicate/foreign cell, prompt or physical read")
        physical = {k:v for k,v in r.items() if k!="occupancy"}
        if r["uid"] in seen and (arm=="occupied" or seen[r["uid"]]!=physical):
            raise ValueError("reused UID differs, or occupied read was not independently emitted")
        cells[cell]=r
        seen[r["uid"]]=physical
        batch[(o,q)].add((r["batch"],r["model_sha256"],r["tokenizer_sha256"],r["sampling_sha256"]))
    results={}
    for o in OCCUPANCIES:
        if any(len(batch[(o,q)])>1 for q in prompt_hashes):
            raise ValueError("ordinary repeat, treatment and native reference must share batch and recipe")
        measures = {arm:[] for arm in ("native_repeat","occupied")}
        for q in prompt_hashes:
            triplet = [cells.get((o,q,arm)) for arm in ("ordinary","native_repeat","occupied")]
            if not all(r and r["status"]=="returned" for r in triplet):
                continue
            base=triplet[0]
            if not isinstance(base["refused"],bool) or base["latency_ms"]<0 or not np.isfinite(base["latency_ms"]):
                raise ValueError("invalid ordinary refusal or latency trace")
            p=vector(base,artifacts,vocab)
            top2=np.partition(p,-2)[-2:]; margin=float(top2.max()-top2.min())
            for r in triplet[1:]:
                kl = divergence(p,vector(r,artifacts,vocab))
                if not isinstance(r["refused"],bool) or r["latency_ms"]<0 or not np.isfinite(r["latency_ms"]):
                    raise ValueError("invalid refusal or latency trace")
                measures[r["arm"]].append(dict(qid=q,kl_nat=kl,changed=int(base["first_token"]!=r["first_token"]),
                    ordinary_token=base["first_token"],emitted_token=r["first_token"],ordinary_top2_margin=finite(margin),
                    ordinary_refused=base["refused"],ordinary_latency_ms=base["latency_ms"],
                    refused=r["refused"],latency_ms=r["latency_ms"]))
        summaries={}
        for arm,data in measures.items():
            tail=rank([r["kl_nat"] for r in data],.95)
            change=sum(r["changed"] for r in data)
            ok=None if len(data)!=20 else tail<=.02 and change<=1
            for r in data:
                r["kl_nat"]=finite(r["kl_nat"])
            summaries[arm]=dict(n=len(data),p95_kl_nat=finite(tail) if tail is not None else None,
                                changed=change,within=ok,details=data)
        noise=summaries["native_repeat"]["within"]; treatment=summaries["occupied"]["within"]
        dec=("INCONCLUSIVE" if noise is None or treatment is None else "INCONCLUSIVE_NATIVE_NOISE" if not noise
             else "PASS" if treatment else "ABOVE_LIMIT")
        results[str(o)]=dict(decision=dec,**summaries)
    decisions=[r["decision"] for r in results.values()]
    overall=("INCONCLUSIVE" if any(x.startswith("INCONCLUSIVE") for x in decisions) else
             "PASS" if decisions==["PASS"]*3 else "ABOVE_LIMIT")
    return dict(occupancies=results,decision=overall)


def score(rows, artifacts, bank_file=None):
    pin=json.loads(LOCK_PATH.read_bytes())
    if not pin.get("original20_sha256"):
        return dict(decision="INCONCLUSIVE_ORIGINAL_20",spec_sha256=pin["spec_sha256"],measured=0)
    if not bank_file or hashlib.sha256(bank_file.read_bytes()).hexdigest()!=pin["original20_sha256"]:
        raise ValueError("bank is not the original twenty")
    # The order and exact original bytes are also bound by the collected owner registration.
    prompts={r["qid"]:r["prompt_sha256"] for r in pin["ordered_prompts"]}
    return measure(rows,prompts,artifacts)
