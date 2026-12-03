"""Finite synthetic exogenous scenarios using the actual edge M1 and ProsodyB.
No audio device, neural model, labels, training or effects. Labels come later from native-loop receipts.
Families describe distinct timing/noise patterns; variants remain in the same split.
"""
import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import random
import sys

FAMILIES = (
    ("brief-followup", "train", 14, .65, .04, 0),
    ("delayed-return", "train", 36, .35, .04, 0),
    ("bursty-interruption", "train", 12, .85, .08, 0),
    ("slow-explanation", "train", 28, .30, .04, 1),
    ("noisy-repair", "train", 20, .70, .25, 0),
    ("quiet-question", "train", 150, .20, .02, 0),
    ("alternating-pace", "train", 21, .55, .10, 2),
    ("uncertain-channel", "train", 32, .50, .18, 3),
    ("fast-noisy-followup", "dev", 15, .75, .20, 0),
    ("long-quiet-explanation", "dev", 150, .25, .02, 1),
    ("alternating-repair", "dev", 25, .60, .22, 2),
    ("sparse-uncertain-return", "dev", 42, .45, .15, 3),
)
START = 1_000_000
DURATION = 180_000
DECISIONS = (25, 50, 75, 105, 135, 165)


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def scenario(edge, spec, variant):
    name, split, gap, urgency, noise, pattern = spec
    seed = int.from_bytes(hashlib.sha256((name + ":" + str(variant)).encode()).digest()[:8], "big")
    rng = random.Random(seed)
    m1, pb = edge["m1"].M1(), edge["prosody"].ProsodyB()
    pb.m1 = m1
    versions = edge["affect_features"].source_versions()
    schedule, utterances = [], []
    t = 3.0 + rng.uniform(0, 2)
    while t < 170:
        u = min(.95, max(.05, urgency + rng.uniform(-.18, .18)))
        duration = (3.2 if pattern == 1 else 1.8) + rng.uniform(-.5, .7)
        utterances.append({"on": t, "off": t+duration, "urgency": u, "number": len(utterances),
                           "speaker": "other" if pattern == 3 and len(utterances)%3 == 1 else "to_her"})
        # Exogenous tempo depends on current latent state, never on a label or a runtime arm.
        local_gap = gap * (1.35 if pattern == 2 and len(utterances)%2 else .75 if pattern == 2 else 1)
        t += local_gap * (1.25 - .5*u) + rng.uniform(-2, 2)
    by_end = sorted(utterances, key=lambda x:x["off"])
    next_end = 0
    frame_hash = hashlib.sha256()
    feature_id = 0
    for k in range(int(DURATION/32)+1):
        seconds = START/1000 + k*.032
        local = k*.032
        active = next((u for u in utterances if u["on"] <= local < u["off"]), None)
        on = active is not None
        u = active["urgency"] if on else urgency
        phase = 2*math.pi*(3+3*u)*local
        spike = not on and rng.random() < noise*.003
        frame = {"t": seconds, "p": .92 if on else .08, "db": (-36+14*u+4*math.sin(phase)+rng.gauss(0,noise*3)) if on else (-14 if spike else -61+rng.gauss(0,1)),
                 "f0": (4*math.sin(phase*.35)+u*3*(local-active["on"])/max(.1,active["off"]-active["on"])) if on else 0,
                 "voiced": bool(on and rng.random() > noise), "on": on, "playing": False}
        frame_hash.update((encode(frame)+"\n").encode())
        for summary in m1.push(frame):
            wire = edge["affect_features"].from_m1(summary, versions)
            feature_id += 1
            delay = 350 if pattern == 3 and feature_id%5 == 0 else 32
            schedule.append({"kind":"features", "id":"d-"+str(feature_id),
                "atMs":round(seconds*1000)+delay,
                "sampleStartMs":round(wire["t_start"]*1000), "sampleEndMs":round(wire["t_end"]*1000),
                "sourceHeardId":None, "groups":wire["groups"]})
        pb.frame(frame)
        while next_end < len(by_end) and by_end[next_end]["off"] <= local:
            utterance = by_end[next_end]; next_end += 1
            uid = "heard-"+str(utterance["number"])
            at = round(seconds*1000)+100
            event = {"ev":"turn_end", "t_speech_on":START/1000+utterance["on"],
                "t_speech_off":START/1000+utterance["off"], "report":{"track_id":"synthetic-partner", "seq":utterance["number"]+1}}
            summary = pb.verdict(event); summary["own_sound"] = False
            schedule.append({"kind":"heard", "id":uid, "atMs":at,
                "sampleStartMs":round(event["t_speech_on"]*1000), "sampleEndMs":round(event["t_speech_off"]*1000),
                "text":"Synthetic utterance.", "addressed":utterance["speaker"],
                "turn":{"endProbability":round(.2+.65*(1-utterance["urgency"]),4), "backchannel":False, "event":"ended"}})
            wire = edge["affect_features"].from_prosody(summary, {"body_id":"synthetic", "session":"synthetic", "seq":utterance["number"]+1}, versions)
            schedule.append({"kind":"features", "id":"b-"+str(utterance["number"]), "atMs":at+20,
                "sampleStartMs":round(wire["t_start"]*1000), "sampleEndMs":round(wire["t_end"]*1000),
                "sourceHeardId":uid, "groups":wire["groups"]})
    for i, dt in enumerate(DECISIONS):
        current = next((u for u in reversed(utterances) if u["on"] <= dt), utterances[0])
        # One environment outcome per opportunity, used only if that arm actually sends.
        r = rng.random()
        terminal = "fault" if r < noise*.7 else "speech_to_her" if r < noise*.7+current["urgency"]*.48 else "complete"
        dispatch, begin, after = "handed_over", 150, 3500
        if pattern == 3 and i == 1:
            dispatch, begin, after, terminal = "unknown", None, None, None
        elif pattern == 3 and i == 3:
            dispatch, begin, after, terminal = "not_sent", None, None, None
        elif pattern == 2 and i == 2:
            terminal = "cancelled"
        logits = {k:-4 for k in ("THINK","RECALL","SPEAK","ASK","ACT","REST","SILENT")}
        logits.update(SPEAK=.02 if i%3 else .12, SILENT=0)
        schedule.append({"kind":"decide", "id":"decision-"+str(i), "atMs":START+dt*1000,
            "decision":{"version":5,"z":logits,"payloads":{"SPEAK":{"mode":"SAY","say":"Synthetic response."}}},
            "outcome":{"dispatch":dispatch,"playbackStartAfterMs":begin,"terminalAfterMs":after,"terminal":terminal}})
    pb.close()
    schedule = [r for r in schedule if r["atMs"] <= START+DURATION]
    schedule.sort(key=lambda r:r["atMs"])
    value = {"format":"affect-native-loop/1", "sceneId":name+"-v"+str(variant), "familyId":name,
             "split":split, "startMs":START, "endMs":START+DURATION, "schedule":schedule}
    provenance = {"sceneId":value["sceneId"], "seed":seed, "source":"synthetic-exogenous-DSP-frames",
                  "frameCount":int(DURATION/32)+1, "frameSha256":frame_hash.hexdigest(),
                  "ownSound":False,"maxDecisionGapMs":30000,"labels":"NOT_BUILT", "versions":versions}
    return value, provenance


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--edge-source",required=True);ap.add_argument("--output",required=True)
    a=ap.parse_args();source=Path(a.edge_source).resolve();out=Path(a.output).resolve()
    out.mkdir(exist_ok=False,parents=True)
    (out/"INDEX.md").write_text("Synthetic DSP scenarios; no real input, model, labels, training or device effects.\n",encoding="utf8")
    sys.path.insert(0,str(source));edge={n:importlib.import_module(n) for n in ("m1","prosody","affect_features")}
    scenarios=[];provenance=[]
    for family in FAMILIES:
        for variant in (0,1):
            value,proof=scenario(edge,family,variant);scenarios.append(value);provenance.append(proof)
    (out/"scenarios.json").write_text(encode(scenarios)+"\n",encoding="utf8")
    (out/"sample-two.json").write_text(encode([scenarios[0],scenarios[-2]])+"\n",encoding="utf8")
    pins={n+".py":hashlib.sha256((source/(n+".py")).read_bytes()).hexdigest() for n in edge}
    receipt={"generatorSha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"producerSha256":pins,
             "scenarioSha256":hashlib.sha256((out/"scenarios.json").read_bytes()).hexdigest(),
             "trainFamilies":8,"devFamilies":4,"variantsPerFamily":2,"testOpened":False,"provenance":provenance}
    (out/"source.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(json.dumps({"scenarios":len(scenarios),"sha256":receipt["scenarioSha256"],"eventRows":sum(len(s["schedule"]) for s in scenarios)}))

if __name__=="__main__":main()
