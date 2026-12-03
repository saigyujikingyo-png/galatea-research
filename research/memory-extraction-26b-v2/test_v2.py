"""CPU regression for the operator's frozen reference and the actual v2 entry."""
import argparse
import json
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from calendar_rules import local_day, resolve_dates
from bind_service import verify_settings, witnessed_markers
from evidence import SourceIndex, language_lock
from formation import run_candidate, validate
from reference import Reference, quiet_children, pinned, OLD_REQUESTS_SHA
from run import registration
from scoring import score_rows, verify_derivation


def doc(*pairs,day="2026-11-29"):
    return {"dialogueId":"synthetic-26b-v2","date":day,"lang":"mixed",
            "turns":[{"speaker":s,"text":v,"lang":l} for s,v,l in pairs]}


def item(n,s,q=None,*,turn=0,who="partner",op="assert",targets=(),frm="2026-11-29",to=None):
    return {"id":n,"op":op,"kind":"fact","statement":s,"validFrom":frm,"validTo":to,
            "evidence":[{"turn":turn,"speaker":who,"quote":s if q is None else q}],"targets":list(targets)}


def reply(d,items):
    return json.dumps({"version":1,"dialogueId":d["dialogueId"],"items":items},ensure_ascii=False)


class ConstCounter:
    def count(self, messages):
        return max(1,sum(len(m["content"]) for m in messages)//3)


class FixedEncoder:
    def encode(self, text):
        return [1.0]+[0.0]*383


class FixedRanker:
    def __init__(self, fail=None):
        self.calls=0
        self.fail=fail
    def rank(self, text, embedding):
        self.calls+=1
        if self.calls==self.fail:
            raise ValueError("synthetic rank failure")
        return (["oldA"] if "blue" in text.lower() else ["oldB"]),[]


class ScriptClient:
    def __init__(self, items, foreign=False):
        self.items,self.foreign=items,foreign
        self.sent=[]
    def complete(self, body, timeout):
        b=json.loads(body)
        p=json.loads(b["messages"][-1]["content"])
        self.sent.append(p)
        d=p["dialogue"]
        if "pageId" not in p:
            answer=reply(d,self.items)
        else:
            rel=[]
            if "eligible" in p:
                rel=[{"itemId":0,"memoryId":"oldB" if self.foreign else "oldA","relation":"correction"}]
            answer=json.dumps({"version":1,"dialogueId":d["dialogueId"],"pageId":p["pageId"],"relations":rel})
        return {"accepted":True,"httpStatus":200,"content":answer,"finishReason":"stop",
                "usage":{"prompt_tokens":20,"completion_tokens":10}}


class SourceTests(unittest.TestCase):
    def test_distinct_route_markers_and_actual_flags(self):
        op,cl="open-"+"a"*32,"close-"+"b"*32
        lines=['GET /v1/models?g26_probe='+s+' HTTP/1.1" 200 OK' for s in (op,cl)]
        self.assertTrue(witnessed_markers(lines,[op,cl]))
        self.assertFalse(witnessed_markers(lines[:1],[op,cl]))
        self.assertFalse(witnessed_markers(lines[::-1],[op,cl]))
        opts=("--served-model-name gemma --tensor-parallel-size 1 --dtype bfloat16 --kv-cache-dtype bfloat16 "
              "--max-model-len 12288 --host 127.0.0.1 --port 8111 --enforce-eager --no-enable-prefix-caching").split()
        self.assertEqual(verify_settings(opts),8111)
        with self.assertRaises(ValueError): verify_settings(opts+["--port","8112"])
    def test_utf16_original_and_overlapping(self):
        d=doc(("partner","🌙 I have a blue coat. aaa","en"),("her","I have a red coat.","en"))
        ix=SourceIndex(d)
        s=ix.locate({"speaker":"partner","quote":"I have a blue coat.","turn":1})
        self.assertEqual((s["status"],s["turn"],s["start"],s["end"]),("relocated",0,3,22))
        self.assertEqual(ix.locate({"speaker":"partner","quote":"aa","turn":0})["status"],"repeated")
        self.assertEqual(ix.locate({"speaker":"her","quote":"blue coat","turn":0})["status"],"wrong_speaker")

    def test_speaker_repetition_and_exact_characters(self):
        d=doc(("partner","I have café.","en"),("her","I have café.","en"),("partner","I have café.","en"))
        ix=SourceIndex(d)
        for quote,speaker,turn,wanted in (("café","partner",0,"repeated"),("café","her",0,"speaker_turn_conflict"),
                                           ("cafe\u0301","her",1,"not_found"),("café","her",1,"exact")):
            self.assertEqual(ix.locate({"speaker":speaker,"quote":quote,"turn":turn})["status"],wanted)

    def test_language_evidence(self):
        def lock(*pairs,claim):
            return language_lock(claim,[{"quote":q,"turnLang":l} for q,l in pairs])["status"]
        self.assertEqual(lock(("私はお茶が好きです。","ja"),claim="I have a tea habit."),"translated")
        self.assertEqual(lock(("We have a blue coat.","en"),claim="We have a blue coat."),"match")
        for q in ("東京","May Taylor","University of the Arts","「I have a blue coat」"):
            self.assertEqual(lock((q,"ja"),claim=q),"pending")
        self.assertEqual(lock(("我喜欢茶。","zh"),("私はお茶が好きです。","ja"),claim="我喜欢茶。"),"pending")

    def test_calendar(self):
        def result(day,q,claim=None):
            return resolve_dates(day,"UTC",[{"quote":q}],day,None,claim or q)
        cases=(("2027-01-21","曹阿姨上周六从五楼搬到一楼。","2027-01-16"),
               ("2027-01-10","Tang sent the batch on Friday.","2027-01-08"),
               ("2027-01-11","We will meet on Thursday.","2027-01-14"),
               ("2027-01-01","先週の木曜日に仕事をしました。","2026-12-24"),
               ("2024-02-28","I will leave the day after tomorrow.","2024-03-01"),
               ("2026-11-29","I have a book titled ‘Tomorrow’.","2026-11-29"))
        for day,q,expected in cases:
            with self.subTest(q=q):self.assertEqual(result(day,q)["validFrom"],expected)
        for q in ("Thursday?", "I will move sometime.", "I moved on 2027-02-30.", "I meet on 01/02.",
                  "Two weeks after tomorrow I move.", "如果下周一有空我就去。", "我下下周一搬家。"):
            self.assertEqual(result("2027-01-10",q)["status"],"pending")
        self.assertEqual(result("2026-11-29","I have a plan.","I have a plan for December 24, 2027.")["status"],"pending")
        self.assertEqual(result("2026-11-29","I have a plan.","I have a plan for 12/24/2027.")["status"],"pending")
        self.assertEqual(result("2026-11-29","I have a dog. My friend will leave tomorrow.","I have a dog.")["status"],"pending")
        self.assertIsNone(local_day("2027-01-01T01:00:00","UTC"))
        self.assertEqual(local_day("2026-12-31T23:30:00-03:00","UTC").isoformat(),"2027-01-01")


class Integration(unittest.TestCase):
    def setUp(self):
        self.a="I have a blue coat."
        self.b="We have a warm coat."
        self.d=doc(("partner",self.a,"en"),("her",self.b,"en"))
        self.items=[item(0,self.a),item(1,self.b,turn=1,who="her")]

    def test_closure_independent_fact_survives(self):
        d=doc(("partner",self.a,"en"),("her",self.b,"en"),("partner","Please do not remember my coat.","en"))
        problem=item(2,"Please do not remember my coat.","not present",turn=2,op="do_not_remember",targets=[0])
        items,audit,_=validate(REF,reply(d,self.items+[problem]),d,"UTC")
        self.assertEqual([it["statement"] for it in items],[self.b])
        self.assertEqual(audit[0]["disposition"],"suppressed_by_rejected_control")

    def test_private_repeat_and_empty_target(self):
        c="Please do not remember my coat."
        d=doc(("partner",self.a,"en"),("partner",c,"en"))
        for targets in ([0],[]):
            items,audit,_=validate(REF,reply(d,[item(0,self.a),item(1,c,op="do_not_remember",turn=1,targets=targets),
                                                item(2,self.a)]),d,"UTC")
            self.assertEqual(REF.R.fold(d,items,[])["memories"],[])
            self.assertEqual(len(audit),3)

    def test_explicit_speaker_mismatch(self):
        d=doc(("her","I have a cat.","en"))
        items,raw,_=validate(REF,reply(d,[item(0,"The partner says they have a cat.","I have a cat.",who="her")]),d,"UTC")
        self.assertFalse(items)
        self.assertIn("statement_speaker_conflict",raw[0]["reasons"])
        both=doc(("her","I have a cat.","en"),("partner","I do not have a cat.","en"))
        claim=item(0,"The partner says they have a cat.","I have a cat.",who="her")
        claim["evidence"].append({"turn":1,"quote":"I do not have a cat.","speaker":"partner"})
        self.assertFalse(validate(REF,reply(both,[claim]),both,"UTC")[0])

    def test_source_order_and_trimmed_private_copy(self):
        text="My address is Red Dock."
        ctrl="Please forget my address."
        d=doc(("partner","🌙 "+text,"en"),("partner",ctrl,"en"))
        for rows in ([item(0,text),item(1,ctrl,turn=1,op="withdraw",targets=[0]),item(2,text[:-1],text[:-1])],
                     [item(0,ctrl,turn=1,op="withdraw",targets=[]),item(1,text)]):
            items,_,_=validate(REF,reply(d,rows),d,"UTC")
            self.assertFalse(REF.R.fold(d,items,[])["memories"])

    def pipeline(self, *, fail=None, foreign=False):
        pool={k:{"memoryId":k,"statement":"The old record.","lang":"en","validFrom":"2025-01-01","validTo":None}
              for k in ("oldA","oldB")}
        from types import SimpleNamespace
        client=ScriptClient(self.items,foreign=foreign)
        settings=dict(model="gemma",max_tokens=4096,temperature=0.0,top_p=1.0,thinking="off",structured_mode="response_format")
        ctx=REF.B.Context(client,ConstCounter(),FixedEncoder(),FixedRanker(fail),SimpleNamespace(pool=pool),settings,None)
        return run_candidate(REF,self.d,ctx,"UTC"),client

    def test_two_pass_and_foreign_pair(self):
        result,client=self.pipeline()
        self.assertEqual(result["status"],"COMPLETE",result.get("failure"))
        self.assertEqual(result["reviewInvocations"],1)
        self.assertEqual(result["encodeInvocations"],4)
        self.assertEqual(result["prediction"]["memories"][0]["conflicts"],["oldA"])
        self.assertEqual(client.sent[2]["eligible"]["0"],["oldA"])
        self.assertNotIn("gold",json.dumps(client.sent))
        self.assertEqual(self.pipeline(foreign=True)[0]["failure"]["check"],"OUTSIDE_RETRIEVED_PAIR")

    def test_partial_rank_is_counted(self):
        for fail in (2,4):
            r,_=self.pipeline(fail=fail)
            self.assertEqual(r["encodeInvocations"],fail)
            self.assertEqual(sum(v["rankReturned"] for g in r["rankQueries"].values() for v in g.values()),fail-1)
            self.assertEqual(r["status"],"INCOMPLETE")

    def test_real_original_text_to_memory_chain(self):
        from types import SimpleNamespace
        docs={d["dialogueId"]:d for d in REF.dialogues()}
        policy=REF.B.policy(REF.B.build_arms()["F2q"],SimpleNamespace(lang_of=REF.R.load_form_tools()["lang_of"]))
        path=pinned(REF.directory/"actual-03"/"records"/"F2q.requests.jsonl",OLD_REQUESTS_SHA)
        wire={}
        for l in path.read_text(encoding="utf-8").splitlines():
            raw=json.loads(l)
            b=raw.get("requestBody") or raw.get("body")
            wire[raw["requestSha256"]]=b
        complete=0
        for row in REF.historical():
            if row["status"]!="COMPLETE":
                continue
            for call in row["calls"]:
                call["requestBody"]=wire[call["requestSha256"]]
            verify_derivation(REF,row,docs[row["dialogueId"]],"UTC",policy)
            complete+=1
        self.assertEqual(complete,118)
        candidate,_=self.pipeline()
        candidate=json.loads(json.dumps(candidate))
        verify_derivation(REF,candidate,self.d,"UTC",policy)
        candidate["items"]=[]
        candidate.update(relations=[],output={"dialogueId":self.d["dialogueId"],"memories":[]})
        candidate["prediction"]=candidate["output"]
        with self.assertRaisesRegex(ValueError,"raw extraction"):
            verify_derivation(REF,candidate,self.d,"UTC",policy)

    def test_real_enrollment_and_identity_scoring(self):
        docs=REF.dialogues()
        reg=registration(REF,"cpu-synthetic-never-dispatch","UTC")
        self.assertEqual(len(reg["roster"]),120)
        old=REF.historical()
        labels=REF.R.load_gold()
        both=old+[dict(r,arm="F2q-v2") for r in old]
        comparison,_,facts=score_rows(REF,docs,labels,both,"UTC")
        self.assertEqual(len(facts),296*4)
        self.assertEqual(comparison["arms"]["F2q"]["score"],comparison["arms"]["F2q-v2"]["score"])
        self.assertAlmostEqual(comparison["arms"]["F2q"]["score"]["f1"],0.6064389002,places=8)
        self.assertEqual(comparison["paired"]["f1_micro"]["delta"],0)
        langs=comparison["arms"]["F2q"]["byEvidenceOrGoldLanguage"]
        self.assertEqual(sum(v["scoredPredictions"] for v in langs.values()),892)
        self.assertEqual(sum(v["truePredictions"] for v in langs.values()),
                         round(892*comparison["arms"]["F2q"]["score"]["precision"]))
        self.assertEqual(sum(v["referenceTranslations"] for v in langs.values()),58)
        with self.assertRaises(ValueError):score_rows(REF,docs,labels,both+[old[0]],"UTC")


if __name__=="__main__":
    quiet_children()
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference",type=Path,required=True)
    a,remaining=parser.parse_known_args()
    REF=Reference(a.reference)
    unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
