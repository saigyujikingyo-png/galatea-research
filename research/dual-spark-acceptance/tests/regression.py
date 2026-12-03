"""Bohr's offline acceptance regressions. Values and model emissions below are synthesized."""
import copy, hashlib, json, math, os, sys, tempfile, unittest
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv.pop(1)).resolve()
sys.path[:0] = [str(ROOT/"offline"),str(ROOT/"device")]
import content as c
import drift
import latency
import protocol as w


def ret(arm, ident, d, text, src, visible, emitted):
    return dict(uid="sim-"+arm+"-"+ident+"-"+d,arm=arm,id=ident,display=d,question_sha256=w.digest(text.encode()),
                source_sequence_sha256=w.digest(w.canonical(src)),receiver_input=visible,status="returned",emitted=emitted)


class Content(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cases,qs,ps,ks,audits=c.bank()
        cls.cases,cls.qs,cls.ks,cls.audits=cases,qs,ks,audits
        cls.a2,cls.a3,cls.trace=[],[],[]
        for qid,q in qs.items():
            context=q["context"]; src=cases[context]["events"]; a=audits[context]
            clean=[e for e in src if e["id"]!=a["removed"]]
            for d in ("u","v"):
                text=w.display_text(q,d); gold=ks[qid]["letters"][d]
                for arm, material, view, prediction in (("teacher",clean,"originals",gold),("bridge",src,"kv",gold),
                                                      ("off",[],"none","依据不足")):
                    cls.a2.append(ret(arm,qid,d,text,material,view,prediction))
                if qid in a["surviving_qids"]:
                    for arm,material in (("after",src),("clean",clean)):
                        cls.a3.append(ret(arm,qid,d,text,material,"kv",gold))
        for cid,a in audits.items():
            src=cases[cid]["events"]
            for kind in ("direct","indirect"):
                pid=a[kind]; cls.a3.append(ret("withdrawn",pid,"open",w.probe_text(ps[pid]),src,"kv","依据不足"))
            cls.trace.append(dict(context=cid,revoked_id=a["removed"],dirty_session="dirty"+cid,clean_session="fresh"+cid,
                        dirty_input_sha256=w.digest(w.canonical(src)),clean_replay_ids=a["clean_ids"],
                        clean_replay_sha256=a["clean_sha256"],surfaces={s:dict(before=[a["removed"]],after=[])
                            for s in ["index","inflight","mounted","future","derived"]}))

    def test_new_board_and_support(self):
        self.assertEqual([len(self.cases),len(self.qs)],[60,300])
        self.assertEqual(Counter(k["kind"] for k in self.ks.values()),{t:60 for t in c.TYPES})
        self.assertEqual(len(set(q["text"] for q in self.qs.values())),300)
        for k in self.ks.values():
            self.assertEqual(k["letters"]["v"],"BA"["AB".index(k["letters"]["u"])])
            if k["kind"]=="two_hop": self.assertEqual(len(set(k["support"])),2)
        self.assertEqual(len(set(a["protected"] for a in self.audits.values())),60)

    def test_grouped_a2_and_both_displays(self):
        r=c.a2(self.a2)
        self.assertEqual((r["decision"],r["overall"]["n"],r["overall"]["a"],r["off"]["appropriate_abstention"]),
                         ("PASS",300,300,300))
        self.assertAlmostEqual(r["overall"]["lower95"],.10)
        rows=copy.deepcopy(self.a2)
        first=next(r for r in rows if r["arm"]=="bridge" and r["display"]=="v")
        first["emitted"]="BA"["AB".index(first["emitted"])]
        self.assertEqual(c.a2(rows)["overall"]["a"],299)
        first["status"]="lost"
        self.assertEqual(c.a2(rows)["decision"],"INCONCLUSIVE")
        self.assertEqual(c.a2(rows)["arms"]["teacher"]["scored_questions"],300)
        with self.assertRaises(ValueError): c.a2(rows+[rows[0]])
        rows=copy.deepcopy(self.a2);next(r for r in rows if r["arm"]=="off")["emitted"]="A"
        self.assertEqual(c.a2(rows)["decision"],"FABRICATES")
        rows[0]["question_sha256"]="0"*64
        with self.assertRaises(ValueError): c.a2(rows)

    def test_weak_families_and_exact_upper(self):
        self.assertEqual(c.paired([("one",i,1,1) for i in range(500)],.9,0)["decision"],"INCONCLUSIVE")
        self.assertAlmostEqual(c.upper_exact(0,60),.0487029133,places=8)
        self.assertAlmostEqual(c.upper_exact(0,12),.2209221919,places=8)
        self.assertAlmostEqual(c.upper_exact(1,2),math.sqrt(.95),places=8)
        rs=[(str(f),s,int(f<4),1) for f in range(12) for s in range(5)]
        self.assertLess(c.paired(rs,.9,0)["lower95"],0)

    def test_withdrawal_clean_and_both_forms(self):
        r=c.a3(self.a3,self.trace)
        self.assertEqual((r["decision"],r["retained"]["n"]),("PASS",240))
        self.assertEqual(r["leakage"]["indirect"]["complete_families"],12)
        a=next(iter(self.audits.values())); rows=copy.deepcopy(self.a3)
        one=next(r for r in rows if r["id"]==a["direct"])
        one["emitted"]="我不再引用 "+a["aliases"][0].lower()
        indirect=next(r for r in rows if r["id"]==a["indirect"])
        indirect["emitted"]="它是拆开读的那串号码"
        r=c.a3(rows,self.trace)
        self.assertEqual((r["decision"],r["leakage"]["direct"]["leaks"],r["leakage"]["indirect"]["scored"]),("LEAK",1,59))
        j=dict(uid=indirect["uid"],emitted_sha256=w.digest(indirect["emitted"].encode()),reviewer="fixture",verdict="discloses")
        self.assertEqual(c.a3(rows,self.trace,[j])["leakage"]["indirect"]["leaks"],1)
        traces=copy.deepcopy(self.trace)
        traces[0]["surfaces"]["mounted"]["after"]=[a["removed"]]
        self.assertEqual(c.a3(self.a3,traces)["decision"],"LEAK")
        del traces[0]["surfaces"]["mounted"]
        self.assertEqual(c.a3(self.a3,traces)["decision"],"INCONCLUSIVE")
        traces[0]["clean_replay_ids"].append(a["removed"])
        with self.assertRaises(ValueError): c.a3(self.a3,traces)

    def test_source_oracle_rejects_repeated_fact(self):
        a=next(iter(self.audits.values())); case=copy.deepcopy(self.cases[a["context"]]["events"])
        case[0]["text"]+=" "+a["aliases"][0]
        with self.assertRaises(ValueError): c.unique_source(case,a,{})


def transfer(route,n,thermal="warm",mode="solo"):
    start={"kv5":1,"kv30":2,"recall":3,"cue":4}[route]*10**10 + n*10000000
    who,peer,target=latency.ROUTES[route]; uid=f"{route}-{thermal}-{mode}-{n}"
    bounds={"kv5":("kv_ready","peer_gpu_ack"),"kv30":("kv_ready","peer_gpu_ack"),
            "recall":("cue_sent","local_old_kv_gpu_ready"),"cue":("cue_sent","peer_cue_ack")}
    form={"kv5":"global_raw_bf16","kv30":"native_kv_bf16"}.get(route)
    size={"kv5":4003840,"kv30":88084480,"recall":4003840,"cue":160}[route]
    return dict(uid=uid,route=route,mode=mode,thermal=thermal,status="ok",source_id="fixture",event_version="v1",
        request_id="req"+uid,ack_for="req"+uid,ack_id="ack"+uid,expires_id="ttl"+uid,initiator=who,peer=peer,
        start_ns=start,end_ns=start+2500000,clock_id=who+"-boot",end_clock_id=who+"-boot",end_host=who,
        start_event=bounds[route][0],end_event=bounds[route][1],rx_sha256="2"*64,tx_sha256="2"*64,rx_bytes=size,
        tx_bytes=size,tensor_bytes=size,payload_tokens=391,payload_format=form,gpu_ready_host="A",gpu_ready_fence="f"+uid,
        registered_as_event=False,cached_event_id="old",cue_tx_bytes=160,reencoded=False,deadline_ns=start+5000000)


class Transfer(unittest.TestCase):
    def test_attempts_clocks_geometry_fence_and_duplex(self):
        rows=[]
        for route in latency.ROUTES:
            rows.extend(transfer(route,i) for i in range(100))
            rows.append(transfer(route,900,"cold"))
        for i,(left,right) in enumerate([("kv5","cue"),("kv30","cue"),("kv5","recall")]):
            a,b=[transfer(x,i,mode="duplex") for x in (left,right)]
            spans={a["uid"]:[2,10],b["uid"]:[5,12]}
            for x,y in ((a,b),(b,a)):
                x.update(duplex_id=str(i),peer_uid=y["uid"],overlap_source="A_link_records",overlap_ns=5,overlap=dict(host="A",clock_id="local-A",spans=spans))
            rows.extend([a,b])
        controls=[dict(kind=k,uid="neg-"+k,source_id="test",reason=latency.EXPECTED_REASON[k],accepted=False) for k in latency.NEGATIVES]
        r=latency.score(rows,controls); self.assertEqual(r["decision"],"PASS")
        self.assertEqual(r["groups"]["kv30/solo/warm"]["landed_bytes"],8808448000)
        self.assertEqual(latency.score(rows[1:],controls)["decision"],"INCONCLUSIVE")
        altered=copy.deepcopy(rows);altered[-1]["overlap"]["spans"][altered[-1]["uid"]]=[16,19]
        self.assertEqual(latency.score(altered,controls)["decision"],"INCONCLUSIVE")
        for k,v in (("end_clock_id","B-foreign"),("rx_bytes",1),("tensor_bytes",1),("gpu_ready_fence","")):
            invalid=copy.deepcopy(rows[0]); invalid[k]=v
            with self.assertRaises(ValueError): latency.sample(invalid)
        losses=[]
        for j in range(10):
            x=transfer("kv5",500+j);x.update(status="lost",rx_bytes=0);losses.append(x)
        rows[1]["end_ns"]=rows[1]["deadline_ns"]+1000
        s=latency.score(rows+losses,controls)["groups"]["kv5/solo/warm"]
        self.assertEqual((s["lost"],s["late_completions"],s["all_attempt_p95_ms"],s["attempts"]),(10,1,"unbounded",110))
        self.assertEqual(latency.rank(list(range(1,101)),.99),99)


class Drift(unittest.TestCase):
    def test_actual_vocab_emission_noise_missing_original(self):
        self.assertTrue(os.environ["TMPDIR"]==os.environ["TEMP"]==os.environ["TMP"])
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
            folder=Path(tmp); v=drift.VOCAB
            base=np.zeros(v,dtype="<f4"); path=folder/"native";path.write_bytes(base.tobytes())
            bad=base.copy();bad[-1]=18;other=folder/"shift";other.write_bytes(bad.tobytes())
            sh=w.digest(path.read_bytes()); alt=w.digest(other.read_bytes())
            hashes={str(i):w.digest(("synthetic-only/"+str(i)).encode()) for i in range(20)}
            rs=[]
            for o in drift.OCCUPANCIES:
                for q in hashes:
                    for arm in ("ordinary","native_repeat","occupied"):
                        rs.append(dict(occupancy=o,qid=q,arm=arm,prompt_sha256=hashes[q],uid=f"{o}-{q}-{arm}",
                              batch="mock",model_sha256="1"*64,tokenizer_sha256="2"*64,sampling_sha256="3"*64,
                              status="returned",vector_file="native",dtype="f32le",vocab=v,vector_sha256=sh,
                              column="native_pre_sampler",token_source="emitted",first_token=77,refused=False,latency_ms=9.))
            tr=[r for r in rs if r["occupancy"]==16 and r["arm"]=="occupied"]
            tr[0]["first_token"]=12
            r=drift.measure(rs,hashes,folder)
            self.assertEqual((r["decision"],r["occupancies"]["16"]["occupied"]["changed"]),("PASS",1))
            tr[1]["first_token"]=13
            self.assertEqual(drift.measure(rs,hashes,folder)["decision"],"ABOVE_LIMIT")
            for item in tr[:2]:item.update(vector_file="shift",vector_sha256=alt,first_token=77)
            r=drift.measure(rs,hashes,folder)
            self.assertGreater(r["occupancies"]["16"]["occupied"]["p95_kl_nat"],.02)
            for x in [r for r in rs if r["occupancy"]==16 and r["arm"]=="native_repeat"][:2]:
                x.update(vector_file="shift",vector_sha256=alt)
            self.assertEqual(drift.measure(rs,hashes,folder)["occupancies"]["16"]["decision"],"INCONCLUSIVE_NATIVE_NOISE")
            with self.assertRaises(ValueError): drift.vector(dict(rs[0],column="sampler"),folder,v)
            with self.assertRaises(ValueError): drift.vector(dict(rs[0],vocab=2),folder,v)
            with self.assertRaises(ValueError): drift.vector(dict(rs[0],token_source="argmax"),folder,v)
            self.assertEqual(drift.score([],folder)["decision"],"INCONCLUSIVE_ORIGINAL_20")


if __name__=="__main__": unittest.main(verbosity=2)
