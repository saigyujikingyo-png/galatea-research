"""Synthetic finite-job tests; no device, Docker, model, network or Torch."""
from pathlib import Path
import copy
import importlib.util
import json
import tempfile
import threading
import time
import unittest
from unittest import mock

spec=importlib.util.spec_from_file_location("r5_bench",Path(__file__).with_name("bench.py"))
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)

def fixture():
    def request(wire,i):
        return {"messages":[{"role":"system","content":f"protocol-{wire}"}]+
                [{"role":"system" if k==0 else "user","content":f"synthetic-{i}-{k}"} for k in range(3)],
                "response_format":{"type":"json_schema","json_schema":{"name":f"synthetic-{wire}"}}}
    return {"schema":"r5-tp2-requests/1","source":"synthetic-research-fixture",
            "composition":{"promptLayout":"stable-prefix","nativeHostAccepted":False},
            "cases":[{"id":f"case-{i:02d}","v5":request(5,i),"v6":request(6,i)} for i in range(16)]}

def junction():
    return [{"id":str(i),"request":{"model":"m","n":1,"stream":True,"stream_options":{"include_usage":True},
        "chat_template_kwargs":dict(b.THINKING_OFF),**b.probe.JUNCTION_DECODE,
        "response_format":{"type":"json_schema","json_schema":{
            "name":"galatea_cognitive_decision_v6","schema":{"properties":{"version":{"const":6}}}}},
        "cache_salt":"synthetic-S" if i<3 else "synthetic-U",
        "messages":[{"role":"user","content":str(min(i,2))}]}} for i in range(5)]

def complete(content="synthetic"):
    return {"status":"COMPLETE","httpStatus":200,"error":None,"done":True,"finishReason":"stop",
            "content":content,"reasoning":"","usage":{"prompt_tokens":20,"completion_tokens":2,
            "total_tokens":22,"prompt_tokens_details":{"cached_tokens":0}}}

class CompileTests(unittest.TestCase):
    def test_exact_finite_grid_distinct_ids_and_recipe(self):
        jobs=b.compile_jobs(fixture(),junction())
        self.assertEqual(len(jobs),1308)
        self.assertEqual([sum(j["block"]==x for j in jobs) for x in b.BLOCK_COUNTS],
                         [2,32,128,500,500,64,12,1,64,5])
        self.assertEqual(len({j["id"] for j in jobs}),1308)
        for j in jobs:
            r=j["request"];self.assertEqual(r["chat_template_kwargs"],b.THINKING_OFF)
            self.assertEqual(r["model"],"m");self.assertEqual(r["stream_options"],{"include_usage":True})
            self.assertEqual(b.sha(b.encoded(r)),j["requestSha256"])
        self.assertEqual([j["request"]["seed"] for j in jobs if j["block"]=="A"],
                         list(range(5000,5016))+list(range(5100,5116)))
        for name in ("C-xg","C-gd"):
            self.assertEqual([j["seed"] for j in jobs if j["block"]==name],list(range(500)))
        self.assertTrue(all("seed" not in j["request"] for j in jobs if j["block"]=="D"))

    def test_only_paired_wire_changes_and_no_input_mutation(self):
        f=fixture();old=copy.deepcopy(f);h=junction();prior=copy.deepcopy(h)
        jobs=b.compile_jobs(f,h)
        self.assertEqual(f,old);self.assertEqual(h,prior)
        for j in jobs:
            if j["block"] in ("A","B","D","G"):
                self.assertEqual(j["request"]["temperature"],1)
                self.assertEqual(j["request"]["top_p"],.95)
                self.assertEqual(j["request"]["max_tokens"],512)
        g=[j for j in jobs if j["block"]=="G"]
        self.assertEqual(len({(j["case"],j["wire"],j["seed"]) for j in g}),64)
        self.assertEqual([j["request"] for j in jobs if j["block"]=="H"],[x["request"] for x in h])

    def test_changed_case_pair_bad_count_or_thinking_rejected(self):
        for change in ("length","id","context"):
            f=fixture()
            if change=="length":f["cases"].pop()
            if change=="id":f["cases"][0]["id"]="../outside"
            if change=="context":f["cases"][0]["v6"]["messages"][1]["content"]="different"
            with self.assertRaises(ValueError):b.compile_jobs(f,junction())
        h=junction();h[0]["request"]["chat_template_kwargs"]["enable_thinking"]=True
        with self.assertRaisesRegex(ValueError,"JUNCTION_THINKING"):b.compile_jobs(fixture(),h)

    def test_native_junction_uses_its_frozen_v6_decoder_without_changing_inputs(self):
        original=junction();before=copy.deepcopy(original)
        jobs=[j for j in b.compile_jobs(fixture(),original) if j["block"]=="H"]
        self.assertEqual([j["wire"] for j in jobs],[6]*5)
        self.assertEqual([j["request"] for j in jobs],[j["request"] for j in before])
        self.assertEqual(original,before)
        for bad in ("missing","v5-name","v5-const"):
            changed=junction()
            if bad=="missing":del changed[0]["request"]["response_format"]
            elif bad=="v5-name":changed[0]["request"]["response_format"]["json_schema"]["name"]="galatea_cognitive_decision_v5"
            else:changed[0]["request"]["response_format"]["json_schema"]["schema"]["properties"]["version"]["const"]=5
            with self.assertRaisesRegex(ValueError,"JUNCTION_WIRE_V6"):
                b.compile_jobs(fixture(),changed)

    def test_png_is_fixed_generated_pixels_not_media(self):
        import base64,struct,zlib
        raw=base64.b64decode(b.synthetic_image().split(",")[1]);self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
        offset=8;chunks={}
        while offset<len(raw):
            n=struct.unpack(">I",raw[offset:offset+4])[0];name=raw[offset+4:offset+8]
            chunks[name]=raw[offset+8:offset+8+n];offset+=12+n
        self.assertEqual(struct.unpack(">II",chunks[b"IHDR"][:8]),(16,16))
        row=b"\0"+b"\xff\0\0"*8+b"\0\0\xff"*8
        self.assertEqual(zlib.decompress(chunks[b"IDAT"]),row*16)

    def test_fixed_length_is_not_misreported_decision_completion(self):
        j={"fixedLength":True};r=complete("x");r.update(status="TRUNCATED",finishReason="length")
        r["usage"].update(completion_tokens=256,total_tokens=276)
        self.assertTrue(b.response_eligible(j,r))
        self.assertFalse(b.response_eligible({"fixedLength":False},r))
        for key,value in (("done",False),("reasoning","unexpected"),("httpStatus",500)):
            bad=copy.deepcopy(r);bad[key]=value;self.assertFalse(b.response_eligible(j,bad))
        r["usage"]["completion_tokens"]=255;self.assertFalse(b.response_eligible(j,r))

    def test_sentinel_malformed_extra_duplicate_and_terminal_flags_retained(self):
        raws=['{"city":"Paris"}','{"city":"London","city":"Paris"}','{"city":"unknown"}',
              '{"city":"Tokyo","tag":"ok"}','{"city":"Tokyo","tag":"no"}','{"city":"Paris","extra":1}']
        rows=[{"block":"C-gd" if i in (3,4) else "C-xg","seed":i,"transportEligible":True,
               "result":{"content":raw}} for i,raw in enumerate(raws)]
        result=b.sentinel_rows(rows,"MTP5")
        self.assertEqual([r["valid"] for r in result],[True,False,False,True,False,False])
        rows[0]["transportEligible"]=False
        self.assertFalse(b.sentinel_rows(rows,"MTP5")[0]["valid"])

class AdmissionTests(unittest.TestCase):
    def test_actual_token_counts_deduplicate_and_reject_overflow_or_estimate(self):
        jobs=b.compile_jobs(fixture(),junction());calls=[]
        def fetch(path,deadline,body):
            self.assertEqual(path,"/tokenize");calls.append(body)
            return b.encoded({"count":1000})
        result=b.token_preflight(jobs,time.monotonic()+5,fetch)
        self.assertEqual(len(result),len(calls));self.assertLess(len(calls),60)
        self.assertEqual(sum(len(r["jobIds"]) for r in result),1308)
        for count in (16300,"1000",0,False,None):
            with self.assertRaisesRegex(ValueError,"ACTUAL_TOKENIZER_BUDGET"):
                b.token_preflight(jobs,time.monotonic()+5,lambda *a:b.encoded({"count":count}))

    def test_actual_container_arm_and_ordered_argv_are_bound(self):
        args=["serve","--tensor-parallel-size","2","--nnodes","2","--node-rank","0",
              "--max-model-len","16384","--max-num-seqs","4","--max-num-batched-tokens","16384"]
        cid="a"*64
        binding={"schema":"r5-tp2-arm-binding/1","arm":"B0","imageSha256":b.IMAGE,
                 "patchSha256":b.PATCH,"rank0Cid":cid,"effectiveArgvSha256":b.probe.config_digest(args)}
        observed={"Id":cid,"Image":"sha256:"+b.IMAGE,"State":{"Running":True},"Args":args}
        self.assertEqual(b.verify_runtime(binding,observed)["arm"],"B0")
        bad=copy.deepcopy(observed);bad["Args"]+=["--max-num-batched-tokens","8192"]
        with self.assertRaisesRegex(ValueError,"RUNNING_ARGV_CHANGED"):b.verify_runtime(binding,bad)
        binding["arm"]="MTP5"
        with self.assertRaisesRegex(ValueError,"ACTUAL_ARM"):b.verify_runtime(binding,observed)
        cfg={"method":"mtp","num_speculative_tokens":5,"draft_sample_method":"greedy","rejection_sample_method":"standard"}
        args+=["--speculative-config",json.dumps(cfg)]
        binding["effectiveArgvSha256"]=b.probe.config_digest(args)
        self.assertEqual(b.verify_runtime(binding,observed)["arm"],"MTP5")
        observed["State"]["Running"]=False
        with self.assertRaisesRegex(ValueError,"ORIGINAL_RUNNING"):b.verify_runtime(binding,observed)

    def test_auxiliary_timer_closes_original_socket_before_accepting_slow_response(self):
        sock=mock.Mock();connection=mock.Mock();connection.sock=sock
        response=mock.Mock();response.status=200;response.read.return_value=b'{"count":10}'
        connection.getresponse.return_value=response
        class Timer:
            daemon=False
            def __init__(self,seconds,callback):self.callback=callback
            def start(self):self.callback()
            def cancel(self):pass
            def join(self):pass
        with mock.patch.object(b.http.client,"HTTPConnection",return_value=connection),mock.patch.object(b.threading,"Timer",Timer):
            with self.assertRaisesRegex(ValueError,"AUXILIARY_DEADLINE"):b.json_request("/tokenize",time.monotonic()+5,{})
        sock.shutdown.assert_called_once();sock.close.assert_called_once();response.close.assert_called_once()

class SchedulingTests(unittest.TestCase):
    def jobs(self):
        jobs=[]
        for block,n in (("A",1),("B",5),("D",3),("H",1)):
            for i in range(n):
                jobs.append({"id":f"{block}-{i}","block":block,"case":None,"wire":6,"seed":None,
                             "fixedLength":False,"request":{},"requestSha256":"synthetic"})
        return jobs

    def test_concurrent_batches_drain_before_unseeded_and_keep_each_result(self):
        lock=threading.Lock();active=0;peak=0;finished=set();barrier=threading.Barrier(4)
        def post(endpoint,request,deadline,path):
            nonlocal active,peak
            name=path.stem
            with lock:active+=1;peak=max(peak,active)
            if name in ("B-0","B-1","B-2","B-3"):barrier.wait(2)
            if name.startswith("D-"):
                with lock:self.assertTrue({f"B-{i}" for i in range(5)}<=finished)
            path.write_bytes(b"synthetic")
            with lock:active-=1;finished.add(name)
            return complete()
        with tempfile.TemporaryDirectory(prefix="r5-bench-") as tmp:
            rows=b.execute_blocks(self.jobs(),tmp,time.monotonic()+5,post=post,context={"runId":"synthetic","arm":"B0"})
            self.assertEqual(len(rows),10);self.assertEqual(peak,4);self.assertEqual(active,0)
            self.assertTrue(all(r["runId"]=="synthetic" and r["CoreDecode"]=="NOT_RUN" for r in rows))

    def test_incomplete_batch_finishes_started_peers_then_stops_no_replay(self):
        started=[];lock=threading.Lock()
        def post(endpoint,request,deadline,path):
            with lock:started.append(path.stem)
            r=complete()
            if path.stem=="B-0":r.update(status="INCOMPLETE",done=False)
            return r
        with tempfile.TemporaryDirectory(prefix="r5-bench-") as tmp:
            with self.assertRaisesRegex(ValueError,"INCOMPLETE_BATCH_NO_FURTHER_REQUESTS"):
                b.execute_blocks(self.jobs(),tmp,time.monotonic()+5,post=post)
            self.assertEqual(set(started),{"A-0","B-0","B-1","B-2","B-3"})
            self.assertEqual(len(list(Path(tmp).glob("*.result.json"))),5)

    def test_existing_request_record_is_never_overwritten_or_reexecuted(self):
        post=mock.Mock(return_value=complete());jobs=self.jobs()[:1]
        with tempfile.TemporaryDirectory(prefix="r5-bench-") as tmp:
            b.execute_blocks(jobs,tmp,time.monotonic()+5,post=post)
            with self.assertRaises(FileExistsError):b.execute_blocks(jobs,tmp,time.monotonic()+5,post=post)
            self.assertEqual(post.call_count,1)


class ExportTests(unittest.TestCase):
    def test_run_exports_separate_jsonl_rows_and_preserves_original_raw(self):
        run_id="187d678c-1684-454b-a4e9-f53632f6efad"
        raw_values=['{"text":"quoted \\"word\\""}\n', 'first\nsecond\r\n"quoted"\\literal']
        rows=[{"id":f"wire{wire}-{i}","case":f"case-{i:02d}","block":"G",
               "wire":wire,"seed":i,"transportEligible":i==0,"result":complete(raw)}
              for wire in (5,6) for i,raw in enumerate(raw_values)]
        # Preserve the compiled native metadata through the actual export path.
        native=[j for j in b.compile_jobs(fixture(),junction()) if j["block"]=="H"]
        rows.extend({**{k:j[k] for k in ("id","case","block","wire","seed")},
                     "transportEligible":True,"result":complete('{"version":6}')}
                    for j in native)
        with tempfile.TemporaryDirectory(prefix="r5-export-") as tmp:
            root=Path(tmp)
            refs={}
            for name,value in (("fixture",fixture()),("binding",{"runId":run_id,"arm":"B0"})):
                data=b.encoded(value)
                (root/f"{name}.json").write_bytes(data)
                refs[name]={"path":f"{name}.json","sha256":b.sha(data)}
            plan={"schema":b.SCHEMA,"syntheticOnly":True,"runId":run_id,"arm":"B0",
                  "deadlineUtc":b.datetime.fromtimestamp(time.time()+4000,b.timezone.utc).isoformat(),
                  **refs,"junctionPlan":{"path":"synthetic-junction.json","sha256":"mock-only"}}
            plan_bytes=b.encoded(plan);plan_path=root/"plan.json";plan_path.write_bytes(plan_bytes)
            with (mock.patch.object(b.probe,"load_plan",return_value={"plan":{"runtimeBinding":{"arm":"B0"}}}),
                  mock.patch.object(b.probe,"compile_junction_requests",return_value=junction()),
                  mock.patch.object(b,"inspect_rank0",return_value={"synthetic":True}),
                  mock.patch.object(b,"json_request",return_value=b.encoded({"data":[{"id":"m"}]})),
                  mock.patch.object(b,"token_preflight",return_value=[]),
                  mock.patch.object(b,"execute_blocks",return_value=rows),
                  mock.patch.object(b.probe,"summarize_junction",return_value={"synthetic":True})):
                b.run(plan_path,b.sha(plan_bytes),root/"output")
            for wire in (5,6):
                exported=(root/"output"/f"core-v{wire}-input.jsonl").read_text(encoding="utf-8")
                lines=exported.splitlines()
                expected=[r for r in rows if r["wire"]==wire]
                self.assertEqual(len(lines),2 if wire==5 else 7)
                self.assertTrue(exported.endswith("\n"))
                decoded=[json.loads(line) for line in lines]
                self.assertEqual([row["raw"] for row in decoded],[r["result"]["content"] for r in expected])
                self.assertEqual([row["id"] for row in decoded],[r["id"] for r in expected])
                self.assertEqual([row["transportEligible"] for row in decoded],[r["transportEligible"] for r in expected])
                self.assertEqual([r["id"] for r in decoded if r["block"]=="H"],
                                 [] if wire==5 else [f"H-{i}" for i in range(5)])
                self.assertTrue(all(row["runId"]==run_id and row["arm"]=="B0" for row in decoded))


    def test_expired_or_overlong_plan_stops_before_inputs_or_requests(self):
        with tempfile.TemporaryDirectory(prefix="r5-deadline-") as tmp:
            root=Path(tmp)
            for i,remaining in enumerate((-1,6000)):
                plan={"schema":b.SCHEMA,"syntheticOnly":True,
                      "runId":"7e5e9294-fcbe-4f42-9dc5-5d0642a61c4a","arm":"B0",
                      "deadlineUtc":b.datetime.fromtimestamp(time.time()+remaining,b.timezone.utc).isoformat()}
                raw=b.encoded(plan);path=root/f"plan-{i}.json";path.write_bytes(raw)
                with mock.patch.object(b,"json_request") as request,mock.patch.object(b,"execute_blocks") as execute:
                    with self.assertRaisesRegex(ValueError,"ARM_REMAINING_WINDOW"):
                        b.run(path,b.sha(raw),root/f"output-{i}")
                    request.assert_not_called();execute.assert_not_called()
                self.assertFalse((root/f"output-{i}").exists())

if __name__=="__main__":unittest.main(verbosity=2)
