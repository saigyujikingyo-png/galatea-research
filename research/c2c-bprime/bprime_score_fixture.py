"""Synthetic end-to-end regression. Requires the frozen operator, upstream source and receiver tokenizer."""
import csv
import hashlib
import json
from pathlib import Path

import bprime_score as cli


def sig(text):
    return hashlib.sha256(text.encode()).hexdigest()


def put(path, value):
    from provenance import canonical
    path.write_bytes(canonical(value) + b"\n")


def lines(path, rows):
    from provenance import canonical
    path.write_bytes(b"".join(canonical(r) + b"\n" for r in rows))


def stamped(path):
    return cli.reference(path, cli.sha(path))


class Study:
    """One entirely synthetic Redux-shaped panel. No dataset row or model answer is read."""
    def __init__(self, root, args):
        self.package, self.operator = cli.load_operator(args.operator, args.upstream)
        from ab_results import member_row
        from assess import evaluate_ab, select_a1
        from bprime_score_fits import PREFIX_SOURCES
        from provenance import canonical, token_sha, UPSTREAM
        from redux import subject_files
        from rosetta.utils.evaluate import extract_answer_from_content
        from tokenizers import Tokenizer
        self.root = root
        self.upstream = args.upstream
        self.tokenizer_path = args.tokenizer
        self.tok = Tokenizer.from_file(str(self.tokenizer_path))
        self.header = self.tok.encode("<|im_start|>user\n", add_special_tokens=False).ids
        self.extract = extract_answer_from_content
        self.member_row = member_row
        self.producer = args.producer
        if self.producer is None:
            self.producer = root/"synthetic_producer"
            self.producer.mkdir()
            for f in PREFIX_SOURCES:
                (self.producer/f).write_text("# synthetic source identity\n", encoding="utf-8")
        self.seeds = {}
        panel_dir = root/"panel"
        panel_dir.mkdir()
        self.panel, self.ids = [], {}
        for i in range(13):
            pair = "fixture/" + str(i)
            self.ids[pair] = [self.header + [70+i, 80], self.header + [90+i, 80] + ([105] if i == 12 else [])]
            values = self.ids[pair]
            self.panel.append({"pair":pair,"subject":"fixture","index":i,"question":"synthetic"+str(i),
                "choices":["one","two","three","four"],"targets":["A","D"],"k":1,
                "receiver_tokens":list(map(len, values)),"receiver_token_sha256":[token_sha(seq) for seq in values],
                "instruction_sha256":[token_sha(seq[:-1]) for seq in values],"choices_positionwise_equal_length":True,"positional":False})
        put(panel_dir/"panel.json", self.panel)
        put(panel_dir/"shifts.json", {"fixture":[1]*13})
        registry = json.loads((self.operator/"research/c2c-control/assets.json").read_bytes())
        self.assets = {role:{k:registry[key][k] for k in ("repo","revision","files")}
                       for role,key in (("receiver","rx"),("sender","tx4"))}
        self.plan = {"schema":"galatea.c2c.ab-panel.v1","upstream_commit":UPSTREAM,"subject_file_sha256":subject_files(),
                     "panel_sha256":cli.sha(panel_dir/"panel.json"),"shifts_sha256":cli.sha(panel_dir/"shifts.json"),
                     "N0":13,"N_eq":12,"revision":"synthetic","receiver":self.assets["receiver"]}
        put(panel_dir/"plan.json",self.plan)
        self.plan_sha = cli.sha(panel_dir/"plan.json")
        self.alpha, self.a0 = sig("alpha"), sig("a0")
        files = {"synthetic.pt":sig("synthetic signed A1 model")}
        self.selected_fit = hashlib.sha256(canonical(files)).hexdigest()
        refs = []
        for side, stage, seed in (("base","A0",None),("fused","A1",42)):
            folder = root/("A1-" + side)
            folder.mkdir()
            with (folder/"member0-cot.csv").open("w",encoding="utf-8",newline="") as stream:
                writer = csv.DictWriter(stream,fieldnames=["subject","question_id","cot_output"])
                writer.writeheader()
                for q in self.panel:
                    writer.writerow({"subject":q["subject"],"question_id":q["index"],"cot_output":"A" if side == "fused" else "C"})
            csv_sha = cli.sha(folder/"member0-cot.csv")
            calls = {"schema":"galatea.c2c.ab.calls.v1","stage":stage,"arm":stage,"seed":seed,"condition":side,
                     "models":{"fusion":{"sha256":self.selected_fit,"files":files} if side=="fused" else None},
                     "sender_scope":"full_prompt","panel_sha256":self.plan_sha,"alpha":{"pip_freeze_sha256":self.alpha},
                     "a0_sha256":self.a0,"original_csv_sha256":csv_sha}
            put(folder/"calls.json",calls)
            ch = cli.sha(folder/"calls.json")
            rows = []
            for q in self.panel:
                for m in (0,1):
                    for c in (["base"] if side=="base" else ["matched","swapped"]):
                        if q["index"]==12 and c=="swapped":
                            continue
                        sender = None if c=="base" else m if c=="matched" else 1-m
                        text = q["targets"][m] if c=="matched" else "C"
                        original = m==0 and c!="swapped"
                        source = {"kind":"original_upstream_csv","sha256":csv_sha} if original else self.native(q,sender,text)
                        row = member_row(q,m,c,text,self.extract,stage=stage,seed=seed,arm=stage,sender=sender,source=source)
                        rows.append(dict(row,calls_sha256=ch))
            lines(folder/"rows.jsonl",rows)
            put(folder/"complete.json",{"rows":len(rows),"native_generate":len(rows)-13,"reused_official":13,
                                       "calls_sha256":ch,"rows_sha256":cli.sha(folder/"rows.jsonl")})
            refs.append((folder/"complete.json",cli.sha(folder/"complete.json")))
        a1_score = evaluate_ab(panel_dir,self.plan_sha,"A1",42,"A1",refs,self.tokenizer_path)
        put(root/"a1-score.json",a1_score)
        put(root/"selection.json",select_a1([stamped(root/"a1-score.json")]))
        self.selection = stamped(root/"selection.json")

    def native(self,q,sender,text):
        return {"kind":"actual_generate","generated_token_ids":self.tok.encode(text,add_special_tokens=False).ids,
                "actual_sender_tokens":0 if sender is None else q["receiver_tokens"][sender],
                "actual_sender_token_sha256":None if sender is None else q["receiver_token_sha256"][sender]}

    def arm(self,seed,prefix):
        import torch
        from bprime_score_fits import B1_WEIGHTS, PREFIX_WEIGHTS, frozen_sources
        from provenance import canonical, token_sha
        stage,arm = ("Bprime","prefix16") if prefix else ("B","B1")
        train = self.root/(arm+"-training-"+str(seed))
        out = self.root/(arm+"-eval-"+str(seed))
        train.mkdir()
        out.mkdir()
        src = frozen_sources(self.package,self.producer,prefix)
        ident = {"stage":stage,"arm":arm,"seed":seed,"timing_only":False,"a1_selected_seed":42,"a1_fit_sha256":self.selected_fit,
                 "a1_selection_sha256":self.selection["sha256"],"alpha_sha256":self.alpha,"a0_sha256":self.a0,
                 "a1_fit_receipt_sha256":sig("train A1"),"a1_split_file_sha256":sig("split"),
                 "filtered_to_parquet_sha256":sig("mapping"),"parquet_sha256":sig("parquet"),
                 "source_sha256":hashlib.sha256(canonical(src)).hexdigest(),
                 "train_indices_sha256":token_sha(list(range(129))),"held_indices_sha256":token_sha([129]),
                 "epochs":1,"each_epoch_N":129,"steps":2,"final_batch_each_epoch":1,"signed_nominal_steps":116,
                 "microbatch":1,"receiver_width":16,"sender_width":16}
        # Small tensors exercise the same physical PyTorch serialization and parameter accounting.
        names = PREFIX_WEIGHTS if prefix else B1_WEIGHTS
        w = 768 if prefix else 256
        shapes = {"alpha":(), "q.weight":(w,16), "k.weight":(w,16), "v.weight":(w,16), "o.weight":(16,w), "queries":(16,16)}
        state = {k:torch.ones(shapes[k.split(".",1 if prefix else 2)[-1]],dtype=torch.bfloat16) for k in names}
        if prefix:
            ident.update(prefix_slots=16,prefix_width=w,trainable_params=sum(t.numel() for t in state.values()),
                         b1_trainable_params=3*(4*16*256+1),operator_sha256=cli.PACKAGE_SHA,run_id=train.name)
        else:
            ident["sites"] = [9,14,19]
            for n in ("stats_count","slot_rms","slot_mean"):
                state[n]=torch.zeros(1)
        shared = {"stage":stage,"arm":arm,"seed":seed,"timing_only":False,"sources":src,"assets":self.assets,
                  "schema":"galatea.c2c.bprime-calls.v1" if prefix else "galatea.c2c.proxy-calls.v1",
                  "alpha":{"pip_freeze_sha256":self.alpha},"a0_sha256":self.a0}
        if prefix:
            shared["operator_sha256"] = cli.PACKAGE_SHA
        trace = []
        order=torch.randperm(129,generator=torch.Generator().manual_seed(seed)).tolist()
        for step, ids in enumerate((order[:128],order[128:]),1):
            updates = {k:{"grad_norm":float(step>1 or k.endswith("alpha")),"changed_bf16":int(step>1 or k.endswith("alpha"))} for k in names}
            tr = {"step":step,"source_ids":ids,"seconds":0.01,"parameter_updates":updates,"micros_preclip_grad_norm":[1.] * len(ids)}
            if prefix:
                n=len(ids)
                tr["observations"]=[{"train_index":i,"write_nonzero":int(step>1),"write_norm":float(step>1),
                                     "virtual_tokens":16,"logical_prompt_sha256":sig(str(i))} for i in ids]
                tr["training_budget"]={"instruction_tokens":n*4,"logical_tokens":n*5,"supervised_tokens":n,"virtual_tokens":16*n,
                                       "physical_nonpadding_tokens":21*n,"physical_padded_tokens":21*n,"examples":n,
                                       "forward_seconds":0.003,"backward_seconds":0.004}
            trace.append(tr)
        lines(train/"training.jsonl",trace)
        torch.save({"identity":ident,"state":state},train/"bridge.pt")
        proof = {"schema":"galatea.c2c.proxy-fit.v1","identity":ident,"fit_sha256":cli.sha(train/"bridge.pt"),"training_sha256":cli.sha(train/"training.jsonl")}
        put(train/"fit.json",proof)
        template = json.loads((self.tokenizer_path.parent/"tokenizer_config.json").read_bytes())["chat_template"]
        models = {"sources":{v["repo"]:v for v in self.assets.values()},"effective_receiver_template_sha256":sig(template),
                  "calls":[{"repo":v["repo"],"loader":l} for v in self.assets.values() for l in ("AutoTokenizer","AutoModelForCausalLM")]}
        put(train/"calls.json",dict(shared,run_id=train.name,fit=ident,action="fit",model_loads=models))
        conditions = ["base","matched","swapped"]+(["neutral"] if prefix else [])
        calls = dict(shared, action="eval", model_loads=models, run_id=out.name, panel_sha256=self.plan_sha,
                     input_revision=self.plan["revision"],mapping_sha256=self.plan["shifts_sha256"],
                     N0=13,N_eq=12, fit=proof,fit_sha256=proof["fit_sha256"], conditions=conditions,sender_scope="full_prompt")
        put(out/"calls.json",calls)
        ch=cli.sha(out/"calls.json")
        rows=[]
        counts={c:0 for c in conditions}
        for q in self.panel:
            for m,ids in enumerate(self.ids[q["pair"]]):
                for c in conditions:
                    if c=="swapped" and q["index"]==12:
                        continue
                    s = m if c=="matched" else 1-m if c=="swapped" else None
                    correct = c=="matched" or c=="swapped" and (not prefix or seed==44)
                    text=q["targets"][m] if correct else "C"
                    native=self.native(q,s,text)
                    row=self.member_row(q,m,c,text,self.extract,stage=stage,arm=arm,seed=seed,sender=s,source=native)
                    row.update(generated_token_ids=native["generated_token_ids"],finish="other",actual_sender_token_sha256=native["actual_sender_token_sha256"],
                               sender_tokens=native["actual_sender_tokens"],calls_sha256=ch,fit_sha256=None if c=="base" else proof["fit_sha256"],receiver_physical_ids=ids)
                    row["source"]["finish"]="other"
                    if prefix:
                        row["source"]["sender_slots_bf16_sha256"]=None if s is None else sig("slots"+q["pair"]+str(s))
                        row["source"]["sender_slots_shape"]=None if s is None else [8,16]
                        row["generation_seconds"]=0.02 if c=="base" else 0.04
                        v=0 if c=="base" else 16
                        b=sig(q["pair"]+str(s)) if s is not None else hashlib.sha256(bytes(16*16*2)).hexdigest() if v else None
                        row["prefix_layout"]={"insert_at":len(self.header),"virtual_tokens":v,"physical_prefill_tokens":len(ids)+v,
                            "cache_positions":list(range(len(ids)+v)),"decode_cache_positions":[],"consumed_prefixes":int(bool(v)),
                            "prefix_bf16_sha256":b,"prefix_nonzero":int(s is not None),"decode_input_ids":[],
                            "decoder_input_ids_sha256":token_sha(ids)}
                    rows.append(row)
                    counts[c]+=1
        lines(out/"rows.jsonl",rows)
        put(out/"complete.json",dict(shared, complete=True, rows=len(rows),condition_counts=counts,
                                     rows_sha256=cli.sha(out/"rows.jsonl"),calls_sha256=ch,fit_sha256=proof["fit_sha256"]))
        return stamped(out/"complete.json"),train

    def seed_cli(self,seed,name,**changes):
        if seed not in self.seeds:
            b1, b1_fit = self.arm(seed,False)
            prefix, prefix_fit = self.arm(seed,True)
            self.seeds[seed] = dict(b1=b1,prefix=prefix,b1_fit=b1_fit,prefix_fit=prefix_fit)
        dirs = dict(self.seeds[seed],**changes)
        out=self.root/(name+".json")
        args=["seed","--seed",str(seed),"--a1",self.selection["path"],self.selection["sha256"]]
        for key in ("b1","prefix"):
            args+=["--"+key,*dirs[key].values(),"--"+key+"-fit",str(dirs[key+"_fit"])]
        cli.main(args+["--operator",str(self.operator),"--upstream",str(self.upstream),"--producer",str(self.producer),"--out",str(out)])
        return out
