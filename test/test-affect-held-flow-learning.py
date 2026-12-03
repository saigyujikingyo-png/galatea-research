"""Portable H8/H16 CPU author mechanisms; one training attempt, hard cap SIX steps."""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research/affect-held-flow-learning-1/experiment.py"
_spec = importlib.util.spec_from_file_location("held_learning_test", SOURCE)
e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e)
torch, d = e.torch, e.data
TEST_ROOT = None
UPDATE_BUDGET = None


class Case(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix=self._testMethodName+"-", dir=TEST_ROOT))
        (self.directory / "temp").mkdir()
        e.write_json(self.directory / "INDEX.json", {"test": self.id(), "scope": "AUTHOR_SYNTHETIC_H8_H16_CPU_ONLY",
                     "sourceSha256": e.source_hashes(), "formalSealed": "NOT_RUN"})


class Mechanisms(Case):
    def test_data_geometry_new_world_common_truth_noise_masks_and_targets(self):
        self.assertEqual((d.SEED, d.FAMILY_ORIGIN), (2026110601, 6000))
        self.assertEqual(d.TRAIN_FAMILIES, tuple(range(6000, 6024)))
        self.assertEqual(d.DEV_FAMILIES, tuple(range(6024, 6036)))
        self.assertEqual((d._old.SEED, d._old.TRAIN_FAMILIES[0]), (2026110531, 4000))
        rng = random.Random(2026110601+1009*6000)
        self.assertEqual(d.family_parameters(6000), tuple(rng.uniform(a, b) for a, b in ((4,12),(90,300),(30,90),(10,30))))
        self.assertEqual(d.seed_hash("observation", 6000, 0, 0), hashlib.sha256(b"AFF-HELD-FLOW-LEARNING-1|2026110601|observation|6000|0|0").hexdigest())
        length64, ages_differ = 0, 0
        for split, size in (("train",96),("dev",48)):
            aa, bb = d.dataset(split,"A"), d.dataset(split,"B")
            self.assertEqual((len(aa),len(bb)), (size,size))
            for a,b in zip(aa,bb):
                self.assertEqual((a["family"],a["replicate"]),(b["family"],b["replicate"]))
                self.assertEqual(a["quietTargets"],b["quietTargets"])
                self.assertEqual(a["quietIndices"],[31,63,95])
                for row in (a,b):
                    times=row["timesSeconds"]
                    self.assertEqual(times,sorted(set(times)));self.assertEqual(len(times),96)
                    self.assertEqual(times[:8],list(d.PREFIX));self.assertEqual((times[0],times[-1]),(0,1439))
                    self.assertEqual([times[i] for i in row["quietIndices"]],list(d.ANCHORS))
                metadata=b["cadenceSampling"];start,length=metadata["burstStart"],metadata["burstLength"]
                self.assertTrue(set(range(start,start+length))<=set(b["timesSeconds"]))
                self.assertGreaterEqual(start,120);self.assertLessEqual(start+length-1,1439)
                self.assertLessEqual(metadata["mandatoryCount"],8+3+length);length64+=length==64
                lookup={t:i for i,t in enumerate(a["timesSeconds"])}
                for j,t in enumerate(b["timesSeconds"]):
                    if t not in lookup:continue
                    i=lookup[t]
                    for field in ("physicalStates","physicalControls","targets","eventNoiseSeedSha256"):
                        self.assertEqual(a[field][i],b[field][j])
                    for field in ("values","mask"):self.assertEqual(a["events"][i][field],b["events"][j][field])
                    ages_differ+=a["events"][i]["ageMs"]!=b["events"][j]["ageMs"]
                state,previous=(.2,.2,.2,.2),0
                for i,(t,event) in enumerate(zip(a["timesSeconds"],a["events"])):
                    expected=[True]*16;rep=a["replicate"]
                    if i>=8:
                        expected[0]=expected[1]=rep==0 or (rep in (2,3) and (i//16)%2==0)
                        if i%24 in (14,15,16):
                            for slot in d.BRIDGE_SLOTS:expected[slot]=False
                    self.assertEqual(event["mask"],expected)
                    state=d._old.evolve(state,d.family_parameters(a["family"]),previous,t,lambda s:d.control_at(a["family"],s));previous=t
                    self.assertLessEqual(max(abs(x-y) for x,y in zip(state,a["physicalStates"][i])),1e-12)
                for q,index in enumerate(b["quietIndices"]):
                    s,c=b["physicalStates"][index],b["physicalControls"][index]
                    self.assertEqual(b["targets"][index],d.feature_means(d.advance(s,c,d.family_parameters(b["family"]),15),c))
                    for h,target in zip(d.HORIZONS,b["quietTargets"][q]):
                        self.assertEqual(target,d.feature_means(d.advance(s,c,d.family_parameters(b["family"]),h+15),c))
            for rows in (aa,bb):
                for i in range(0,len(rows),4):
                    self.assertEqual(rows[i+2]["timesSeconds"],rows[i+3]["timesSeconds"])
                    self.assertEqual(rows[i+2]["targets"],rows[i+3]["targets"])
                    self.assertEqual([v["mask"] for v in rows[i+2]["events"]],[v["mask"] for v in rows[i+3]["events"]])
                    self.assertNotEqual(rows[i+2]["events"],rows[i+3]["events"])
        self.assertGreater(length64,0);self.assertGreater(ages_differ,0)
        for a in range(6):
            self.assertEqual({d.cadence_times(6000+a+6*k,0,"B")[1]["burstLength"] for k in range(4)},set(d.BURST_LENGTHS))
        with self.assertRaises(ValueError):d.dataset("sealed")
        e.write_json(self.directory/"data.json",{"pass":True,"L64Rows":length64,"ageDifferences":ages_differ,"actualOptimizerUpdates":0})

    def test_probe_noise_plan_and_all_seventy_two_frozen_orders(self):
        rows=e.all_rows();means,noise=rows["probabilityMean"],rows["bernoulli"]
        self.assertEqual((len(means),len(noise)),(24,192))
        self.assertEqual((len(means[0]["events"]),means[0]["quietIndices"]),(191,[31,63,190]))
        self.assertEqual(rows["history"][0]["quietIndices"],[31,34])
        for i,row in enumerate(noise):
            base=means[i//8]
            self.assertEqual((row["replicate"],row["noiseReplica"]),(base["replicate"],i%8))
            for key in ("targets","quietTargets","timesSeconds","physicalStates","physicalControls","tauSeconds"):
                self.assertEqual(row[key],base[key])
            for event,mean in zip(row["events"],base["events"]):
                for key in ("mask","ageMs","elapsedMs","reset"):self.assertEqual(event[key],mean[key])
                for slot in range(16):
                    if slot in d.BINARY:self.assertIn(event["values"][slot],(0.,1.))
                    else:self.assertEqual(event["values"][slot],mean["values"][slot])
        self.assertEqual(len({r["noiseSeedSha256"] for r in noise}),192)
        frozen=e.plan("cpu")
        self.assertEqual(frozen["parameterCounts"],{"F":3*600**2+68*600+16,"O":3*576**2+217*576+784,"E":3*576**2+217*576+16})
        self.assertEqual((frozen["epochs"],frozen["updatesPerArm"],frozen["totalUpdates"]),(72,432,1296))
        self.assertEqual((frozen["eventExposuresPerArm"],frozen["supervisedEventExposuresPerArm"]),(663552,608256))
        self.assertEqual(frozen["maxSeconds"],900);self.assertEqual(frozen["maxGpuAllocatorBytes"],2*1024**3)
        self.assertNotIn("learnedDir",frozen);self.assertEqual(frozen["selectionInput"],"dev-A")
        pins=e.freeze_inputs(self.directory,rows)
        manifest=e.read_json(self.directory/"input-manifest.json")
        self.assertEqual(manifest["beforeOptimizerUpdates"],0);self.assertTrue(all(manifest["coverage"].values()))
        for name,info in pins.items():self.assertEqual(e.file_digest(self.directory/(name+".jsonl")),info["sha256"])
        shuffle=e.read_json(self.directory/"shuffles.json")
        self.assertEqual(len(shuffle["epochs"]),72)
        for epoch,row in enumerate(shuffle["epochs"],1):
            expected=torch.randperm(96,generator=torch.Generator().manual_seed(d.SEED+epoch)).tolist()
            self.assertEqual(row["order"],expected);self.assertEqual(row["sha256"],e.digest(e.canonical(expected)))

    def test_native_initialization_rng_and_optimizer_parameter_groups(self):
        for hidden in (8,16):
            before=torch.get_rng_state().clone()
            evidence=e.initialization_evidence({a:hidden for a in e.ARMS})
            self.assertTrue(torch.equal(before,torch.get_rng_state()));self.assertTrue(evidence["pass"])
            self.assertEqual(evidence["parameterCounts"],{"F":3*hidden**2+68*hidden+16,"O":3*hidden**2+217*hidden+784,"E":3*hidden**2+217*hidden+16})
            for arm in e.ARMS:
                model=e.fresh_model(arm,hidden);another=e.fresh_model(arm,hidden)
                self.assertTrue(all(torch.equal(v,e.snapshot(another)[k]) for k,v in e.snapshot(model).items()))
                optimizer=e.optimizer_for(model,arm,e.plan("cpu"))
                rate={id(p):group["lr"] for group in optimizer.param_groups for p in group["params"]}
                self.assertEqual(len(rate),len(list(model.parameters())))
                special="rate.bias" if arm=="F" else "log_tau_offset"
                for name,p in model.named_parameters():self.assertEqual(rate[id(p)],.005 if name==special else 1e-4)
                self.assertEqual(optimizer.state,{})
                if arm=="F":
                    base=torch.tensor([20.,300.,1800.])[torch.arange(hidden)*3//hidden]
                    self.assertLessEqual(float((torch.tensor(evidence["FInitialTauSeconds"])-base).abs().max()),.001)
        self.assertFalse(torch.cuda.is_initialized())

    def test_heterogeneous_full_state_capture_and_serial_gradients(self):
        rows=[d.trajectory(6000,0,"B"),d.trajectory(6018,1,"B")]
        self.assertNotEqual(rows[0]["quietIndices"],rows[1]["quietIndices"])
        rows[1]["events"][20]["reset"]=True
        batch=e.pack(rows,torch.device("cpu"));errors={}
        for arm in e.ARMS:
            model=e.fresh_model(arm,8);serial=copy.deepcopy(model)
            counter=dict(eventCalls=0,eventRows=0,quietCalls=0,quietRows=0)
            p,q=e.forward(model,batch,counter)
            self.assertEqual(counter,dict(eventCalls=96,eventRows=192,quietCalls=15,quietRows=30))
            ps,qs=[],[]
            for r,row in enumerate(rows):
                state=serial.initial(1);events=[];quiet=[]
                for i in range(96):
                    state=state.reset(batch["reset"][r:r+1,i])
                    value,state=serial.step(batch["x"][r:r+1,i],state,batch["dt"][r:r+1,i]);events.append(e.normalized(value))
                    if i in row["quietIndices"]:
                        branches=[]
                        for seconds in d.HORIZONS:
                            value,_=serial.step(torch.zeros((1,48)),state.clone(),torch.tensor([seconds*1000.]),event=False)
                            branches.append(e.normalized(value))
                        quiet.append(torch.stack(branches,1))
                ps.append(torch.stack(events,1));qs.append(torch.stack(quiet,1))
            sp,sq=torch.cat(ps),torch.cat(qs)
            self.assertLessEqual(float((p-sp).detach().abs().max()),2e-6);self.assertLessEqual(float((q-sq).detach().abs().max()),2e-6)
            e.level_loss(p,q,batch)["level"].backward();e.level_loss(sp,sq,batch)["level"].backward()
            error=max(float((a.grad-b.grad).abs().max()) for a,b in zip(model.parameters(),serial.parameters()))
            self.assertLessEqual(error,2e-6);errors[arm]=error
            _,anchors=e.event_forward(model,batch)
            for state in anchors:
                for name,value in zip(state._fields,state):
                    self.assertEqual(value.shape,(2,) if name=="initialized" else (2,16) if name=="s" else (2,8))
                clone=state.clone();old=state.h.detach().clone()
                with torch.no_grad():clone.h.add_(1)
                self.assertTrue(torch.equal(old,state.h))
                reset=state.reset(torch.tensor([True,False]))
                self.assertTrue(torch.equal(reset.h[1],state.h[1]));self.assertTrue(bool((reset.h[0]==0).all()))
                if arm=="F":self.assertEqual(reset.initialized.tolist(),[False,True])
        altered=copy.deepcopy(rows)
        for row in altered:row.update(physicalStates=[[99]*4]*96,physicalControls=[[99]*3]*96,targets=[[.9]*16]*96)
        self.assertTrue(torch.equal(batch["x"],e.pack(altered,torch.device("cpu"))["x"]))
        e.write_json(self.directory/"serial-gradient.json",{"pass":True,"maxErrorByArm":errors,"actualOptimizerUpdates":0})

    def test_flow_forecast_quiet_no_jump_and_zero_update_checkpoint(self):
        row=d.trajectory(6000,0,"B");batch=e.pack([row],torch.device("cpu"))
        model=e.fresh_model("F",8);zero=torch.zeros((1,48));dt=torch.zeros(1)
        p,missing=model.step(zero,model.initial(1),dt)
        self.assertFalse(bool(missing.initialized[0]))
        # Confidence only is present, then a changed event at dt0 may alter the forecast but not h.
        x=zero.clone();x[0,6]=.4;x[0,22]=1
        p,state=model.step(x,missing,dt);self.assertTrue(bool(state.initialized[0]))
        changed=x.clone();changed[0,6]=.9
        new,after=model.step(changed,state,dt)
        self.assertTrue(torch.equal(state.h,after.h));self.assertFalse(torch.equal(p,new))
        manual=after.h+(after.mu-after.h)*(-torch.expm1(-15000/after.tau))
        self.assertLessEqual(float((e.normalized(new)-torch.sigmoid(model.head(manual))).detach().abs().max()),2e-6)
        for arm in e.ARMS:
            native=e.fresh_model(arm,8)
            insertion=e.quiet_insertion(native,batch,dict(eventCalls=0,eventRows=0,quietCalls=0,quietRows=0))
            self.assertTrue(insertion["pass"])
            self.assertEqual(set(insertion["maxErrorByStatePart"]),{"h","mu","tau"} if arm=="F" else {"h","mu","s"} if arm=="O" else {"h","mu"})
            self.assertEqual(insertion["booleanStateExact"],{"initialized":True} if arm=="F" else {})
            directory=self.directory/arm
            manifest=e.export_model(directory,native,e.snapshot(native))
            checkpoint=e.save_checkpoint(directory,native,e.optimizer_for(native,arm,e.plan("cpu")),0,"0"*64)
            e.write_checkpoint(directory,checkpoint,manifest["weightsSha256"])
            saved=e.read_json(directory/"checkpoint.json")
            self.assertEqual(saved["checkpointSha256"],e.file_digest(directory/"checkpoint.f32le"))
            self.assertTrue(saved["cpuRngHex"]);self.assertFalse(saved["restorable"])
            self.assertFalse(any(r["name"].startswith("adam/") for r in saved["tensors"]))
            self.assertFalse(e.prior.checkpoint_binding(directory,manifest["weightsSha256"],"0"*64,0,1))
            loaded,_=e.load_model(directory,manifest["weightsSha256"])
            self.assertLessEqual(max(float((a-b).abs().max()) for a,b in zip(e.rollout(native,batch),e.rollout(loaded,batch))),2e-6)

    def test_mutating_quiet_branches_cannot_change_main_or_other_horizons(self):
        state_type=type(e.fresh_model("F",8).initial(1))
        class Mutating:
            def initial(self,n):
                return state_type(torch.zeros((n,16)),torch.zeros((n,16)),torch.zeros((n,16)),torch.zeros(n,dtype=torch.bool))
            def step(self,x,state,dt,*,event=True):
                if event:
                    state.h.add_(1);state.mu.add_(2);state.tau.add_(3);state.initialized.fill_(True)
                else:
                    state.h.add_(dt[:,None]/1000);state.mu.add_(dt[:,None]/500);state.tau.add_(3*dt[:,None]/1000)
                    state.initialized.fill_(False)
                return state.h+state.mu+state.tau,state
        rows=[d.trajectory(6000,0,"B"),d.trajectory(6018,1,"B")]
        p,q=e.forward(Mutating(),e.pack(rows,torch.device("cpu")))
        self.assertEqual(p[:,-1,0].tolist(),[576.,576.])
        for r,row in enumerate(rows):
            self.assertEqual(q[r,:,:,0].tolist(),[[6*(i+1)+6*h for h in d.HORIZONS] for i in row["quietIndices"]])

    def test_eight_per_metric_gates_primary_nulls_and_diagnostic_coverage(self):
        means=d.response_rows();noise=d.bernoulli_response_rows()
        original=e.response_records(torch.tensor([r["targets"] for r in means]),means)
        bern=e.response_records(torch.tensor([r["targets"] for r in noise]),noise,True)
        metrics={a:{"probabilityMean":copy.deepcopy(original),"bernoulli":copy.deepcopy(bern),"dev":{c:{
            "objective":{"level":.8 if a=="F" else 1. if a=="E" else 2.,"event":.8 if a=="F" else 2. if a=="E" else 1.,
                         "quiet":.8 if a=="F" else 1. if a=="E" else 2.},"raw7NoiseTwinMse":.8 if a=="F" else 2. if a=="E" else 1.,
            "eventScalarCount":67584,"quietScalarCount":11520,"raw7NoiseTwinScalarCount":7392} for c in ("A","B")}} for a in e.ARMS}
        good=e.quality_decision(metrics)
        self.assertTrue(good["qualityPass"]);self.assertEqual(len(good["numericGates"]),8)
        for cadence in ("A","B"):
            for name in ("level","quiet","event","raw7NoiseTwinMse"):
                changed=copy.deepcopy(metrics)
                target=changed["F"]["dev"][cadence]
                if name=="raw7NoiseTwinMse":target[name]=1.1
                else:target["objective"][name]=1.1
                self.assertFalse(e.quality_decision(changed)["numericGates"][cadence+"_"+name])
        changed=copy.deepcopy(metrics);record=changed["F"]["bernoulli"][0]
        record.update(t50SampleBracket=None,t50Seconds=None,latencyUpperBoundSeconds=None,absoluteBracketDistance=None)
        self.assertTrue(e.quality_decision(changed)["qualityPass"])
        group=e.noise_dispersion(changed["F"]["bernoulli"])[0]
        self.assertEqual(group["missingCrossingCount"],1)
        self.assertIsNone(group["statistics"]["absoluteBracketDistance"]["mean"])
        changed=copy.deepcopy(metrics);changed["F"]["probabilityMean"][0]["t50SampleBracket"]=None
        self.assertFalse(e.quality_decision(changed)["FOriginalResponsePass"])
        for version in ("probabilityMean","bernoulli"):
            changed=copy.deepcopy(metrics);changed["F"][version].pop()
            self.assertFalse(e.quality_decision(changed)["coverageGates"]["F_"+version])
            changed=copy.deepcopy(metrics);changed["O"][version][-1]=copy.deepcopy(changed["O"][version][0])
            self.assertFalse(e.quality_decision(changed)["coverageGates"]["O_"+version])
            changed=copy.deepcopy(metrics);changed["E"][version][0]["amplitudeRatio"]=float("inf")
            decision=e.quality_decision(changed);self.assertFalse(decision["qualityPass"]);e.canonical(e.json_safe(decision))
        early={"t50SampleBracket":{"lowerSeconds":0,"upperSeconds":1},"oracleT50SampleBracket":{"lowerSeconds":10,"upperSeconds":11}}
        self.assertEqual(e.absolute_crossing_distance(early),9)
        self.assertTrue(e.prior.response_bounds(dict(early,scale="slow",amplitudeRatio=1.,latencyUpperBoundSeconds=-9))["pass"])
        e.write_json(self.directory/"quality-gates.json",{"pass":True,"eightNumericGates":good["numericGates"],"earlyDistanceDiagnostic":9})

    def test_complete_zero_update_three_arm_evaluation_layout(self):
        rows=e.all_rows();e.freeze_inputs(self.directory,rows)
        models={a:e.fresh_model(a,8) for a in e.ARMS}
        metrics,insertion=e.evaluate(self.directory,models,rows,torch.device("cpu"),time.monotonic()+180)
        for arm in e.ARMS:
            self.assertEqual((len(metrics[arm]["probabilityMean"]),len(metrics[arm]["bernoulli"])),(48,384))
            self.assertTrue(metrics[arm]["bernoulliCoverage"]["pass"])
            self.assertEqual(len(metrics[arm]["bernoulliDispersion"]),48)
            self.assertTrue(all(g["count"]==8 for g in metrics[arm]["bernoulliDispersion"]))
            for cadence in ("A","B"):
                m=metrics[arm]["dev"][cadence]
                self.assertEqual((m["eventScalarCount"],m["quietScalarCount"],m["raw7NoiseTwinScalarCount"]),(67584,11520,7392))
                self.assertTrue(insertion[arm][cadence]["pass"])
                self.assertIn("same-mask",m["raw16Normalized"]["adjacent"])
            self.assertTrue(metrics[arm]["history"])
        counts=e.read_json(self.directory/"evaluation-counts.json")["arms"]
        for arm in e.ARMS:self.assertEqual(counts[arm]["bernoulli"]["eventRows"],192*191)
        decision=e.quality_decision(metrics)
        self.assertEqual(len(decision["numericGates"]),8)
        e.write_json(self.directory/"evaluation-mechanism.json",{"scope":"UNTRAINED_H8_LAYOUT_ONLY","pass":True,
            "actualOptimizerUpdates":0,"qualityDecision":decision,"rawRecordsPerArm":432})


class TinyTraining(Case):
    def test_once_only_three_arms_two_steps_and_cold_cpu(self):
        rows={"train-B":[d.trajectory(6000,0,"B"),d.trajectory(6018,1,"B")],
              "dev-A":[d.trajectory(6024,0,"A"),d.trajectory(6025,1,"A")],
              "dev-B":[d.trajectory(6024,0,"B"),d.trajectory(6025,1,"B")]}
        e.freeze_inputs(self.directory,rows,epochs=2,tiny=True)
        frozen={**e.plan("cpu"),"hiddenSizes":{a:8 for a in e.ARMS},"parameterCounts":{"F":752,"O":2712,"E":1944},
            "epochs":2,"selectionEpochs":[1,2],"batchSize":2,"updatesPerArm":2,"totalUpdates":6,
            "eventExposuresPerArm":384,"supervisedEventExposuresPerArm":352,"scope":"AUTHOR_TINY_ONLY"}
        e.write_json(self.directory/"tiny-plan.json",frozen)
        train,dev=e.pack(rows["train-B"],torch.device("cpu")),e.pack(rows["dev-A"],torch.device("cpu"))
        reports={}
        with contextlib.redirect_stdout(io.StringIO()):
            for arm in e.ARMS:
                info,model=e.train_arm(self.directory,frozen,torch.device("cpu"),arm,train,dev,time.monotonic()+60,UPDATE_BUDGET)
                reports[arm]=info
                e.write_json(self.directory/arm/"golden.json",e.golden(model,info["weightsSha256"],rows["dev-A"][0]))
        e.write_json(self.directory/"tiny-training-evidence.json",{"arms":reports,"optimizerBudget":UPDATE_BUDGET,"qualityStatus":"NOT_EVALUATED_TINY_ONLY"})
        self.assertEqual(UPDATE_BUDGET,{"cap":6,"completed":6,"attempted":6,"inflight":None})
        self.assertEqual(sum(v["updates"] for v in reports.values()),6)
        orders=[[r["shuffleSha256"] for r in reports[a]["trainingCurve"]] for a in e.ARMS]
        self.assertEqual(orders[0],orders[1]);self.assertEqual(orders[0],orders[2])
        for arm,info in reports.items():
            self.assertEqual(info["parameterCount"],frozen["parameterCounts"][arm])
            for key in ("allTrainableGroupsHadGradient","updateScopeValid","parityPassed"):self.assertTrue(info[key],(arm,key))
            self.assertTrue(all(v["changedElements"]>0 for v in info["finalDelta"].values()))
        child_env={**os.environ,**{k:str(self.directory/"temp") for k in ("TEMP","TMP","TMPDIR")},"CUDA_VISIBLE_DEVICES":"-1"}
        with (self.directory/"cold-cpu.stdout.log").open("xb") as out,(self.directory/"cold-cpu.stderr.log").open("xb") as err:
            child=subprocess.run([sys.executable,"-X","utf8","-I","-B",str(Path(__file__).resolve()),"--phase","reload","--run-dir",str(self.directory)],
                env=child_env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,timeout=45,check=False)
        self.assertEqual(child.returncode,0,(self.directory/"cold-cpu.stderr.log").read_text(encoding="utf-8"))
        cold=e.read_json(self.directory/"cold-cpu-report.json")
        self.assertFalse(cold["cudaInitialized"])
        self.assertTrue(all(v["pass"] and v["maxAbs"]<=2e-6 for v in cold["arms"].values()))
        self.assertTrue(cold["wrongPlanRejected"] and cold["wrongUpdatesRejected"])


def observed_updates(root):
    completed,attempted,inflight=0,0,[]
    for path in root.rglob("*-updates.jsonl"):
        entries=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        before=[r for r in entries if r["phase"]=="BEFORE_OPTIMIZER"]
        after=[r for r in entries if r["phase"]=="AFTER_OPTIMIZER"]
        attempted+=len(before);completed+=len(after)
        if len(before)>len(after):inflight.append({"log":str(path),"unresolvedAttempts":len(before)-len(after)})
    return {"completed":completed,"attempted":attempted,"inflight":inflight}


class ResponseP2(unittest.TestCase):
    @staticmethod
    def record(scale="slow", predicted=(100.,100.), oracle=(100.,100.)):
        return {"family":d.DEV_FAMILIES[0],"direction":1,"scale":scale,"amplitudeRatio":1.,
            "integralAbsoluteError":0.,"t50SampleBracket":{"lowerSeconds":predicted[0],"upperSeconds":predicted[1]},
            "oracleT50SampleBracket":{"lowerSeconds":oracle[0],"upperSeconds":oracle[1]},
            "latencyUpperBoundSeconds":predicted[1]-oracle[0]}

    @classmethod
    def records(cls, changed=None):
        rows=[dict(cls.record(scale),family=f,direction=direction) for f in d.DEV_FAMILIES
              for direction in (1,-1) for scale in ("fast","slow")]
        if changed is not None:
            rows[0 if changed["scale"]=="fast" else 1]=changed
        return rows

    @classmethod
    def metrics(cls):
        return {arm:{"probabilityMean":cls.records(),"bernoulli":[dict(r,noiseReplica=n)
            for r in cls.records() for n in d.NOISE_REPLICAS],"dev":{c:{
                "objective":{"level":.8 if arm=="F" else 1.,"quiet":.8 if arm=="F" else 1.,"event":.8 if arm=="F" else 1.},
                "raw7NoiseTwinMse":.8 if arm=="F" else 1.,"eventScalarCount":67584,"quietScalarCount":11520,
                "raw7NoiseTwinScalarCount":7392} for c in ("A","B")}} for arm in e.ARMS}

    def test_premature_legacy_pass_requires_conservative_105_second_upper_bound(self):
        row=self.record(predicted=(0.,1.),oracle=(100.,105.))
        self.assertTrue(e.prior.response_bounds(row)["pass"])
        self.assertEqual(row["latencyUpperBoundSeconds"],-99.)
        self.assertEqual(e.absolute_crossing_distance(row),99.)
        context=e.response_context(self.records(row))
        self.assertFalse(context["pass"])
        checked=context["groups"][1]
        self.assertEqual(checked["earlyLatencyUpperBoundSeconds"],105.)
        self.assertTrue(checked["legacyOneSided"]["pass"])
        self.assertFalse(checked["earlyLatencyWithinBound"])

    def test_exact_and_exceeded_fast_slow_early_and_late_bounds(self):
        for scale,limit in (("fast",2.),("slow",15.)):
            for side in ("early","late"):
                for extra in (0.,.001):
                    with self.subTest(scale=scale,side=side,extra=extra):
                        predicted=(100-limit-extra,101-limit-extra) if side=="early" else (100.,100+limit+extra)
                        oracle=(99.,100.) if side=="early" else (100.,100.)
                        row=self.record(scale,predicted,oracle)
                        result=e.response_context(self.records(row))
                        self.assertEqual(result["pass"],extra==0.)
            row=self.record(scale);row["amplitudeRatio"]=.84
            self.assertFalse(e.response_context(self.records(row))["pass"])

    def test_wide_overlapping_interval_does_not_substitute_nearest_distance(self):
        for scale in ("fast","slow"):
            with self.subTest(scale=scale):
                row=self.record(scale,predicted=(0.,101.),oracle=(100.,105.))
                self.assertEqual(e.absolute_crossing_distance(row),0.)
                self.assertTrue(e.prior.response_bounds(row)["pass"])
                context=e.response_context(self.records(row))
                self.assertFalse(context["pass"])
                self.assertEqual(context["groups"][0 if scale=="fast" else 1]["earlyLatencyUpperBoundSeconds"],105.)

    def test_missing_invalid_negative_reversed_and_nonfinite_brackets_fail(self):
        invalid=[None,{},"invalid",{"lowerSeconds":0.},
                 {"lowerSeconds":-1.,"upperSeconds":1.},{"lowerSeconds":2.,"upperSeconds":1.},
                 {"lowerSeconds":float("nan"),"upperSeconds":1.},{"lowerSeconds":0.,"upperSeconds":float("inf")},
                 {"lowerSeconds":False,"upperSeconds":1.}]
        for name in ("t50SampleBracket","oracleT50SampleBracket"):
            for bracket in invalid:
                with self.subTest(name=name,bracket=bracket):
                    row=self.record();row[name]=bracket
                    self.assertFalse(e.response_context(self.records(row))["pass"])

    def test_F_primary_rejects_early_response_with_eight_numeric_gates_passing(self):
        metrics=self.metrics()
        self.assertTrue(e.quality_decision(metrics)["qualityPass"])
        early=self.record(predicted=(0.,1.),oracle=(100.,105.))
        metrics["F"]["probabilityMean"]=self.records(early)
        decision=e.quality_decision(metrics)
        self.assertEqual(len(decision["numericGates"]),8)
        self.assertTrue(all(decision["numericGates"].values()))
        self.assertFalse(decision["FOriginalResponsePass"])
        self.assertFalse(decision["qualityPass"])
        # E/O use the same wrapper in reports, but are not candidate quality requirements.
        metrics=self.metrics()
        for arm in ("E","O"):
            metrics[arm]["probabilityMean"]=self.records(early)
            self.assertFalse(e.response_context(metrics[arm]["probabilityMean"])["pass"])
        self.assertTrue(e.quality_decision(metrics)["qualityPass"])
        metrics["F"]["bernoulli"][0].update(t50SampleBracket=None,latencyUpperBoundSeconds=None)
        self.assertTrue(e.quality_decision(metrics)["qualityPass"])


def response_p2_phase(evidence,label):
    """Only affected predicates, with hard guards against model/artifact/optimizer work."""
    global TEST_ROOT
    e.require(label in ("red","green"),"EXPLICIT_P2_PHASE_LABEL")
    e.require((evidence/"INDEX.json").is_file(),"EXTERNAL_INDEX_REQUIRED_BEFORE_EXECUTION")
    TEST_ROOT=evidence/label;TEST_ROOT.mkdir()
    e.write_json(TEST_ROOT/"INDEX.json",{"scope":"P2_METRICS_ONLY","sourceSha256":e.source_hashes(),
        "additionalOptimizerCap":0,"modelsAllowed":False,"artifactReadsAllowed":False})
    counts={k:0 for k in ("modelConstructions","modelSteps","modelLoads","optimizerConstructions","optimizerSteps","artifactReads")}
    def forbidden(kind):
        def stop(*args,**kwargs):
            counts[kind]+=1
            raise AssertionError("P2_FORBIDDEN_"+kind)
        return stop
    artifacts={"weights.f32le","manifest.json","checkpoint.f32le","checkpoint.json","golden.json",
               "cpu-reference.json","selected-device-reference.json"}
    original_open=io.open
    def guarded_open(file,mode="r",*args,**kwargs):
        if isinstance(file,(str,os.PathLike)) and Path(file).name in artifacts and ("r" in mode or "+" in mode):
            return forbidden("artifactReads")()
        return original_open(file,mode,*args,**kwargs)
    with contextlib.ExitStack() as guard:
        guard.enter_context(mock.patch.object(torch.nn.Module,"__init__",side_effect=forbidden("modelConstructions")))
        guard.enter_context(mock.patch.object(torch.optim.Optimizer,"__init__",side_effect=forbidden("optimizerConstructions")))
        guard.enter_context(mock.patch.object(torch.optim.Adam,"step",side_effect=forbidden("optimizerSteps")))
        for model in (e.HeldObservationFlow,e.ObservationEquilibriumGRU,e.EquilibriumGRU):
            guard.enter_context(mock.patch.object(model,"step",side_effect=forbidden("modelSteps")))
        for owner in (e,e.prior,e.reference,sys.modules["model"]):
            guard.enter_context(mock.patch.object(owner,"load_model",side_effect=forbidden("modelLoads")))
        guard.enter_context(mock.patch.object(io,"open",side_effect=guarded_open))
        guard.enter_context(mock.patch("builtins.open",side_effect=guarded_open))
        suite=unittest.TestSuite([Mechanisms("test_eight_per_metric_gates_primary_nulls_and_diagnostic_coverage"),
                                 unittest.defaultTestLoader.loadTestsFromTestCase(ResponseP2)])
        result=unittest.TextTestRunner(verbosity=2).run(suite)
    record={"scope":"P2_METRICS_ONLY_NOT_INDEPENDENT_ACCEPTANCE","label":label,"testsRun":result.testsRun,
        "failures":len(result.failures),"errors":len(result.errors),"guardCounts":counts,
        "actualOptimizerUpdates":0,"previousConsumedOptimizerUpdates":6,"additionalOptimizerCap":0,
        "cudaInitialized":torch.cuda.is_initialized(),"sourceSha256":e.source_hashes(),
        "pass":result.wasSuccessful() and not any(counts.values())}
    e.write_json(TEST_ROOT/"phase-result.json",record);print(json.dumps(record,allow_nan=False))
    if not record["pass"]:raise SystemExit(1)


def main():
    global TEST_ROOT,UPDATE_BUDGET
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("mechanisms","train","reload","response-p2"),required=True)
    parser.add_argument("--run-dir",required=True)
    parser.add_argument("--label",choices=("red","green"))
    args=parser.parse_args();e.check_temp_binding()
    evidence=e.external_path(args.run_dir)
    if args.phase=="response-p2":return response_p2_phase(evidence,args.label)
    e.configure("cpu",123)
    if args.phase=="reload":
        frozen=e.read_json(evidence/"tiny-plan.json");infos=e.read_json(evidence/"tiny-training-evidence.json")["arms"]
        batch=e.pack([d.trajectory(6024,0,"A"),d.trajectory(6025,1,"A")],torch.device("cpu"))
        results={a:e.reload_arm(evidence,a,info,batch,frozen,time.monotonic()+30) for a,info in infos.items()}
        info=infos["F"]
        record={"freshProcess":True,"pid":os.getpid(),"arms":results,"actualOptimizerUpdates":0,"cudaInitialized":torch.cuda.is_initialized(),
            "wrongPlanRejected":not e.prior.checkpoint_binding(evidence/"F",info["weightsSha256"],"0"*64,info["selectedEpoch"],info["selectedEpoch"]),
            "wrongUpdatesRejected":not e.prior.checkpoint_binding(evidence/"F-final",info["finalWeightsSha256"],e.digest(e.canonical(frozen)),2,3)}
        e.write_json(evidence/"cold-cpu-report.json",record);print(json.dumps(record,allow_nan=False));return
    e.require((evidence/"INDEX.json").is_file(),"EXTERNAL_INDEX_REQUIRED_BEFORE_EXECUTION")
    TEST_ROOT=evidence/args.phase;TEST_ROOT.mkdir()
    e.write_json(TEST_ROOT/"INDEX.json",{"scope":"AUTHOR_H8_H16_CPU_ONLY","phase":args.phase,"sourceSha256":e.source_hashes(),
        "hardOptimizerCap":6,"plannedOptimizerUpdates":6 if args.phase=="train" else 0,"retry":"NONE",
        "environment":e.environment_record(torch,torch.device("cpu"))})
    if args.phase=="train":
        prior_result=e.read_json(evidence/"mechanisms/phase-result.json")
        e.require(prior_result["pass"] and prior_result["actualOptimizerUpdates"]==0 and
                  prior_result["sourceSha256"]==e.source_hashes(),"ZERO_UPDATE_MECHANISMS_FIRST_SAME_SOURCE")
        e.require(observed_updates(evidence)["attempted"]==0,"CONSUMED_AUTHOR_ATTEMPT")
        UPDATE_BUDGET=e.begin_updates(evidence,6)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TinyTraining if args.phase=="train" else Mechanisms)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    observed=observed_updates(evidence)
    expected=6 if args.phase=="train" else 0
    summary={"scope":"AUTHOR_MECHANISMS_NOT_INDEPENDENT_ACCEPTANCE","phase":args.phase,"testsRun":result.testsRun,
        "failures":len(result.failures),"errors":len(result.errors),"actualOptimizerUpdates":observed["completed"],
        "attemptedOptimizerUpdates":observed["attempted"],"inflight":observed["inflight"],"hardCap":6,
        "cudaInitialized":torch.cuda.is_initialized(),"H600_H576":"NOT_RUN","GPU":"NOT_RUN","formalSealed":"NOT_RUN",
        "sourceSha256":e.source_hashes(),"pass":result.wasSuccessful() and observed["completed"]==expected and
            observed["attempted"]==expected and not observed["inflight"]}
    e.write_json(TEST_ROOT/"phase-result.json",summary);print(json.dumps(summary,allow_nan=False))
    if not summary["pass"]:raise SystemExit(1)


if __name__=="__main__":
    main()
