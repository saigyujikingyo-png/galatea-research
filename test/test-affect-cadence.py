"""Portable author mechanisms. Run --phase mechanisms first; train is once-only six H8 updates."""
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

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research/affect-cadence-1/experiment.py"
_spec = importlib.util.spec_from_file_location("cadence_test_experiment", SOURCE)
e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e)
torch, d = e.torch, e.data
TEST_ROOT = None


class Case(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix=self._testMethodName+"-", dir=TEST_ROOT))
        (self.directory / "temp").mkdir()
        e.write_json(self.directory / "INDEX.json", {"scope": "AUTHOR_SYNTHETIC_H8_ONLY", "test": self.id(),
                     "sourceSha256": e.source_hashes(), "formalSealed": "NOT_RUN"})


class Mechanisms(Case):
    def test_cadence_geometry_physical_pairing_and_original_masks(self):
        a, b = d.dataset("train", "A"), d.dataset("train", "B")
        self.assertEqual((len(a), len(b)), (96, 96))
        self.assertEqual(d.SEED, 2026110533)
        self.assertEqual(d.TRAIN_FAMILIES, tuple(range(5000, 5024)))
        self.assertEqual(d.DEV_FAMILIES, tuple(range(5024, 5036)))
        rng = random.Random(2026110533+1009*5000)
        self.assertEqual(d.family_parameters(5000), tuple(rng.uniform(lo, hi) for lo, hi in ((4,12),(90,300),(30,90),(10,30))))
        self.assertNotEqual(d.family_parameters(5000), d._old.family_parameters(5000))
        self.assertEqual((d._old.SEED, d._old.TRAIN_FAMILIES[0]), (2026110531, 4000))
        age_differences, l64 = 0, 0
        for original, multirate in zip(a, b):
            self.assertEqual((original["family"], original["replicate"]), (multirate["family"], multirate["replicate"]))
            for row in (original, multirate):
                times = row["timesSeconds"]
                self.assertEqual(len(times), 96); self.assertEqual(times, sorted(set(times)))
                self.assertEqual(times[:8], list(d.PREFIX)); self.assertEqual((times[0], times[-1]), (0, 1439))
                self.assertEqual(row["quietTimesSeconds"], list(d.ANCHORS))
                self.assertEqual([times[i] for i in row["quietIndices"]], list(d.ANCHORS))
                self.assertEqual(row["namespace"], "AFF-CADENCE-1")
            self.assertEqual(original["quietIndices"], [31, 63, 95])
            metadata = multirate["cadenceSampling"]
            start, length = metadata["burstStart"], metadata["burstLength"]
            self.assertTrue(set(range(start, start+length)) <= set(multirate["timesSeconds"]))
            self.assertGreaterEqual(start, 120); self.assertLessEqual(start+length-1, 1439)
            self.assertLessEqual(metadata["mandatoryCount"], 8+3+length)
            l64 += length == 64
            self.assertEqual(original["quietTargets"], multirate["quietTargets"])
            lookup = {t: i for i, t in enumerate(original["timesSeconds"])}
            for j, t in enumerate(multirate["timesSeconds"]):
                if t not in lookup:
                    continue
                i = lookup[t]
                for field in ("physicalStates", "physicalControls", "targets"):
                    self.assertEqual(original[field][i], multirate[field][j], (field, t))
                for field in ("values", "mask"):
                    self.assertEqual(original["events"][i][field], multirate["events"][j][field], (field, t))
                self.assertEqual(original["eventNoiseSeedSha256"][i], multirate["eventNoiseSeedSha256"][j])
                age_differences += original["events"][i]["ageMs"] != multirate["events"][j]["ageMs"]
            # Independent reconstruction of the old index mask and semigroup path.
            state, previous = (.2, .2, .2, .2), 0
            family, replica, tau = original["family"], original["replicate"], d.family_parameters(original["family"])
            for i, (t, event) in enumerate(zip(original["timesSeconds"], original["events"])):
                expected = [True]*16
                if i >= 8:
                    expected[0] = expected[1] = replica == 0 or (replica in (2,3) and (i//16) % 2 == 0)
                    if i % 24 in (14,15,16):
                        for slot in d.BRIDGE_SLOTS:
                            expected[slot] = False
                self.assertEqual(event["mask"], expected)
                state = d._old.evolve(state, tau, previous, t, lambda s: d.control_at(family, s)); previous = t
                self.assertLessEqual(max(abs(x-y) for x, y in zip(state, original["physicalStates"][i])), 1e-12)
        self.assertGreater(l64, 0); self.assertGreater(age_differences, 0)
        for archetype in range(6):
            self.assertEqual({d.cadence_times(5000+archetype+6*k, 0, "B")[1]["burstLength"] for k in range(4)}, set(d.BURST_LENGTHS))
        for rows in (a, b):
            for i in range(0, len(rows), 4):
                self.assertEqual(rows[i+2]["timesSeconds"], rows[i+3]["timesSeconds"])
                self.assertEqual(rows[i+2]["targets"], rows[i+3]["targets"])
                self.assertEqual([x["mask"] for x in rows[i+2]["events"]], [x["mask"] for x in rows[i+3]["events"]])
                self.assertNotEqual(rows[i+2]["events"], rows[i+3]["events"])
        self.assertEqual(d.cadence_times(5000, 0, "B"), d.cadence_times(5000, 0, "B"))
        self.assertEqual(d.seed_hash("observation", 5000, 0, 0), hashlib.sha256(b"AFF-CADENCE-1|2026110533|observation|5000|0|0").hexdigest())
        with self.assertRaises(ValueError): d.dataset("sealed")
        with self.assertRaises(ValueError): d.dataset("dev", "B")
        e.write_json(self.directory / "geometry.json", {"pass": True, "rowsPerArm": 96, "L64Rows": l64, "legitimateAgeDifferences": age_differences})

    def test_probe_layout_noise_and_frozen_plan(self):
        means, noise = d.response_rows(), d.bernoulli_response_rows()
        self.assertEqual((len(means), len(noise)), (24, 192))
        self.assertEqual(len(means[0]["events"]), 191)
        self.assertEqual(means[0]["quietIndices"], [31, 63, 190])
        self.assertEqual(d.history_rows()[0]["quietIndices"], [31, 34])
        for i, row in enumerate(noise):
            base = means[i//8]
            self.assertEqual(row["replicate"], base["replicate"]); self.assertEqual(row["noiseReplica"], i % 8)
            for key in ("targets", "quietTargets", "timesSeconds", "physicalStates", "physicalControls", "tauSeconds"):
                self.assertEqual(row[key], base[key])
            for event, mean in zip(row["events"], base["events"]):
                for key in ("mask", "ageMs", "elapsedMs", "reset"):
                    self.assertEqual(event[key], mean[key])
                for slot in range(16):
                    if slot in d.BINARY: self.assertIn(event["values"][slot], (0.,1.))
                    else: self.assertEqual(event["values"][slot], mean["values"][slot])
        self.assertEqual(len({r["noiseSeedSha256"] for r in noise}), 192)
        self.assertEqual(noise, d.bernoulli_response_rows())
        frozen = e.plan("cpu", "UNUSED_AUTHOR_TINY_ONLY")
        self.assertEqual(frozen["parameterCounts"], {"A":1121104,"B":1121104})
        self.assertEqual((frozen["epochs"],frozen["updatesPerArm"],frozen["eventExposuresPerArm"],frozen["supervisedEventExposuresPerArm"]), (72,432,663552,608256))
        self.assertEqual(frozen["maxSeconds"],600); self.assertEqual(frozen["maxGpuAllocatorBytes"],2*1024**3)
        self.assertEqual(frozen["originalSha256"],"0c3b334597318a4428ccaba18d97e0b9cbf7a4353e4b62051fb5cadbfcf3c0c2")
        self.assertEqual(frozen["families"],{"train":list(range(5000,5024)),"dev":list(range(5024,5036))})
        for name, value in frozen["sourceSha256"].items(): self.assertEqual(e.file_digest(ROOT/name),value)

    def test_heterogeneous_anchor_values_and_gradients_match_serial_reference(self):
        rows = [d.trajectory(5000,0,"B"),d.trajectory(5018,1,"B")]
        self.assertNotEqual(rows[0]["quietIndices"],rows[1]["quietIndices"])
        batch = e.pack(rows,torch.device("cpu"))
        model = e.ObservationEquilibriumGRU(8)
        with torch.no_grad():
            model.weight_mu.uniform_(-.1,.1); model.state_mu.fill_(.05); model.bias_mu.fill_(.03)
            model.weight_observation.uniform_(-.1,.1)
        serial = copy.deepcopy(model)
        counter = dict(eventCalls=0,eventRows=0,quietCalls=0,quietRows=0)
        p,q = e.forward(model,batch,counter)
        self.assertEqual(counter,dict(eventCalls=96,eventRows=192,quietCalls=15,quietRows=30))
        ps,qs = [],[]
        for r,row in enumerate(rows):
            state=serial.initial(1); ev=[]; quiet=[]
            for i in range(96):
                value,state=serial.step(batch["x"][r:r+1,i],state,batch["dt"][r:r+1,i])
                ev.append(e.normalized(value))
                if i in row["quietIndices"]:
                    branches=[]
                    for seconds in d.HORIZONS:
                        value,_=serial.step(torch.zeros((1,48)),state.clone(),torch.tensor([seconds*1000.]),event=False)
                        branches.append(e.normalized(value))
                    quiet.append(torch.stack(branches,1))
            ps.append(torch.stack(ev,1));qs.append(torch.stack(quiet,1))
        sp,sq=torch.cat(ps),torch.cat(qs)
        self.assertLessEqual(float((p-sp).abs().max()),2e-6);self.assertLessEqual(float((q-sq).abs().max()),2e-6)
        e.level_loss(p,q,batch)["level"].backward();e.level_loss(sp,sq,batch)["level"].backward()
        gradient_error=0.
        for (name,a),(other,b) in zip(model.named_parameters(),serial.named_parameters()):
            self.assertEqual(name,other); self.assertIsNotNone(a.grad);self.assertIsNotNone(b.grad)
            gradient_error=max(gradient_error,float((a.grad-b.grad).abs().max()))
            self.assertLessEqual(float((a.grad-b.grad).abs().max()),2e-6,name)
        altered=copy.deepcopy(rows)
        for row in altered:
            row["physicalStates"]=[[99]*4]*96;row["physicalControls"]=[[99]*3]*96;row["targets"]=[[.9]*16]*96
        self.assertTrue(torch.equal(batch["x"],e.pack(altered,torch.device("cpu"))["x"]))
        e.write_json(self.directory/"heterogeneous-gradient.json",{"pass":True,"maxGradientError":gradient_error,"quietBranches":15,"actualOptimizerUpdates":0})

    def test_quiet_branch_clones_and_warm_start(self):
        class Mutating:
            def initial(self,n):return e.prior.ObservationEquilibriumState(*(torch.zeros((n,16)) for _ in range(3)))
            def step(self,x,state,dt,*,event=True):
                if event:
                    state.h.add_(1);state.mu.add_(2);state.s.add_(3)
                else:
                    state.h.add_(dt[:,None]/1000);state.mu.add_(dt[:,None]/500);state.s.add_(3*dt[:,None]/1000)
                return state.h+state.mu+state.s,state
        rows=[d.trajectory(5000,0,"B"),d.trajectory(5018,1,"B")];batch=e.pack(rows,torch.device("cpu"))
        p,q=e.forward(Mutating(),batch)
        self.assertEqual(p[:,-1,0].tolist(),[576.,576.])
        for r,row in enumerate(rows):
            self.assertEqual(q[r,:,:,0].tolist(),[[6*(i+1)+6*h for h in d.HORIZONS] for i in row["quietIndices"]])
        original=e.LeakyGRU(8);initial=e.snapshot(original)
        a,b=e.training_start(initial),e.training_start(initial)
        self.assertTrue(all(torch.equal(e.snapshot(a)[k],e.snapshot(b)[k]) for k in e.snapshot(a)))
        old=e.rollout(original,batch)
        for model in (a,b):
            self.assertLessEqual(max(float((x-y).abs().max()) for x,y in zip(old,e.rollout(model,batch))),2e-6)
            self.assertEqual(sum(v.numel() for v in model.parameters()),2712)
        inserted=e.quiet_insertion(a,batch,dict(eventCalls=0,eventRows=0,quietCalls=0,quietRows=0))
        self.assertTrue(inserted["pass"]); self.assertEqual(set(inserted["maxErrorByStatePart"]),{"h","mu","s"})
        with self.assertRaises(ValueError):e.training_start(e.snapshot(a))

    def test_all_six_gates_early_crossings_and_missing_nonfinite_rows(self):
        def record(f,direction,scale,arm):
            return {"family":f,"direction":direction,"scale":scale,"amplitudeRatio":1.1 if arm=="A" else 1.05,
                "integralAbsoluteError":10. if arm=="A" else 8.,"t50SampleBracket":{"lowerSeconds":10 if arm=="A" else 8,"upperSeconds":11 if arm=="A" else 9},
                "oracleT50SampleBracket":{"lowerSeconds":4,"upperSeconds":5}}
        metrics={}
        for arm in e.ARMS:
            means=[record(f,direction,scale,arm) for f in d.DEV_FAMILIES for direction in (1,-1) for scale in ("fast","slow")]
            noise=[dict(record(f,direction,scale,arm),noiseReplica=n) for f in d.DEV_FAMILIES for direction in (1,-1) for n in range(8) for scale in ("fast","slow")]
            metrics[arm]={"probabilityMean":means,"bernoulli":noise}
        good=e.mechanism_decision(metrics)
        self.assertTrue(good["mechanismPass"]);self.assertEqual(len(good["numericGates"]),6)
        self.assertEqual(len(good["versions"]["probabilityMean"]["paired"]),24)
        self.assertEqual(len(good["versions"]["bernoulli"]["paired"]),192)
        for version in ("probabilityMean","bernoulli"):
            for key,field,value in (("distance","t50SampleBracket",{"lowerSeconds":20,"upperSeconds":21}),
                                    ("integral","integralAbsoluteError",100.),("amplitudeError","amplitudeRatio",0.)):
                changed=copy.deepcopy(metrics)
                for row in changed["B"][version]:
                    if row["scale"]=="slow":row[field]=value
                decision=e.mechanism_decision(changed)
                self.assertFalse(decision["numericGates"][version+"_"+key]);self.assertFalse(decision["mechanismPass"])
        early={"t50SampleBracket":{"lowerSeconds":0,"upperSeconds":1},"oracleT50SampleBracket":{"lowerSeconds":10,"upperSeconds":11}}
        self.assertEqual(e.absolute_crossing_distance(early),9)
        changed=copy.deepcopy(metrics)
        for row in changed["B"]["probabilityMean"]:
            if row["scale"]=="slow":row.update(early)
        self.assertFalse(e.mechanism_decision(changed)["numericGates"]["probabilityMean_distance"])
        for version in ("probabilityMean","bernoulli"):
            changed=copy.deepcopy(metrics);changed["B"][version][1]["t50SampleBracket"]=None
            decision=e.mechanism_decision(changed)
            self.assertFalse(decision["coverageGates"][version]);self.assertIsNone(decision["versions"][version]["arms"]["B"]["statistics"]["distance"]["mean"])
            changed=copy.deepcopy(metrics);changed["B"][version][1]["integralAbsoluteError"]=float("inf")
            decision=e.mechanism_decision(changed)
            self.assertFalse(decision["mechanismPass"])
            self.assertEqual(decision["versions"][version]["arms"]["B"]["statistics"]["integral"]["nonfiniteCount"],1)
            e.canonical(decision)  # Failure evidence stays JSON-safe; no hidden NaN mean.
            changed=copy.deepcopy(metrics);changed["B"][version].pop(1)
            self.assertFalse(e.mechanism_decision(changed)["coverageGates"][version])
            changed=copy.deepcopy(metrics);changed["B"][version][-1]=copy.deepcopy(changed["B"][version][1])
            self.assertFalse(e.mechanism_decision(changed)["coverageGates"][version])
        e.write_json(self.directory/"gate-mechanisms.json",{"pass":True,"sixNumericGates":good["numericGates"],"earlyDistance":9,"actualOptimizerUpdates":0})

    def test_zero_update_evaluation_freezes_shared_inputs_and_retains_all_metrics(self):
        rows=e.all_rows();pins=e.freeze_inputs(self.directory,rows)
        manifest=e.read_json(self.directory/"input-manifest.json")
        self.assertEqual(manifest["beforeOptimizerUpdates"],0)
        self.assertTrue(manifest["sharedOriginalDev"] and manifest["sharedEvaluationInputs"])
        for name,info in pins.items():self.assertEqual(e.file_digest(self.directory/(name+".jsonl")),info["sha256"])
        initial=e.snapshot(e.LeakyGRU(8));models={arm:e.training_start(initial) for arm in e.ARMS}
        metrics,insertion=e.evaluate(self.directory,models,rows,torch.device("cpu"),time.monotonic()+90)
        for arm in e.ARMS:
            self.assertEqual(len(metrics[arm]["probabilityMean"]),48);self.assertEqual(len(metrics[arm]["bernoulli"]),384)
            self.assertEqual(len(metrics[arm]["bernoulliDispersion"]),48)
            self.assertTrue(all(g["count"]==8 for g in metrics[arm]["bernoulliDispersion"]))
            self.assertEqual(metrics[arm]["raw7NoiseTwinScalarCount"],12*88*7)
            self.assertTrue(insertion[arm]["pass"])
        self.assertEqual(metrics["A"],metrics["B"])
        decision=e.mechanism_decision(metrics)
        self.assertEqual(len(decision["numericGates"]),6)
        context=e.pairwise_context(metrics)
        self.assertIn("DIAGNOSTICS_ONLY",context["scope"])
        counts=e.read_json(self.directory/"evaluation-counts.json")["arms"]
        for arm in e.ARMS:
            self.assertEqual(counts[arm]["bernoulli"]["eventRows"],192*191)
        e.write_json(self.directory/"evaluation-mechanism.json",{"scope":"UNTRAINED_H8_INTEGRATION_ONLY","actualOptimizerUpdates":0,
                     "pass":True,"rawResponseRecordsPerArm":432,"mechanismDecision":decision})


class TinyTraining(Case):
    def test_once_only_six_steps_export_and_fresh_cpu(self):
        # The phase directory must be fresh; never rerun this method on a consumed attempt.
        e.write_json(self.directory/"attempt-start.json",{"plannedUpdates":6,"authorHardCap":9,"automaticRetry":False})
        initial=e.snapshot(e.LeakyGRU(8))
        train={arm:e.pack([d.trajectory(5000,0,arm),d.trajectory(5001,1,arm)],torch.device("cpu")) for arm in e.ARMS}
        dev_rows=[d.trajectory(5024,0,"A"),d.trajectory(5025,1,"A")];dev=e.pack(dev_rows,torch.device("cpu"))
        frozen={**e.plan("cpu","UNUSED_AUTHOR_TINY_ONLY"),"hiddenSize":8,"parameterCounts":{"A":2712,"B":2712},
                "epochs":3,"selectionEpochs":[1,2,3],"batchSize":2,"updatesPerArm":3,
                "eventExposuresPerArm":576,"supervisedEventExposuresPerArm":528,"scope":"TINY_AUTHOR_ONLY"}
        e.write_json(self.directory/"tiny-plan.json",frozen)
        reports={}
        with contextlib.redirect_stdout(io.StringIO()):
            for arm in e.ARMS:
                info,model=e.train_arm(self.directory,frozen,torch.device("cpu"),arm,initial,train[arm],dev,time.monotonic()+40)
                reports[arm]=info
                e.write_json(self.directory/arm/"golden.json",e.golden(model,info["weightsSha256"],dev_rows[0]))
        e.write_json(self.directory/"tiny-training-evidence.json",{"arms":reports,"qualityStatus":"NOT_EVALUATED_TINY_ONLY"})
        self.assertEqual(sum(v["updates"] for v in reports.values()),6)
        self.assertEqual(reports["A"]["initialWeightsSha256"],reports["B"]["initialWeightsSha256"])
        self.assertEqual([r["shuffleSha256"] for r in reports["A"]["trainingCurve"]],[r["shuffleSha256"] for r in reports["B"]["trainingCurve"]])
        for arm,info in reports.items():
            self.assertEqual(info["parameterCount"],2712)
            for key in ("allTrainableGroupsHadGradient","updateScopeValid","parityPassed"):self.assertTrue(info[key],(arm,key))
            self.assertTrue(all(v["changedElements"]>0 for v in info["delta"].values()))
            self.assertTrue(all(v["changedElements"]>0 for v in info["finalDelta"].values()))
        child_env={**os.environ,**{k:str(self.directory/"temp") for k in ("TEMP","TMP","TMPDIR")},"CUDA_VISIBLE_DEVICES":"-1"}
        child=subprocess.run([sys.executable,"-X","utf8","-I","-B",str(Path(__file__).resolve()),"--phase","reload","--run-dir",str(self.directory)],
                             env=child_env,stdin=subprocess.DEVNULL,capture_output=True,text=True,encoding="utf-8",timeout=45,check=False)
        (self.directory/"cold-cpu.stdout.log").write_text(child.stdout,encoding="utf-8")
        (self.directory/"cold-cpu.stderr.log").write_text(child.stderr,encoding="utf-8")
        self.assertEqual(child.returncode,0,child.stderr)
        cold=e.read_json(self.directory/"cold-cpu-report.json")
        self.assertFalse(cold["cudaInitialized"])
        for arm in e.ARMS:
            self.assertTrue(cold["arms"][arm]["pass"])
            self.assertLessEqual(cold["arms"][arm]["maxAbs"],2e-6)
        self.assertTrue(cold["wrongPlanRejected"] and cold["wrongUpdatesRejected"])


def observed_updates(root):
    total=0
    for path in root.rglob("*-updates.jsonl"):
        entries=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        count=max((entry["updates"] for entry in entries),default=0)
        failure=path.with_name(path.name.replace("-updates.jsonl","-failure.json"))
        if failure.exists():count=max(count,e.read_json(failure)["updates"])
        total+=count
    return total


def main():
    global TEST_ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("mechanisms","train","reload"),required=True)
    parser.add_argument("--run-dir",required=True)
    args=parser.parse_args()
    e.check_temp_binding()
    TEST_ROOT=e.external_path(args.run_dir)
    e.configure("cpu",123)
    if args.phase=="reload":
        frozen=e.read_json(TEST_ROOT/"tiny-plan.json");infos=e.read_json(TEST_ROOT/"tiny-training-evidence.json")["arms"]
        batch=e.pack([d.trajectory(5024,0,"A"),d.trajectory(5025,1,"A")],torch.device("cpu"))
        results={a:e.reload_arm(TEST_ROOT,a,info,batch,frozen,time.monotonic()+30) for a,info in infos.items()}
        info=infos["B"]
        record={"freshProcess":True,"pid":os.getpid(),"arms":results,"actualOptimizerUpdates":0,"cudaInitialized":torch.cuda.is_initialized(),
                "wrongPlanRejected":not e.prior.checkpoint_binding(TEST_ROOT/"B",info["weightsSha256"],"0"*64,info["selectedEpoch"],info["selectedEpoch"]),
                "wrongUpdatesRejected":not e.prior.checkpoint_binding(TEST_ROOT/"B-final",info["finalWeightsSha256"],e.digest(e.canonical(frozen)),3,4)}
        e.write_json(TEST_ROOT/"cold-cpu-report.json",record)
        print(json.dumps(record,allow_nan=False));return
    TEST_ROOT.mkdir()
    e.write_json(TEST_ROOT/"INDEX.json",{"scope":"AUTHOR_H8_CPU_ONLY","phase":args.phase,"plannedOptimizerUpdates":6 if args.phase=="train" else 0,
                 "authorCumulativeHardCap":9,"sourceSha256":e.source_hashes(),"environment":e.environment_record(torch,torch.device("cpu")),"retry":"NONE"})
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TinyTraining if args.phase=="train" else Mechanisms)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    updates=observed_updates(TEST_ROOT)
    summary={"scope":"AUTHOR_MECHANISMS_NOT_INDEPENDENT_ACCEPTANCE","phase":args.phase,"testsRun":result.testsRun,
             "failures":len(result.failures),"errors":len(result.errors),"actualOptimizerUpdates":updates,"cudaInitialized":torch.cuda.is_initialized(),
             "H576":"NOT_RUN","GPU":"NOT_RUN","formalSealed":"NOT_RUN","pass":result.wasSuccessful() and updates<=9}
    e.write_json(TEST_ROOT/"phase-result.json",summary);print(json.dumps(summary))
    if not summary["pass"]:raise SystemExit(1)


if __name__=="__main__":
    main()
