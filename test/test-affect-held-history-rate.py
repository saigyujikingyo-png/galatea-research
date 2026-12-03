"""H8-only author checks. One learning attempt, at most FOUR actual Adam steps."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("history_rate_test", ROOT / "research/affect-held-history-rate-1/experiment.py")
x = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x)
torch, e = x.torch, x.e
import model as core

TEST_ROOT = None
ACTUAL = {"attempted": 0, "completed": 0, "inflight": None, "hardCap": 4}


def rows(family=9100):
    result = []
    times = [0., 1., 2.5, 5., 9., 15., 30., 45., 60., 90., 120., 180.]
    for r in range(2):
        events, targets = [], []
        for i, t in enumerate(times):
            means = [.15+.65*((i*3+j*5+r*7) % 19)/18 for j in range(16)]
            mask = [not (i == (3 if r == 0 else 8))]*16
            values = [2*v-1 if j in (5, 11) else v for j, v in enumerate(means)]
            events.append({"values": [v if m else 0. for v, m in zip(values, mask)], "mask": mask,
                "ageMs": [0. if m else 1000. for m in mask], "elapsedMs": 0. if i == 0 else (t-times[i-1])*1000,
                "reset": False})
            targets.append([.2+.6*((i*2+j*3+r) % 17)/16 for j in range(16)])
        anchors = [3, 7, 11] if r == 0 else [2, 8, 11]
        result.append({"family": family, "replicate": r, "timesSeconds": times, "events": events,
            "targets": targets, "quietIndices": anchors, "quietTimesSeconds": [times[i] for i in anchors],
            "quietTargets": [[[min(.95, v+.01*k) for v in targets[i]] for k in range(5)] for i in anchors],
            "burnIn": 2, "fixture": "SYNTHETIC_H8_ONLY_NOT_REGISTERED_DATA"})
    return result


def observed(value=.4, batch=1):
    value = float(value)
    a = torch.zeros(batch, 48)
    a[:, :16] = value; a[:, 16:32] = 1
    return a


def residual_model():
    model = x.fresh_model(8)
    with torch.no_grad():
        model.history_U.copy_(torch.eye(8)*.4)
        model.history_dt.fill_(.15); model.history_bias.fill_(.1)
    return model


class Case(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix=self._testMethodName+"-", dir=TEST_ROOT))
        x.write_json(self.directory / "INDEX.json", {"scope": "SYNTHETIC_H8_ONLY", "test": self.id(),
            "sourceSha256": x.source_hashes(), "optimizerUpdatesBefore": ACTUAL["completed"]})

    def close(self, a, b, relative=0.):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=relative)


class Mechanisms(Case):
    def test_zero_u_matches_original_base_rng_and_every_old_state_field(self):
        torch.manual_seed(994); before = torch.get_rng_state().clone()
        new = x.fresh_model(8)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(x.data.SEED); old = core.HeldObservationFlow(8)
            after_old = torch.get_rng_state().clone()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(x.data.SEED); core.HeldHistoryObservationFlow(8)
            self.assertTrue(torch.equal(after_old, torch.get_rng_state()))
        for name, value in old.export_tensors().items():
            self.assertTrue(torch.equal(value, new.export_tensors()[name]))
        self.assertEqual(sum(p.numel() for p in new.parameters()), 896)
        self.assertEqual(3*600**2+84*600+32, 1130432)  # algebra, no H600 construction
        a, b = old.initial(1), new.initial(1)
        for i, event in enumerate(rows()[0]["events"]):
            inputs = torch.tensor([e.event_input(event)])
            dt = torch.tensor([event["elapsedMs"]], dtype=torch.float32)
            p, a = old.step(inputs, a, dt, event=i % 4 != 2)
            q, b = new.step(inputs, b, dt, event=i % 4 != 2)
            self.assertTrue(torch.equal(p, q))
            for left, right in zip(a, b[:4]):
                self.assertTrue(torch.equal(left, right))

    def test_history_changes_rate_only_and_uses_old_advanced_h_before_first_encoding(self):
        model, inputs = residual_model(), observed(batch=2)
        state = model.initial(2)._replace(h=torch.tensor([[.1]*8, [.7]*8]), mu=torch.full((2,8), .4),
            tau=torch.full((2,8), 200000.), initialized=torch.ones(2, dtype=torch.bool),
            elapsed_since_observation_ms=torch.tensor([1000.,1000.], dtype=torch.float64))
        dt = torch.tensor([5000.,5000.], dtype=torch.float64)
        before = core._held_flow(state.h, state.mu, state.tau, dt.float())
        context = torch.tanh(model.context(torch.tanh(model.input(inputs))))
        history = torch.tanh(torch.nn.functional.linear(before, model.history_V)
            + math.log1p(6.)*model.history_dt + model.history_bias)
        expected = 1000+3599000*torch.sigmoid(model.rate(context)+torch.nn.functional.linear(history, model.history_U))
        _, next_state = model.step(inputs, state, dt)
        self.close(next_state.tau, expected, 2e-6)
        self.assertGreater(float((next_state.tau[0]-next_state.tau[1]).detach().abs().max()), 1.)
        self.assertTrue(torch.equal(next_state.mu[0], next_state.mu[1]))
        self.assertTrue(torch.equal(next_state.h, before))
        first = model.initial(1)
        _, after = model.step(observed(), first, torch.tensor([1000.], dtype=torch.float64))
        c = torch.tanh(model.context(torch.tanh(model.input(observed()))))
        z = torch.tanh(math.log1p(1.)*model.history_dt+model.history_bias)
        expected_first = 1000+3599000*torch.sigmoid(model.rate(c)+torch.nn.functional.linear(z, model.history_U))
        self.close(after.tau, expected_first, 2e-6)
        self.assertFalse(torch.equal(after.h, first.h))

    def test_clock_quiet_partitions_missing_events_precision_reset_and_clone(self):
        model, zero = residual_model(), torch.zeros(1,48)
        _, initial = model.step(observed(), model.initial(1), torch.tensor([0.], dtype=torch.float64))
        expected, whole = model.step(observed(.7), initial.clone(), torch.tensor([1250.125], dtype=torch.float64))
        for parts in ((1250.,), (1000.,250.), (500.,500.,250.)):
            state = initial.clone()
            for k, dt in enumerate(parts):
                _, state = model.step(zero, state, torch.tensor([dt], dtype=torch.float64), event=k % 2 == 0)
            self.assertEqual(state.elapsed_since_observation_ms.item(), 1250.)
            actual, split = model.step(observed(.7), state, torch.tensor([.125], dtype=torch.float64))
            self.close(actual, expected)
            for a, b in zip(whole, split):
                if a.dtype == torch.bool:
                    self.assertTrue(torch.equal(a,b))
                else:
                    self.close(a,b,2e-6)  # tau has millisecond units; allow f32 relative rounding
        _, large = model.step(zero, initial, torch.tensor([16777216.125], dtype=torch.float64), event=False)
        self.assertEqual(large.elapsed_since_observation_ms.item(), 16777216.125)
        clone = large.clone(); clone.elapsed_since_observation_ms.add_(.125)
        self.assertEqual(large.elapsed_since_observation_ms.item(), 16777216.125)
        self.assertEqual(clone.elapsed_since_observation_ms.item(), 16777216.25)
        state = model.initial(2)._replace(elapsed_since_observation_ms=torch.tensor([5.,7.],dtype=torch.float64))
        reset = state.reset(torch.tensor([True,False]))
        self.assertEqual(reset.elapsed_since_observation_ms.tolist(),[0.,7.])
        self.assertEqual(state.elapsed_since_observation_ms.tolist(),[5.,7.])
        for dt in (float("nan"), float("inf"), -1.):
            with self.assertRaises(ValueError):
                model.step(zero, initial, torch.tensor([dt],dtype=torch.float64))
        maximum = initial._replace(elapsed_since_observation_ms=torch.tensor([9007199254740991.],dtype=torch.float64))
        with self.assertRaisesRegex(ValueError,"HELD_HISTORY_CLOCK"):
            model.step(zero,maximum,torch.tensor([1.],dtype=torch.float64),event=False)
        confidence = zero.clone();confidence[0,6]=.8;confidence[0,22]=1
        _, effective = model.step(confidence,large,torch.tensor([.125],dtype=torch.float64))
        self.assertEqual(effective.elapsed_since_observation_ms.item(),0.)

    def test_heterogeneous_anchor_capture_and_gradients_match_serial(self):
        batch = e.pack(rows(),torch.device("cpu"))
        batched, serial = residual_model(), residual_model()
        p,q = e.forward(batched,batch)
        loss = e.level_loss(p,q,batch)["level"]
        loss.backward()
        separate = []
        for i in range(2):
            one = e.batch_from(batch,[i]); values = e.forward(serial,one)
            separate.append(values)
            (e.level_loss(*values,one)["level"]/2).backward()
        self.close(p,torch.cat([v[0] for v in separate]));self.close(q,torch.cat([v[1] for v in separate]))
        maximum = 0.
        for (name,a),(_,b) in zip(batched.named_parameters(),serial.named_parameters()):
            self.assertIsNotNone(a.grad,name);self.assertIsNotNone(b.grad,name)
            self.close(a.grad,b.grad)
            maximum=max(maximum,float((a.grad-b.grad).abs().max()))
        _,anchors=e.event_forward(batched,batch)
        self.assertEqual(anchors[0].elapsed_since_observation_ms.shape,(2,))
        self.assertEqual(anchors[0].elapsed_since_observation_ms[0].item(),2500.)
        x.write_json(self.directory / "gradient-parity.json",{"maxAbs":maximum,"optimizerUpdates":0})

    def test_new_loader_requires_exact_format_shape_hash_and_preserves_old_format(self):
        model=residual_model(); directory=self.directory / "new"
        manifest=core.export_model(directory,model,core.snapshot(model))
        loaded,_=core.load_model(directory,manifest["weightsSha256"])
        self.assertIsInstance(loaded,core.HeldHistoryObservationFlow)
        self.assertEqual(set(manifest),{"format","featureSchema","hiddenSize","weightsSha256"})
        self.assertEqual(manifest["format"],"affect-held-history-observation-flow-v1")
        self.assertEqual((directory / "weights.f32le").stat().st_size,896*4)
        with self.assertRaises(ValueError):core.load_model(directory,"0"*64)
        raw=(directory / "weights.f32le").read_bytes()
        for label,contents,fmt in (("short",raw[:-4],manifest["format"]),("tail",raw+b"\0\0\0\0",manifest["format"]),
            ("old-label",raw,"affect-held-observation-flow-v1"),("nan",b"\x00\x00\xc0\x7f"+raw[4:],manifest["format"])):
            target=self.directory / label;target.mkdir();sha=x.digest(contents)
            (target / "weights.f32le").write_bytes(contents)
            x.write_json(target / "manifest.json",{**manifest,"format":fmt,"weightsSha256":sha})
            with self.assertRaises(ValueError):core.load_model(target,sha)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(x.data.SEED);old=core.HeldObservationFlow(8)
        old_dir=self.directory / "old";old_manifest=core.export_model(old_dir,old,core.snapshot(old))
        old_loaded,_=core.load_model(old_dir,old_manifest["weightsSha256"])
        self.assertEqual(type(old_loaded),core.HeldObservationFlow)
        # This random tiny export is consumed by the unchanged generic TS checker before training.
        golden=e.golden(loaded,manifest["weightsSha256"],rows()[0])
        x.write_json(directory / "golden.json",golden)
        x.write_json(TEST_ROOT / "mechanism-artifact.json",{"directory":str(directory),"weightsSha256":manifest["weightsSha256"],
            "goldenFrames":len(golden["frames"]),"optimizerUpdates":0})

    def test_pin_and_quality_role_wiring_fail_closed_without_old_model_load(self):
        path=self.directory / "fixture.json";path.write_bytes(b"{}\n")
        with self.assertRaisesRegex(ValueError,"PINNED_BYTES_CHANGED"):x.pinned_bytes(path,"0"*64)
        with self.assertRaisesRegex(ValueError,"ROOTS_NOT_DISJOINT"):x.independent_roots(self.directory,self.directory)
        frozen=x.plan("cpu")
        self.assertEqual(json.loads(x.canonical(frozen)),frozen)
        self.assertEqual((frozen["totalUpdates"],frozen["maxSeconds"],frozen["parameterCounts"]["H"]),(432,600,1130432))
        def item(v):return {"dev":{c:{"objective":{"level":v,"event":v,"quiet":v},"raw7NoiseTwinMse":v} for c in ("A","B")},
                            "originalResponseContext":{"fixture":v}}
        new,baselines=item(.5),{a:item(v) for a,v in (("F",1.),("O",2.),("E",3.))}
        with mock.patch.object(e,"quality_decision",return_value={"qualityPass":False}) as decision:
            result=x.quality(new,baselines)
        supplied=decision.call_args.args[0]
        self.assertIs(supplied["F"],new);self.assertIs(supplied["O"],baselines["O"]);self.assertIs(supplied["E"],baselines["E"])
        self.assertFalse(result["qualityPass"])
        self.assertEqual(result["oldFComparisonDiagnosticOnly"]["A"]["level"]["difference"],-.5)


class Learning(Case):
    def test_once_four_real_updates_checkpoint_and_actual_fresh_cpu(self):
        budget=e.begin_updates(TEST_ROOT,4)
        frozen={**x.plan("cpu"),"hiddenSizes":{"H":8},"parameterCounts":{"H":896},"epochs":4,
            "selectionEpochs":[2,4],"batchSize":2,"updatesPerArm":4,"totalUpdates":4,
            "eventExposuresPerArm":96,"supervisedEventExposuresPerArm":80,"authorTiny":True}
        train,dev=rows(),rows(9101)
        e.freeze_inputs(self.directory,{"train-B":train,"dev-A":dev,"dev-B":copy.deepcopy(dev)},epochs=4,tiny=True)
        x.write_json(self.directory / "run-plan.json",frozen)
        report,_=x.train_candidate(self.directory,frozen,torch.device("cpu"),e.pack(train,torch.device("cpu")),
            e.pack(dev,torch.device("cpu")),time.monotonic()+120,budget)
        self.assertEqual((budget["attempted"],budget["completed"],budget["inflight"]),(4,4,None))
        self.assertEqual((ACTUAL["attempted"],ACTUAL["completed"],ACTUAL["inflight"]),(4,4,None))
        self.assertTrue(report["allTrainableGroupsHadGradient"]);self.assertTrue(report["updateScopeValid"])
        updates=[json.loads(line) for line in (self.directory / "H-updates.jsonl").read_text().splitlines()]
        gradients=[v["gradientMaxAbs"] for v in updates if v["phase"]=="BEFORE_OPTIMIZER"]
        self.assertGreater(gradients[0]["history_U"],0)
        for name in ("history_V","history_dt","history_bias"):
            self.assertEqual(gradients[0][name],0.)
            self.assertTrue(any(g[name]>0 for g in gradients[1:]),name)
        selected=min((v for v in report["trainingCurve"] if "devA" in v),key=lambda v:(v["devA"]["level"],v["epoch"]))
        self.assertEqual(report["selectedEpoch"],selected["epoch"])
        x.write_json(self.directory / "tiny-fixture.json",{"qualification":"SYNTHETIC_H8_FOUR_REAL_STEPS",
            "frozen":frozen,"report":report,"rows":dev,"launcherPid":os.getpid()})
        with (self.directory / "cold.stdout.log").open("xb") as out,(self.directory / "cold.stderr.log").open("xb") as err:
            child=subprocess.run([sys.executable,"-I","-B",str(Path(__file__)),"--phase","cold","--evidence-root",str(TEST_ROOT),
                "--fixture",str(self.directory)],stdout=out,stderr=err,stdin=subprocess.DEVNULL,timeout=120,check=False)
        self.assertEqual(child.returncode,0,(self.directory / "cold.stderr.log").read_text())
        cold=x.read_json(self.directory / "reload-report.json")
        self.assertTrue(cold["pass"]);self.assertNotEqual(cold["pid"],os.getpid());self.assertEqual(cold["goldenFrames"],16)
        with self.assertRaises(FileExistsError):e.begin_updates(TEST_ROOT,4)
        x.write_json(TEST_ROOT / "trained-artifact.json",{"directory":str(self.directory / "H"),
            "weightsSha256":report["weightsSha256"],"report":report,"cold":cold,"actualOptimizer":ACTUAL})


def main():
    global TEST_ROOT
    parser=argparse.ArgumentParser();parser.add_argument("--phase",choices=("mechanisms","learn","cold"),required=True)
    parser.add_argument("--evidence-root",required=True);parser.add_argument("--fixture")
    args=parser.parse_args();TEST_ROOT=Path(args.evidence_root).resolve()
    x.check_temp_binding();x.require((TEST_ROOT / "INDEX.json").is_file(),"INDEX_BEFORE_EXECUTION")
    x.require(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","AUTHOR_CPU_ONLY")
    e.configure("cpu",x.data.SEED)
    original_init=core.HeldObservationFlow.__init__
    def only_h8(self,hidden):
        x.require(hidden==8,"AUTHOR_H8_ONLY");return original_init(self,hidden)
    original_step=torch.optim.Adam.step
    def guarded_step(self,*a,**k):
        x.require(args.phase=="learn" and ACTUAL["attempted"]<4 and ACTUAL["inflight"] is None,"AUTHOR_STEP_CAP_OR_UNKNOWN")
        ACTUAL["attempted"]+=1;ACTUAL["inflight"]=ACTUAL["attempted"]
        with (TEST_ROOT / "actual-optimizer.jsonl").open("ab") as stream:x.progress(stream,{"phase":"BEFORE",**ACTUAL})
        result=original_step(self,*a,**k)
        ACTUAL["completed"]+=1;ACTUAL["inflight"]=None
        with (TEST_ROOT / "actual-optimizer.jsonl").open("ab") as stream:x.progress(stream,{"phase":"AFTER",**ACTUAL})
        return result
    with mock.patch.object(core.HeldObservationFlow,"__init__",only_h8),mock.patch.object(torch.optim.Adam,"step",guarded_step),\
         mock.patch.object(core.EquilibriumGRU,"__init__",side_effect=AssertionError("NO_OLD_EO_MODEL")):
        if args.phase=="cold":
            directory=Path(args.fixture).resolve();value=x.read_json(directory / "tiny-fixture.json")
            x.require(value["qualification"]=="SYNTHETIC_H8_FOUR_REAL_STEPS" and value["frozen"]["hiddenSizes"]=={"H":8},"TINY_ONLY")
            x.cold_reload(directory,value["frozen"],value["report"],value["rows"],time.monotonic()+90,value["launcherPid"])
            x.require(ACTUAL["completed"]==0 and not torch.cuda.is_initialized(),"COLD_ZERO_UPDATES")
            return
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(Mechanisms if args.phase=="mechanisms" else Learning)
        started=time.monotonic();result=unittest.TextTestRunner(verbosity=2).run(suite)
        x.write_json(TEST_ROOT / (args.phase+"-result.json"),{"phase":args.phase,"testsRun":result.testsRun,
            "failures":len(result.failures),"errors":len(result.errors),"pass":result.wasSuccessful(),
            "actualOptimizer":ACTUAL,"cudaInitialized":torch.cuda.is_initialized(),"elapsedSeconds":time.monotonic()-started,
            "sourceSha256":x.source_hashes(),"formalH600":"NOT_RUN"})
        if not result.wasSuccessful():raise SystemExit(1)


if __name__=="__main__":main()
