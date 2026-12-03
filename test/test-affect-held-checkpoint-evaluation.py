"""Synthetic-only checkpoint evaluation fixtures; zero optimizer construction/steps."""
from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research/affect-held-flow-learning-1/checkpoint_evaluation.py"
_spec = importlib.util.spec_from_file_location("checkpoint_evaluation_test_subject",SOURCE)
c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c)
e,torch = c.e,c.torch
TEST_ROOT = None
GUARDS = {"optimizerConstructions":0,"optimizerSteps":0,"outsideFixtureBinaryAccess":0}


def create_fixture(root):
    root.mkdir();(root / "run").mkdir()
    rows = {"train-B":[e.data.trajectory(6000,r,"B") for r in (0,1)],
            "dev-A":[e.data.trajectory(6024,r,"A") for r in (0,1)],
            "dev-B":[e.data.trajectory(6024,r,"B") for r in (0,1)],
            "probabilityMean":[e.data.probe(6024,d,"primed-step") for d in (1,-1)],
            "history":[e.data.probe(6024,d,"history") for d in (1,-1)],
            "sparse":[e.data.probe(6024,d,"sparse-step") for d in (1,-1)]}
    rows["bernoulli"] = copy.deepcopy(rows["probabilityMean"])
    for row in rows["bernoulli"]:row.update(noiseReplica=0,noiseSeedSha256="0"*64)
    scope = "SYNTHETIC_DECLARATIONS_NO_LEARNING_NOT_FORMAL_INPUTS"
    files,inputs = {},{}
    for name,values in rows.items():
        path = root / "run" / (name+".jsonl")
        with path.open("xb") as handle:
            for row in values:handle.write(e.canonical(row)+b"\n")
        sha = e.file_digest(path);inputs[name] = [len(values),sha]
        files[name] = {"rowCount":len(values),"sha256":sha,"identities":[c.identity(r) for r in values],
                       "rowSha256":[e.digest(e.canonical(r)) for r in values]}
    plan = {"scope":scope,"epochs":72,"updatesPerArm":432,"totalUpdates":1296,"sourceSha256":e.source_hashes()}
    plan_sha = e.digest(e.canonical(plan))
    selected,training = {},{}
    for arm,size in (("F",8),("O",8),("E",16)):
        model = e.fresh_model(arm,size)
        directory = root / "run" / arm
        manifest = e.export_model(directory,model,e.snapshot(model))
        tensors = {"parameter/"+n:p.detach().clone() for n,p in model.named_parameters()}
        for name,p in model.named_parameters():
            # Explicit declarations only: no optimizer exists and no learning occurred.
            tensors["adam/"+name+"/step"] = torch.tensor(432.)
            tensors["adam/"+name+"/exp_avg"] = torch.zeros_like(p)
            tensors["adam/"+name+"/exp_avg_sq"] = torch.zeros_like(p)
        e.write_checkpoint(directory,{"tensors":tensors,"epoch":72,"planSha256":plan_sha,
            "cpuRngHex":bytes(torch.get_rng_state().tolist()).hex(),"cudaRngHex":{}},manifest["weightsSha256"])
        predicted = e.rollout(model,e.pack(rows["dev-A"],torch.device("cpu")))
        for name in ("selected-device-reference.json","cpu-reference.json"):
            e.write_json(directory / name,c.prediction_payload(predicted,manifest["weightsSha256"],fixtureScope=scope))
        selected[arm] = {"hidden":size,"format":manifest["format"],"weights":manifest["weightsSha256"],
            **{key:e.file_digest(directory / name) for key,name in (("checkpoint","checkpoint.f32le"),("manifestJson","manifest.json"),
                 ("checkpointJson","checkpoint.json"),("gpuReference","selected-device-reference.json"),("cpuReference","cpu-reference.json"))}}
        training[arm] = {"scope":scope,"selectedEpoch":72,"updates":432,"weightsSha256":manifest["weightsSha256"],
            "allTrainableGroupsHadGradient":True,"updateScopeValid":True,"parityPassed":True,"actualFixtureOptimizerUpdates":0}
    e.write_json(root / "ROOT-RESULT.json",{"scope":scope,"originalStatusDeclaration":"FAILED_OR_UNKNOWN"})
    e.write_json(root / "run/failure.json",{"scope":scope,"status":"FAILED_OR_UNKNOWN"})
    e.write_json(root / "run/run-plan.json",plan)
    e.write_json(root / "run/input-manifest.json",{"scope":scope,"authorTiny":False,"files":files})
    e.write_json(root / "run/training-evidence.json",{"scope":scope,"arms":training,"datasets":files,
        "budget":{"attempted":1296,"cap":1296,"completed":1296,"inflight":None},"actualFixtureOptimizerUpdates":0})
    e.write_json(root / "run/evaluation-progress.jsonl",{"scope":scope,"completedCountsAreNotPredictions":True})
    receipts = {name:e.file_digest(root / name) for name in c.RECEIPTS}
    contract = {"scope":scope,"selected":selected,"inputs":inputs,"receipts":receipts,"originalPlan":plan_sha,
                "actualOptimizerUpdates":0,"formalCliOverrides":"NONE_TEST_INTERNAL_PATCH_ONLY"}
    e.write_json(root / "fixture-contract.json",contract)
    return rows,contract


@contextlib.contextmanager
def fixture_contract(contract):
    with contextlib.ExitStack() as stack:
        for name,key in (("SELECTED","selected"),("INPUTS","inputs"),("RECEIPTS","receipts"),("ORIGINAL_PLAN","originalPlan")):
            stack.enter_context(mock.patch.object(c,name,contract[key]))
        # Fixed formal identity coverage is unchanged; these two-row fixtures are explicitly not that dataset.
        stack.enter_context(mock.patch.object(e,"input_coverage",side_effect=lambda rows:{k:len(v)==contract["inputs"][k][0] for k,v in rows.items()}))
        yield


def hashes(root):
    return {p.relative_to(root).as_posix():e.file_digest(p) for p in root.rglob("*") if p.is_file()}


class CheckpointEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = TEST_ROOT / "synthetic-original"
        cls.rows,cls.contract = create_fixture(cls.fixture)
        cls.original_hashes = hashes(cls.fixture)

    def setUp(self):
        self.directory = TEST_ROOT / self._testMethodName
        self.directory.mkdir();(self.directory / "temp").mkdir()
        e.write_json(self.directory / "INDEX.json",{"scope":"SYNTHETIC_ONLY_ZERO_UPDATES","test":self.id()})

    def tearDown(self):
        self.assertEqual(hashes(self.fixture),self.original_hashes,"synthetic original must remain untouched")

    def test_fixed_cli_disjoint_paths_exclusive_run_and_270_300_boundary(self):
        self.assertEqual((c.WORK_SECONDS,c.TOTAL_SECONDS),(270,300))
        self.assertEqual(c.remaining(370,369.999),370-369.999)
        with self.assertRaises(ValueError):c.remaining(370,370)
        self.assertEqual(c.remaining(400,370),30)
        with self.assertRaises(ValueError):c.remaining(400,400)
        for destination in (self.fixture,self.fixture / "nested",self.fixture.parent):
            with self.assertRaises(ValueError):c.disjoint_paths(self.fixture,destination)
        new = self.directory / "new-run"
        _,_,index = c.setup_run(self.fixture,new,time.monotonic())
        self.assertEqual(index["hardDeadline"]-index["workDeadline"],30)
        self.assertEqual(index["device"],"cuda:0")
        with self.assertRaises(FileExistsError):c.setup_run(self.fixture,new,time.monotonic())
        source = SOURCE.read_text(encoding="utf-8")
        self.assertNotIn('add_argument("--profile"',source);self.assertNotIn('add_argument("--fixture"',source)

    def test_real_tiny_loader_pins_persisted_shapes_and_tamper_rejection(self):
        with fixture_contract(self.contract):
            rows,validation = c.validate_original(self.fixture,time.monotonic()+30)
            self.assertEqual(set(rows),set(c.INPUTS));self.assertEqual(validation["newOptimizerUpdates"],0)
            for arm in c.ARMS:
                model,binding = c.load_selected(self.fixture,arm,time.monotonic()+30)
                self.assertIn(model.hidden_size,(8,16));self.assertTrue(binding["checkpointBinding"])
                self.assertFalse(any(p.requires_grad for p in model.parameters()))
                refs,reuse = c.references(self.fixture,arm,rows["dev-A"])
                self.assertEqual(reuse["provenance"],"REUSED_PERSISTED");self.assertEqual(reuse["newForwardCalls"],0)
                self.assertEqual(reuse["scalarCount"],3552)
                payload = c.prediction_payload(refs["gpu"],c.SELECTED[arm]["weights"])
                payload["eventPredictions"].pop()
                with self.assertRaises(ValueError):c.prediction_tensors(payload,rows["dev-A"],c.SELECTED[arm]["weights"])
            with self.assertRaises(ValueError):c.pinned_json(self.fixture / "run/F/manifest.json","0"*64)
            wrong = copy.deepcopy(self.contract["selected"]);wrong["F"]["weights"]="0"*64
            with mock.patch.object(c,"SELECTED",wrong):
                with self.assertRaises(ValueError):c.load_selected(self.fixture,"F",time.monotonic()+30)
            truncated = self.directory / "truncated-reference.json"
            truncated.write_bytes(b'{"weightsSha256":')
            with self.assertRaises(json.JSONDecodeError):c.pinned_json(truncated,e.file_digest(truncated))

    def test_finished_batch_persists_across_cooperative_cutoff_without_next_batch(self):
        with fixture_contract(self.contract):
            model,_ = c.load_selected(self.fixture,"F",time.monotonic()+30)
            rows = self.rows["dev-B"];packed = e.pack(rows,torch.device("cpu"))
            original_rollout = e.rollout
            calls = []
            clock = [0.]
            def rollover(*args,**kwargs):
                result = original_rollout(*args,**{**kwargs,"deadline":None})
                calls.append(True);clock[0]=271.
                return result
            with (self.directory / "progress.jsonl").open("xb") as stream:
                with mock.patch.object(e,"rollout",side_effect=rollover),mock.patch.object(c.time,"monotonic",side_effect=lambda:clock[0]):
                    with self.assertRaisesRegex(ValueError,"ANALYSIS_DEADLINE"):
                        c.persist_rollout(model,packed,rows,self.directory,"partial/F/dev-B","F","dev-B",270.,stream,batch_size=1)
            self.assertEqual(len(calls),1)
            partial = self.directory / "partial/F/dev-B/batch-0000.json"
            self.assertTrue(partial.is_file())
            progress = [json.loads(line) for line in (self.directory / "progress.jsonl").read_text().splitlines()]
            self.assertEqual([v["status"] for v in progress],["INFLIGHT","COMMITTED"])
            self.assertEqual(progress[-1]["sha256"],e.file_digest(partial))
            self.assertFalse((partial.parent / "batch-0001.json").exists())
            with (self.directory / "retry-progress.jsonl").open("xb") as stream:
                with self.assertRaises(FileExistsError):c.persist_rollout(model,packed,rows,self.directory,"partial/F/dev-B","F","dev-B",time.monotonic()+30,stream)

    def test_inflight_failure_and_actual_child_timeout_leave_original_evidence(self):
        with fixture_contract(self.contract):
            model,_=c.load_selected(self.fixture,"F",time.monotonic()+30)
            with (self.directory / "failed-progress.jsonl").open("xb") as stream:
                with mock.patch.object(e,"rollout",side_effect=RuntimeError("SYNTHETIC_FORWARD_FAILURE")):
                    with self.assertRaisesRegex(RuntimeError,"SYNTHETIC_FORWARD_FAILURE"):
                        c.persist_rollout(model,e.pack(self.rows["dev-B"],torch.device("cpu")),self.rows["dev-B"],
                            self.directory,"failed/F/dev-B","F","dev-B",time.monotonic()+30,stream)
            values=[json.loads(line) for line in (self.directory / "failed-progress.jsonl").read_text().splitlines()]
            self.assertEqual([v["status"] for v in values],["INFLIGHT"])
            self.assertFalse(any((self.directory / "failed/F/dev-B").glob("*.json")))
        script=self.directory / "timeout-child.py"
        script.write_text("import pathlib,sys,time\np=pathlib.Path(sys.argv[1])\np.write_text('STARTED')\nprint('partial-output',flush=True)\ntime.sleep(10)\n",encoding="utf-8")
        started=self.directory / "timeout-started.txt"
        with self.assertRaises(subprocess.TimeoutExpired):
            c.run_child([sys.executable,"-I","-B",str(script),str(started)],self.directory,"timeout",time.monotonic()+2,c.child_environment(self.directory,cpu=True))
        self.assertEqual(started.read_text(),"STARTED")
        self.assertIn("partial-output",(self.directory / "timeout.stdout.log").read_text())

    def test_tiny_cpu_orchestration_fresh_child_and_missing_proofs_never_pass(self):
        with fixture_contract(self.contract):
            # Exercise the GPU orchestration on CPU with two-row fixtures only. Original full metrics are NOT_RUN.
            declared = {"scope":"SYNTHETIC_DECLARATIONS_NOT_ORIGINAL_QUALITY","qualityPass":True}
            with mock.patch.object(e,"summarize",return_value={"scope":"SYNTHETIC_DECLARATIONS"}),mock.patch.object(e,"quality_decision",return_value=declared):
                gpu=c.gpu_evaluate(self.fixture,self.directory,self.rows,time.monotonic()+60,torch.device("cpu"))
            e.write_json(self.directory / "fixture-gpu-report.json",gpu)
            command=[sys.executable,"-X","utf8","-I","-B",str(Path(__file__).resolve()),"_fixture-cold",
                     "--fixture-dir",str(self.fixture),"--run-dir",str(self.directory),"--parent-pid",str(os.getpid())]
            c.run_child(command,self.directory,"fresh-cpu",time.monotonic()+45,c.child_environment(self.directory,cpu=True))
            cold=e.read_json(self.directory / "fixture-cold-report.json")
            self.assertNotEqual(cold["pid"],os.getpid());self.assertTrue(cold["freshProcess"])
            self.assertTrue(cold["pass"]);self.assertFalse(cold["cudaInitialized"])
            checks=c.completion_checks(self.directory,gpu,cold)
            self.assertTrue(checks["coveragePass"] and checks["numericalPass"])
            self.assertEqual(checks["newGpuBatchStepCalls"],2865)
            self.assertEqual(checks["newCpuBatchStepCalls"],381)
            for arm in c.ARMS:
                self.assertEqual(gpu["reused"][arm]["newForwardCalls"],0)
                self.assertEqual(set(gpu["forwards"][arm]),set(c.NEW_SPLITS))
                self.assertEqual(set(cold["arms"][arm]["comparisonMaxAbs"]),{"gpu","cpu"})
                self.assertEqual(cold["arms"][arm]["golden"]["frames"],16)
            bad=copy.deepcopy(gpu);del bad["forwards"]["F"]["history"]
            self.assertFalse(c.completion_checks(self.directory,bad,cold)["coveragePass"])
            bad=copy.deepcopy(gpu);bad["quiet"]["F"]["A"]["complete"]=False
            self.assertFalse(c.completion_checks(self.directory,bad,cold)["coveragePass"])
            bad=copy.deepcopy(gpu);bad["forwards"]["F"]["dev-B"][0]["path"]="absent.json"
            self.assertFalse(c.completion_checks(self.directory,bad,cold)["coveragePass"])
            for comparisons in ({},{"gpu":0.}):
                bad=copy.deepcopy(cold);bad["arms"]["F"]["comparisonMaxAbs"]=comparisons
                self.assertFalse(c.completion_checks(self.directory,gpu,bad)["coveragePass"])
            bad=copy.deepcopy(cold);bad["arms"]["F"]["golden"]["complete"]=False
            self.assertFalse(c.completion_checks(self.directory,gpu,bad)["coveragePass"])
            bad=copy.deepcopy(cold);bad["freshProcess"]=False
            self.assertFalse(c.completion_checks(self.directory,gpu,bad)["coveragePass"])
            e.write_json(self.directory / "fixture-pipeline-result.json",{"scope":"TWO_ROW_CPU_FIXTURES_ONLY_NO_FORMAL_METRICS",**checks,
                "freshChild":True,"actualOptimizerUpdates":0,"originalDataOrWeightsRead":False,"formalGpu":"NOT_RUN"})


@contextlib.contextmanager
def no_learning_or_outside_binary(root):
    def denied(key):
        def stop(*args,**kwargs):
            GUARDS[key]+=1
            raise AssertionError("FORBIDDEN_"+key)
        return stop
    original_open=io.open
    def guarded(file,mode="r",*args,**kwargs):
        if isinstance(file,(str,os.PathLike)) and Path(file).suffix == ".f32le":
            if root.resolve() not in Path(file).resolve().parents:
                return denied("outsideFixtureBinaryAccess")()
        return original_open(file,mode,*args,**kwargs)
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(torch.optim.Optimizer,"__init__",side_effect=denied("optimizerConstructions")))
        stack.enter_context(mock.patch.object(torch.optim.Adam,"step",side_effect=denied("optimizerSteps")))
        stack.enter_context(mock.patch.object(io,"open",side_effect=guarded))
        stack.enter_context(mock.patch("builtins.open",side_effect=guarded))
        yield


def main():
    global TEST_ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    run=sub.add_parser("run");run.add_argument("--run-dir",required=True)
    cold=sub.add_parser("_fixture-cold");cold.add_argument("--fixture-dir",required=True);cold.add_argument("--run-dir",required=True)
    cold.add_argument("--parent-pid",required=True,type=int)
    args=parser.parse_args();e.check_temp_binding();e.configure("cpu",123)
    TEST_ROOT=e.external_path(args.run_dir)
    if args.command=="_fixture-cold":
        fixture=e.external_path(args.fixture_dir)
        contract=e.read_json(fixture / "fixture-contract.json")
        e.require(contract["scope"].startswith("SYNTHETIC_DECLARATIONS"),"SYNTHETIC_FIXTURE_ONLY")
        with no_learning_or_outside_binary(fixture.parent),fixture_contract(contract):
            rows,_=c.validate_original(fixture,time.monotonic()+30)
            report=c.cold_evaluate(fixture,TEST_ROOT,rows,time.monotonic()+30,args.parent_pid)
        report.update(fixtureScope=contract["scope"],guardCounts=GUARDS,actualOptimizerUpdates=0)
        e.write_json(TEST_ROOT / "fixture-cold-report.json",report)
        print(json.dumps({"freshProcess":True,"pid":os.getpid(),"pass":report["pass"],"guardCounts":GUARDS}));return
    e.require((TEST_ROOT / "INDEX.json").is_file(),"EXTERNAL_INDEX_BEFORE_EXECUTION")
    with no_learning_or_outside_binary(TEST_ROOT):
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CheckpointEvaluation))
    report={"scope":"AUTHOR_SYNTHETIC_FIXTURES_NOT_INDEPENDENT_ACCEPTANCE","testsRun":result.testsRun,
        "failures":len(result.failures),"errors":len(result.errors),"pass":result.wasSuccessful() and not any(GUARDS.values()),
        "guardCounts":GUARDS,"actualOptimizerUpdates":0,"actualOriginalBinaryReads":0,"cudaInitialized":torch.cuda.is_initialized(),
        "analysisSources":c.analysis_sources(),"originalSourceHashes":e.source_hashes(),"H600_H576":"NOT_RUN","GPU":"NOT_RUN",
        "official300SecondRun":"NOT_RUN","originalFullDataMetrics":"NOT_RUN","typescriptParity":"NOT_RUN"}
    e.write_json(TEST_ROOT / "test-result.json",report);print(json.dumps(report))
    if not report["pass"]:raise SystemExit(1)


if __name__=="__main__":
    main()
