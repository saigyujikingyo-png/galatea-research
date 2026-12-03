"""Synthetic CPU forward/gradient/serialization only; never creates an optimizer."""
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_n2_units_test_train", HERE / "train.py")
T = importlib.util.module_from_spec(spec); sys.modules[spec.name] = T; spec.loader.exec_module(T)
M, U = T.M, T.M.U

def config(units=False, identity=False):
    return {"hidden": 3, "projection": 4, "layers": 2, "gainMode": "learned",
            "sourceVersions": {g: "synthetic-" + g for g in M.GROUPS}, "e64Binding": None,
            **({"inputUnits": M.INPUT_UNITS} if units else {}),
            **({"measurementProfile": M.MEASUREMENT_PROFILE} if identity else {})}

def event(at=1000, age=0, seq=None):
    return {"arrivalMs": at, "externalStimulus": True, "groups": {"B12": {
        "sourceVersion": "synthetic-B12", "values": [12, 6, -24, 3, -32, 5, 10, -5, 4, .8, .2, 6],
        "mask": [True, False, True, True, True, False, True, True, True, True, True, True], "ageMs": age,
        **({"measurement": {"sourceEpoch": "synthetic-epoch", "sampleSeq": seq}} if seq is not None else {})}}}

def scene():
    points = [{"asOfMs": at, "phase": "original", "labels": {h: {"y": i % 2, "status": "known", "targetRef": "t"}
              for i, h in enumerate(M.HEADS)}} for at in [1000, 2000]]
    return {"sceneId": "synthetic", "familyId": "synthetic-family", "startMs": 1000, "endMs": 2000,
            "events": [{"recordRef": "e1", **event(1000, 0, 1)}, {"recordRef": "e2", **event(2000, 1000, 1)}], "points": points}

class InputUnitsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.guard = patch.object(torch.optim.Adam, "__init__", side_effect=AssertionError("NO_OPTIMIZER"))
        self.guard.start(); self.addCleanup(self.guard.stop)

    def test_fixed_units_mask_zero_and_no_clip(self):
        g = event()["groups"]["B12"]
        expected = [1, 0, -2, .25, -.8, 0, 2, -1, 2, .8, .2, 1]
        self.assertEqual(U.scale_masked_values("B12", g["values"], g["mask"]), expected)
        for group, n in M.GROUPS.items():
            if group != "B12": self.assertEqual(U.scale_masked_values(group, [-30]*n, [True]*n), [-30]*n)
        self.assertEqual(U.scale_masked_values("B12", [240]*12, [True]*12)[0], 20)
        with self.assertRaises(ValueError): U.scale_masked_values("B12", [float("nan")]*12, [False]*12)

    def test_default_encoding_exact_and_age_unchanged(self):
        for age in (None, 0, 31000):
            g = event(age=age)["groups"]["B12"]
            old = [v if m else 0.0 for v, m in zip(g["values"], g["mask"])] + [float(m) for m in g["mask"]] + [M.phi(age) if age is not None else 0.0, float(age is not None)]
            self.assertEqual(M.encode_group(g), old)
            self.assertEqual(M.encode_group(g, name="B12", input_units=M.INPUT_UNITS)[12:], old[12:])

    def test_shared_init_exact_and_no_new_parameters(self):
        torch.manual_seed(61); raw = M.LiveN2(config())
        torch.manual_seed(61); units = M.LiveN2(config(True))
        self.assertEqual(M.native_bytes(raw), M.native_bytes(units))
        self.assertEqual(list(raw.named_parameters())[0][0], list(units.named_parameters())[0][0])
        self.assertEqual(sum(p.numel() for p in raw.parameters()), sum(p.numel() for p in units.parameters()))
        for name, value in raw.state_dict().items(): self.assertTrue(torch.equal(value, units.state_dict()[name]), name)

    def test_actual_forward_and_all_parameter_gradients_equal_manual_scaled_input(self):
        torch.manual_seed(71); raw = M.LiveN2(config()).double()
        torch.manual_seed(71); units = M.LiveN2(config(True)).double()
        e = event(); manual = copy.deepcopy(e)
        manual["groups"]["B12"]["values"] = [1, 0, -2, .25, -.8, 0, 2, -1, 2, .8, .2, 1]
        rs, ro, _ = raw.read(raw.start(1000), 1500, [manual])
        us, uo, _ = units.read(units.start(1000), 1500, [e])
        self.assertTrue(torch.equal(rs.hidden[-1], us.hidden[-1]))
        self.assertTrue(torch.equal(ro["probabilities"], uo["probabilities"]))
        ro["probabilities"].square().sum().backward(); uo["probabilities"].square().sum().backward()
        rg = dict(raw.named_parameters())
        for name, p in units.named_parameters():
            if p.grad is None: self.assertIsNone(rg[name].grad, name)
            else: self.assertTrue(torch.equal(p.grad, rg[name].grad), name)
        self.assertGreater(float(units.groups["B12"].gainProjection.grad.norm()), 0)

    def test_measurement_profile_is_orthogonal_and_duplicate_keeps_clocks(self):
        model = M.LiveN2(config(True, True)).double()
        first, _, _ = model.read(model.start(1000), 1000, [event(1000, 0, 1)])
        dup, _, _ = model.read(first, 2000, [event(2000, 1000, 1)])
        query, _, _ = model.read(first, 2000, [])
        self.assertTrue(torch.equal(dup.hidden[-1], query.hidden[-1])); self.assertEqual(dup.last_event_ms, 1000)
        self.assertEqual(dup.measurement_reports[0]["status"], "duplicate")
        raw_steps = T.compile_scene(scene(), measurement_profile=M.MEASUREMENT_PROFILE)
        unit_steps = T.compile_scene(scene(), measurement_profile=M.MEASUREMENT_PROFILE, input_units=M.INPUT_UNITS)
        self.assertEqual(raw_steps["measurementReports"], unit_steps["measurementReports"])
        self.assertEqual([len(x["events"]) for x in raw_steps["steps"]], [1, 0])
        encoded = unit_steps["steps"][0]["events"][0]["groups"]["B12"]
        self.assertEqual(encoded, M.encode_group(event()["groups"]["B12"], name="B12", input_units=M.INPUT_UNITS))

    def test_cold_native_and_checkpoint_retain_units_without_weight_change(self):
        model = M.LiveN2(config(True, True)); arm = {"id": "synthetic-unit", "kind": "n2", "hidden": 3, "projection": 4, "layers": 2,
                "gainMode": "learned", "tauInitMs": 30000, "measurementProfile": M.MEASUREMENT_PROFILE, "inputUnits": M.INPUT_UNITS}
        manifest = {k: model.config[k] for k in ("sourceVersions", "e64Binding", "measurementProfile")}
        root = Path(tempfile.mkdtemp(prefix="n2-input-units-"))
        print("RETAINED_SYNTHETIC_INPUT_UNITS: " + str(root))
        native = root/"native"; pin = M.export_native(native, model)
        mf = json.loads((native/"manifest.json").read_text()); data = (native/"weights.f32").read_bytes()
        cold = M.load_native(mf, data, pin["weightsSha256"])
        self.assertEqual(cold.config["inputUnits"], M.INPUT_UNITS); self.assertEqual(M.native_bytes(cold), data)
        T.save_checkpoint(root/"checkpoint.pt", model, arm, manifest)
        restored = T.load_checkpoint(root/"checkpoint.pt", T.sha256(root/"checkpoint.pt"))
        self.assertEqual(restored.config["inputUnits"], M.INPUT_UNITS)
        self.assertEqual(M.native_bytes(restored), data)

    def test_public_parity_cli_accepts_profile_with_original_synthetic_sample_ordinals(self):
        sp = importlib.util.spec_from_file_location("_input_units_public_parity", HERE/"parity.py")
        parity = importlib.util.module_from_spec(sp); sp.loader.exec_module(parity)
        old = parity.traces_for(config())
        digest = hashlib.sha256(json.dumps(old, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(digest, "32d5f77b028d3c92bf89b2ee9d2da0e2b320efee283c01efd379e4b8945001f0")
        identified = parity.traces_for(config(True, True))
        original = identified[1]["calls"][0]["events"]
        repeated = [c["events"][0] for c in identified[2]["calls"] if c["events"]]
        self.assertEqual(original, repeated)
        for name in ("B12", "D6"):
            ids = [e["groups"][name]["measurement"] for e in original if name in e["groups"]]
            self.assertEqual([x["sampleSeq"] for x in ids], list(range(1, len(ids)+1)))
            self.assertEqual({x["sourceEpoch"] for x in ids}, {"synthetic-parity-"+name})
        root = Path(tempfile.mkdtemp(prefix="n2-units-public-cli-"))
        print("RETAINED_SYNTHETIC_PUBLIC_PARITY: " + str(root))
        node = shutil.which("node"); self.assertIsNotNone(node)
        artifacts = []
        for units in (False, True):
            directory = root/("units" if units else "raw")
            torch.manual_seed(97); model = M.LiveN2(config(units, True)); info = M.export_native(directory, model)
            artifacts.append({"id": directory.name, "manifestPath": str(directory/"manifest.json"),
                "manifestSha256": info["manifestSha256"], "weightsPath": str(directory/"weights.f32"), "weightsSha256": info["weightsSha256"]})
        source = HERE.parent.parent
        inputs = {"format": "affect-live-n2-parity-inputs-v1", "sourceSha256": parity.source_pins(source),
            "runtime": {"python": __import__("platform").python_version(), "torch": torch.__version__,
                        "node": subprocess.check_output([node, "--version"], text=True).strip()}, "artifacts": artifacts}
        request = root/"inputs.json"; request.write_text(json.dumps(inputs), encoding="utf8")
        env = os.environ.copy(); env.update({k: str(root) for k in ("TEMP", "TMP", "TMPDIR")})
        env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        command = [sys.executable, "-B", str(HERE/"parity.py"), "--source-root", str(source), "--inputs", str(request),
                   "--inputs-sha256", hashlib.sha256(request.read_bytes()).hexdigest(), "--node", node, "--output", str(root/"result")]
        with (root/"stdout.log").open("xb") as out, (root/"stderr.log").open("xb") as err:
            child = subprocess.Popen(command, env=env, stdout=out, stderr=err)
            try: code = child.wait(timeout=120)
            except subprocess.TimeoutExpired: child.kill(); child.wait(timeout=10); raise
        self.assertEqual(code, 0, str(root))
        result = json.loads((root/"result/result.json").read_text(encoding="utf8"))
        self.assertEqual(result["status"], "PASS")
        # A Windows venv launcher can own a different PID from its Python child.
        # Its waited exit and the canonical CLI's own Node identity are separate evidence.
        self.assertIs(type(result["pid"]), int); self.assertGreater(result["pid"], 0)
        self.assertTrue(result["childReaped"]); self.assertEqual(result["child"]["exitCode"], 0)
        self.assertEqual(result["child"]["pid"], result["child"]["reportedPid"])
        (root/"entry-settlement.json").write_text(json.dumps({"launcherPid": child.pid,
            "pythonReportedPid": result["pid"], "launcherExitCode": code,
            "pidEqualityClaimed": False, "ownedNodeReaped": result["childReaped"]}), encoding="utf8")
        self.assertEqual(len(result["artifacts"]), 2)

    def test_invalid_units_refuse_and_gain_comparisons_do_not_mix_profiles(self):
        for value in (None, "raw-v1", "physical-units-v2"):
            with self.assertRaises(ValueError): M.validate_config({**config(), "inputUnits": value})
        with self.assertRaises(ValueError): T.compile_scene(scene(), True, input_units=M.INPUT_UNITS)
        arm = {"id": "a", "kind": "n2", "hidden": 3, "projection": 4, "layers": 2, "tauInitMs": 30000, "gainMode": "learned", "inputUnits": M.INPUT_UNITS}
        other = {**arm, "id": "b", "gainMode": "fixed"}; other.pop("inputUnits")
        self.assertEqual(T.comparisons([{"arm": arm, "seed": 1}, {"arm": other, "seed": 1}]), [])

if __name__ == "__main__": unittest.main()
