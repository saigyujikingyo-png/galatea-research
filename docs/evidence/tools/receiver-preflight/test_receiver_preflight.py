#!/usr/bin/env python3
"""Local tests for receiver_preflight.py (stdlib only, CPU, synthetic data), 2026-11-02.

What runs here: every static check on the R3 fixtures; manifest, profile and batch logic; the gates that must block
the loaders; the report's no-content rule; validation under python -O; and the encoding/collation checks driven
through the receiver's own JsonlChat and collate() under a fake torch and a fake character tokenizer, via injected
test dependencies (which force TEST_ verdicts). Pass the pinned trainer file (train_chat_qlora.py, sha256 12dd2d37...)
as the first argument to drive its real code, executed from its verified bytes; without it a replica of its reader and
collator is used. What cannot run here: the real Nemotron tokenizer, the real Student asset and code digests and the
pinned runtime versions. Those stay NOT_RUN until the target CPU window. The torch build check runs on synthetic
distributions in temporary directories; set TORCH_VERSION_FILE to an authoritative copy of torch/version.py (e.g. the
member read from the PyPI wheel named in the profile) to compare it with the profile's pin as well.
usage: test_receiver_preflight.py [PINNED_TRAINER.py]
"""
import base64
import contextlib
import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import receiver_preflight as R  # noqa: E402

FIX = os.path.join(HERE, "fixtures")
SCRIPT = os.path.join(HERE, "receiver_preflight.py")
TRAINER = sys.argv.pop(1) if len(sys.argv) > 1 and sys.argv[1].endswith(".py") else None


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


PINNED = read_json(os.path.join(HERE, "receiver-profile-S1.json"))
VERSIONS = {k: PINNED["runtime"][k] for k in R.RUNTIME_KEYS}
BUILD = (PINNED["runtime"]["torchBuild"]["version"], "OK")


# ---- fake torch: just enough for the receiver's reader and collator --------------------------------------------
class T1(list):
    def numel(self):
        return len(self)

    def tolist(self):
        return list(self)


class T2:
    def __init__(self, shape, fill):
        self.rows = [[fill] * shape[1] for _ in range(shape[0])]

    def __setitem__(self, key, value):
        row, cols = key
        self.rows[row][cols] = list(value)

    def tolist(self):
        return [list(r) for r in self.rows]


def install_fake_torch():
    torch = types.ModuleType("torch")
    torch.tensor = lambda x, **_: T1(x)
    torch.full = lambda shape, fill, dtype=None: T2(shape, fill)
    torch.long, torch.float64 = "long", "float64"
    torch.no_grad = lambda: (lambda f: f)
    torch.distributed = types.ModuleType("torch.distributed")
    sys.modules["torch"], sys.modules["torch.distributed"] = torch, torch.distributed


class Replica:
    """Used only when the pinned trainer file is not given: its JsonlChat and collate() logic, single-turn subset."""

    class JsonlChat:
        def __init__(self, path, tok, max_tokens):
            self.tok, self.items, self.skipped = tok, [], 0
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        enc = self.encode_messages(row["messages"])
                        if enc[0].numel() > max_tokens:
                            self.skipped += 1
                            continue
                        self.items.append((row, enc))

        def encode_messages(self, msgs):
            prompt = self.tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
            seg = self.tok(prompt, add_special_tokens=False)["input_ids"]
            ans = self.tok(msgs[1]["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
            return T1(seg + ans), T1([-100] * len(seg) + ans)

        def __len__(self):
            return len(self.items)

    @staticmethod
    def collate(samples, pad_id):
        width = max(x.numel() for x, _ in samples)
        ids, labels = T2((len(samples), width), pad_id), T2((len(samples), width), -100)
        for j, (x, y) in enumerate(samples):
            ids[j, : x.numel()] = x
            labels[j, : y.numel()] = y
        return ids, labels


# ---- fake tokenizer: one id per character, the template's special strings as single ids ------------------------
SPECIAL = {"<|im_start|>": 3, "<|im_end|>": 11, "<think>": 12, "</think>": 13}


class FakeTok:
    def __call__(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            hit = next((s for s in SPECIAL if text.startswith(s, i)), None)
            ids.append(SPECIAL[hit] if hit else 1000 + ord(text[i]))
            i += len(hit) if hit else 1
        return {"input_ids": ids}

    def decode(self, ids):
        inv = {v: k for k, v in SPECIAL.items()}
        return "".join(inv.get(i) or chr(i - 1000) for i in ids)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False, **_):
        out = "<|im_start|>system\n<|im_end|>\n"
        for m in msgs:
            body = "<think></think>" + m["content"] if m["role"] == "assistant" else m["content"]
            out += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        return out + ("<|im_start|>assistant\n<think></think>" if add_generation_prompt else "")


class TestDeps:
    """Injected test dependencies: count loader calls; the trainer runs from the bytes run() verified."""

    def __init__(self, trainer=None, versions=None, during=None, on_import=None, build=None):
        self.trainer, self.version_map, self.during, self.on_import = trainer, versions or VERSIONS, during, on_import
        self.build = build or BUILD
        self.calls, self.version_calls, self.data_paths, self.snapshots = [], 0, [], []
        self.build_pins = []

    def torch_build(self, pin):
        self.build_pins.append(pin)
        return self.build

    def versions(self):
        self.version_calls += 1
        if self.during:  # a change to the original files after they were verified
            self.during()
        return dict(self.version_map)

    def load_trainer(self, code, filename):
        self.calls.append("trainer")
        if self.trainer is not None:
            module = self.trainer
        elif TRAINER:
            install_fake_torch()
            module = R.load_trainer(code, filename)  # the real loader, from the verified bytes
        else:
            module = Replica
        seen = self.data_paths

        class Recording(module.JsonlChat):
            def __init__(self, path, tok, max_tokens):
                seen.append(path)
                super().__init__(path, tok, max_tokens)
        return types.SimpleNamespace(JsonlChat=Recording, collate=module.collate)

    def load_tokenizer(self, snapshot, cache):
        self.calls.append("tokenizer")
        if self.on_import:  # what importing transformers would bind at this moment
            self.on_import(cache)
        files = {}
        for root, _, names in os.walk(snapshot):
            for n in names:
                path = os.path.join(root, n)
                with open(path, "rb") as f:
                    files[os.path.relpath(path, snapshot).replace(os.sep, "/")] = (R.sha256(f.read()),
                                                                                    os.access(path, os.W_OK))
        self.snapshots.append((snapshot, files))
        return FakeTok()


def receiver():
    if not TRAINER:
        return Replica
    install_fake_torch()
    with open(TRAINER, "rb") as f:
        return R.load_trainer(f.read(), os.path.basename(TRAINER))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="receiver-preflight-test-")
        # a Student directory of synthetic files, and a profile pinned to them and to the trainer under test
        self.model = os.path.join(self.tmp, "student")
        os.makedirs(self.model)
        profile = copy.deepcopy(PINNED)
        for name in PINNED["student"]["files"]:
            with open(os.path.join(self.model, name), "w", encoding="utf-8") as f:
                f.write("synthetic " + name)
            profile["student"]["files"][name] = R.file_sha256(os.path.join(self.model, name))
        profile["student"]["codeFiles"] = {}  # the synthetic Student directory holds no code
        self.trainer_path = os.path.join(self.tmp, "train_chat_qlora.py")  # a private copy: tests may change it
        if TRAINER:
            shutil.copyfile(TRAINER, self.trainer_path)
        else:
            with open(self.trainer_path, "w", encoding="utf-8") as f:
                f.write("# stands in for the pinned trainer file in identity checks\n")
        profile["trainer"]["sha256"] = R.file_sha256(self.trainer_path)
        self.profile_value = profile
        self.profile = self.write_json("profile.json", profile)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_json(self, name, value):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False)
        return path

    def argv(self, name, *, static=False, fixture=True, profile=None, manifest=None, data=None, split="train",
             out=None):
        argv = ["--profile", profile or self.profile, "--data", data or os.path.join(FIX, name + ".jsonl"),
                "--manifest", manifest or os.path.join(FIX, name + ".manifest.json"),
                "--out", out or os.path.join(self.tmp, "report.json"), "--split", split]
        argv += ["--static-only"] if static else ["--trainer", self.trainer_path, "--model-dir", self.model]
        return argv + (["--fixture"] if fixture else [])

    def args(self, name, **kw):
        return R.parse_args(self.argv(name, **kw))

    def run_r(self, name, deps=None, **kw):
        self.deps = deps or TestDeps()
        return R.run(self.args(name, **kw), deps=self.deps)

    def strict_manifest(self, name):
        """The manifest an export would give: counts, digests and totals filled from a first (test) run."""
        first = self.run_r(name)
        m = read_json(os.path.join(FIX, name + ".manifest.json"))
        for row, got in zip(m["rows"], first["rows"]):
            row.update({k: got[k] for k in R.COUNTED})
        m["totals"] = {"rows": len(m["rows"]), **first["collate"]["totals"]}
        return m


class StaticFixtures(Base):
    def test_expected_static_outcomes(self):
        expected = read_json(os.path.join(FIX, "expected.json"))
        for name, want in expected.items():
            with self.subTest(fixture=name):
                rep = R.run(self.args(name, static=True))
                self.assertEqual(rep["verdict"], "FIXTURE_" + want["static"])
                self.assertFalse(rep["receiverAcceptance"])
                if "codes" in want:
                    self.assertEqual(rep["rows"][0]["codes"], sorted(want["codes"]))
                    self.assertEqual(rep["exitCode"], 1)
                else:
                    self.assertEqual(rep["exitCode"], 4)

    def test_file_binding(self):
        with open(os.path.join(FIX, "positive4.jsonl"), "rb") as f:
            data = f.read()
        path = os.path.join(self.tmp, "tampered.jsonl")
        with open(path, "wb") as f:
            f.write(data.replace("在干嘛".encode("utf-8"), "在干吗".encode("utf-8")))
        rep = R.run(self.args("positive4", static=True, data=path))
        self.assertIn("FILE_SHA256_MISMATCH", rep["fileCodes"])
        self.assertEqual(rep["rows"][0]["codes"], ["MESSAGES_DIGEST_MISMATCH"])
        self.assertEqual(rep["exitCode"], 1)

    def test_row_count(self):
        m = read_json(os.path.join(FIX, "positive4.manifest.json"))
        m["rows"], m["file"]["rows"] = m["rows"][:3], 3
        rep = R.run(self.args("positive4", static=True, manifest=self.write_json("m.json", m)))
        self.assertIn("ROW_COUNT_MISMATCH", rep["fileCodes"])

    def test_counts_required_outside_fixture(self):
        with self.assertRaises(R.EnvironmentProblem) as e:
            R.run(self.args("positive4", static=True, fixture=False))
        self.assertEqual(e.exception.code, "MANIFEST_COUNTS_REQUIRED")

    def test_profile_guard(self):
        for path, value in ((("authority", "trainingReady"), True), (("gate", "maxSequenceTokens"), 999999),
                            (("gate", "maxSequenceTokens"), 2048.0), (("batch", "globalBatch"), True),
                            (("runtime", "torchBuild"), None)):
            with self.subTest(field=path, value=value):
                p = copy.deepcopy(self.profile_value)
                p[path[0]][path[1]] = value
                with self.assertRaises(R.EnvironmentProblem) as e:
                    R.run(self.args("positive4", static=True, profile=self.write_json("bad.json", p)))
                self.assertEqual(e.exception.code, "PROFILE_INVALID")


class NoContentInReport(Base):
    MARKER = "SYNTHETIC_PRIVATE_MARKER_7f3a"

    def test_manifest_source_only_as_digest(self):
        m = read_json(os.path.join(FIX, "positive4.manifest.json"))
        m["source"] = {"kind": "SYNTHETIC_FIXTURE", "note": self.MARKER}
        out = os.path.join(self.tmp, "r.json")
        R.main(self.argv("positive4", static=True, manifest=self.write_json("m.json", m), out=out))
        with open(out, encoding="utf-8") as f:
            text = f.read()
        self.assertNotIn(self.MARKER, text)
        self.assertEqual(json.loads(text)["manifest"]["sourceDigest"], R.sha256(R.canonical(m["source"])))

    def test_errors_are_fixed_codes(self):
        out = os.path.join(self.tmp, "r.json")
        missing = os.path.join(self.tmp, self.MARKER, "rows.jsonl")
        self.assertEqual(R.main(self.argv("positive4", static=True, data=missing, out=out)), 2)
        with open(out, encoding="utf-8") as f:
            text = f.read()
        self.assertNotIn(self.MARKER, text)
        self.assertEqual(json.loads(text)["error"], "DATA_UNREADABLE")

    def test_cli_report_has_no_content_or_paths(self):
        out = os.path.join(self.tmp, "cli.json")
        self.assertEqual(R.main(self.argv("positive4", static=True, out=out)), 4)
        with open(out, encoding="utf-8") as f:
            text = f.read()
        for leak in ("在干嘛", "Did you sleep", "positive4", self.tmp):
            self.assertNotIn(leak, text)


class Gates(Base):
    """Root P1: any failed pre-check blocks both loaders; an unpinned file is never executed."""

    def assert_blocked(self, rep, deps, code):
        self.assertIn(code, rep["fileCodes"])
        self.assertEqual(deps.calls, [])
        self.assertEqual(rep["loaderCalls"], 0)
        self.assertTrue(any("blocked" in n for n in rep["notRun"]))
        self.assertEqual(rep["exitCode"], 1)

    def test_identity_mismatch_blocks_loaders(self):
        p = copy.deepcopy(self.profile_value)
        p["trainer"]["sha256"] = "0" * 64
        deps = TestDeps()
        rep = R.run(self.args("positive8", profile=self.write_json("p.json", p)), deps=deps)
        self.assert_blocked(rep, deps, "RECEIVER_IDENTITY_MISMATCH")
        self.assertEqual(deps.version_calls, 0)

    def test_student_asset_mismatch_blocks_loaders(self):
        with open(os.path.join(self.model, "tokenizer.json"), "a", encoding="utf-8") as f:
            f.write(" changed")
        rep = self.run_r("positive8")
        self.assertFalse(rep["identity"]["tokenizer.json"])
        self.assert_blocked(rep, self.deps, "RECEIVER_IDENTITY_MISMATCH")

    def test_unpinned_student_code_blocks_loaders(self):
        os.makedirs(os.path.join(self.model, "sub"))
        with open(os.path.join(self.model, "sub", "processing_synthetic.py"), "w", encoding="utf-8") as f:
            f.write("raise RuntimeError('SYNTHETIC_SENTINEL')\n")
        rep = self.run_r("positive8")
        self.assertFalse(rep["identity"]["studentCode"])
        self.assertEqual(rep["studentCode"], {"found": 1, "pinned": 0, "matched": 0})
        self.assert_blocked(rep, self.deps, "RECEIVER_IDENTITY_MISMATCH")

    def test_pinned_student_code_passes(self):
        code = os.path.join(self.model, "processing_synthetic.py")
        with open(code, "w", encoding="utf-8") as f:
            f.write("# synthetic, pinned\n")
        p = copy.deepcopy(self.profile_value)
        p["student"]["codeFiles"] = {"processing_synthetic.py": R.file_sha256(code)}
        rep = self.run_r("positive8", profile=self.write_json("p.json", p))
        self.assertTrue(rep["identity"]["studentCode"])
        self.assertEqual(self.deps.calls, ["trainer", "tokenizer"])

    def test_runtime_mismatch_blocks_loaders(self):
        deps = TestDeps(versions=dict(VERSIONS, transformers="5.9.0"))
        rep = self.run_r("positive8", deps=deps)
        self.assertFalse(rep["runtime"]["transformers"]["same"])
        self.assert_blocked(rep, deps, "RUNTIME_MISMATCH")

    def test_torch_build_mismatch_blocks_loaders(self):
        for build in (("2.15.0+cu130", "VALUE_MISMATCH"), (None, "HASH_MISMATCH"), (None, "PRELOADED"),
                      (None, "PATH_MISMATCH"), ("2.15.0+cu132", "SOMETHING_ELSE")):
            with self.subTest(build=build):
                deps = TestDeps(build=build)
                rep = self.run_r("positive8", deps=deps)
                self.assertFalse(rep["runtime"]["torchBuild"]["same"])
                self.assertEqual(rep["runtime"]["torchBuild"]["check"],
                                 build[1] if build[1] in R.TORCH_BUILD_CHECKS else "UNRECOGNIZED")
                self.assertTrue(all(rep["runtime"][k]["same"] for k in R.RUNTIME_KEYS))
                self.assertEqual(deps.build_pins, [self.profile_value["runtime"]["torchBuild"]])
                self.assert_blocked(rep, deps, "RUNTIME_MISMATCH")

    def test_torch_build_ok_is_reported(self):
        rep = self.run_r("positive8")
        self.assertEqual(rep["runtime"]["torchBuild"], {"same": True, "found": "2.15.0+cu132", "check": "OK"})
        self.assertEqual(rep["exitCode"], 0)

    def test_static_failure_blocks_loaders(self):
        rep = self.run_r("negative-system")
        self.assertEqual(self.deps.calls, [])
        self.assertEqual(rep["loaderCalls"], 0)
        self.assertTrue(any("blocked by STATIC" in n for n in rep["notRun"]))

    def test_sentinel_trainer_is_never_executed(self):
        """Real CLI path and real loaders: a trainer that would raise is refused on its digest, before any loading."""
        sentinel = os.path.join(self.tmp, "sentinel_trainer.py")
        with open(sentinel, "w", encoding="utf-8") as f:
            f.write("raise RuntimeError('SYNTHETIC_SENTINEL')\n")
        out = os.path.join(self.tmp, "r.json")
        argv = self.argv("positive8", profile=os.path.join(HERE, "receiver-profile-S1.json"), out=out)
        argv[argv.index("--trainer") + 1] = sentinel
        self.assertEqual(R.main(argv), 1)
        rep = read_json(out)
        self.assertIn("RECEIVER_IDENTITY_MISMATCH", rep["fileCodes"])
        self.assertEqual(rep["loaderCalls"], 0)
        self.assertNotIn("runtime", rep)

    def test_receiver_reads_the_verified_copy(self):
        rep = self.run_r("positive8")
        self.assertEqual(rep["exitCode"], 0)
        self.assertEqual([os.path.basename(p) for p in self.deps.data_paths], ["verified.jsonl"])
        self.assertNotIn(FIX, self.deps.data_paths[0])


class Snapshot(Base):
    """Root -08 P2-1: the tokenizer is loaded only from a private read-only snapshot of the verified bytes."""

    def pinned_digests(self):
        p = read_json(self.profile)
        return {**p["student"]["files"], **p["student"]["codeFiles"]}

    def test_snapshot_holds_exactly_the_verified_bytes_read_only(self):
        rep = self.run_r("positive8")
        self.assertEqual(rep["exitCode"], 0)
        (snapshot, files), = self.deps.snapshots
        self.assertFalse(os.path.realpath(snapshot).startswith(os.path.realpath(self.model)))
        self.assertEqual({n: d for n, (d, _) in files.items()}, self.pinned_digests())
        self.assertTrue(all(not writable for _, writable in files.values()))
        self.assertFalse(os.path.exists(snapshot))  # removed after the run

    def test_pinned_code_is_in_the_snapshot(self):
        code = os.path.join(self.model, "processing_synthetic.py")
        with open(code, "w", encoding="utf-8") as f:
            f.write("# synthetic, pinned\n")
        p = read_json(self.profile)
        p["student"]["codeFiles"] = {"processing_synthetic.py": R.file_sha256(code)}
        rep = self.run_r("positive8", profile=self.write_json("p.json", p))
        self.assertEqual(rep["exitCode"], 0)
        self.assertIn("processing_synthetic.py", self.deps.snapshots[0][1])

    def test_drift_after_verification_is_never_loaded_and_rejects(self):
        def drift():
            with open(os.path.join(self.model, "new_unpinned.py"), "w", encoding="utf-8") as f:
                f.write("raise RuntimeError('SYNTHETIC_SENTINEL')\n")
            with open(os.path.join(self.model, "tokenizer.json"), "a", encoding="utf-8") as f:
                f.write(" changed after verification")
        deps = TestDeps(during=drift)
        rep = self.run_r("positive8", deps=deps)
        (snapshot, files), = deps.snapshots
        self.assertNotIn("new_unpinned.py", files)
        self.assertEqual(files["tokenizer.json"][0], read_json(self.profile)["student"]["files"]["tokenizer.json"])
        self.assertIn("STUDENT_DIR_CHANGED_DURING_RUN", rep["fileCodes"])
        self.assertEqual((rep["verdict"], rep["exitCode"]), ("TEST_REJECTED", 1))

    def test_trainer_changed_after_verification_rejects(self):
        def drift():
            with open(self.trainer_path, "a", encoding="utf-8") as f:
                f.write("\n# changed after verification\n")
        rep = self.run_r("positive8", deps=TestDeps(during=drift))
        self.assertIn("RECEIVER_FILE_CHANGED_DURING_RUN", rep["fileCodes"])
        self.assertEqual(rep["exitCode"], 1)


FAKE_MODULES = ("transformers", "transformers.utils", "transformers.utils.hub", "transformers.dynamic_module_utils",
                "huggingface_hub", "huggingface_hub.constants")


def fake_import(modules_cache=None, offline=None):
    """Simulates importing transformers 5.8.1 / huggingface_hub now: utils/hub.py binds HF_MODULES_CACHE from the
    environment at import, dynamic_module_utils copies it, huggingface_hub.constants binds HF_HUB_OFFLINE."""
    bound = os.environ.get("HF_MODULES_CACHE", "~/.cache/huggingface/modules") if modules_cache is None else modules_cache
    is_offline = os.environ.get("HF_HUB_OFFLINE") == "1" if offline is None else offline
    for name in FAKE_MODULES:
        sys.modules[name] = types.ModuleType(name)
    for name in ("transformers.utils", "transformers.utils.hub", "transformers.dynamic_module_utils"):
        sys.modules[name].HF_MODULES_CACHE = bound
    sys.modules["huggingface_hub.constants"].HF_HUB_OFFLINE = is_offline


class HfBindings(Base):
    """Root -12 P2 (Max): bind the private module cache and offline mode before anything can import them."""

    def setUp(self):
        super().setUp()
        self.saved_env = {k: os.environ.get(k) for k in R.HF_ENV}
        self.saved_modules = {n: sys.modules.get(n) for n in FAKE_MODULES}

    def tearDown(self):
        for name, mod in self.saved_modules.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        R.restore_env(self.saved_env)
        super().tearDown()

    def test_first_import_binds_the_private_cache(self):
        seen = {}

        def on_import(cache):
            fake_import()
            seen["bound"] = sys.modules["transformers.dynamic_module_utils"].HF_MODULES_CACHE
            seen["cache"], seen["offline"] = cache, sys.modules["huggingface_hub.constants"].HF_HUB_OFFLINE
        rep = self.run_r("positive8", deps=TestDeps(on_import=on_import))
        self.assertEqual(rep["exitCode"], 0)
        self.assertEqual(os.path.realpath(seen["bound"]), os.path.realpath(seen["cache"]))
        self.assertTrue(seen["offline"])
        self.assertTrue(os.path.basename(seen["cache"]) == "hf-modules")
        self.assertEqual({k: os.environ.get(k) for k in R.HF_ENV}, self.saved_env)  # restored after the run

    def test_cache_is_set_before_the_trainer_runs(self):
        seen = {}

        class Peek(TestDeps):
            def load_trainer(self, code, filename):
                seen["cache_at_trainer"] = os.environ.get("HF_MODULES_CACHE")
                seen["offline_at_trainer"] = os.environ.get("HF_HUB_OFFLINE")
                return super().load_trainer(code, filename)
        rep = self.run_r("positive8", deps=Peek())
        self.assertEqual(rep["exitCode"], 0)
        self.assertTrue(seen["cache_at_trainer"] and seen["cache_at_trainer"].endswith("hf-modules"))
        self.assertEqual(seen["offline_at_trainer"], "1")

    def test_pre_imported_cache_binding_is_refused_before_the_trainer_runs(self):
        fake_import(modules_cache=os.path.join(self.tmp, "old-cache"), offline=True)
        deps = TestDeps()
        with self.assertRaises(R.EnvironmentProblem) as e:
            R.run(self.args("positive8"), deps=deps)
        self.assertEqual(e.exception.code, "MODULE_CACHE_PREBOUND")
        self.assertEqual(deps.calls, [])  # the trainer was never executed
        self.assertEqual({k: os.environ.get(k) for k in R.HF_ENV}, self.saved_env)

    def test_pre_imported_online_hub_is_refused(self):
        sys.modules["huggingface_hub"] = types.ModuleType("huggingface_hub")
        sys.modules["huggingface_hub.constants"] = types.ModuleType("huggingface_hub.constants")
        sys.modules["huggingface_hub.constants"].HF_HUB_OFFLINE = False
        deps = TestDeps()
        with self.assertRaises(R.EnvironmentProblem) as e:
            R.run(self.args("positive8"), deps=deps)
        self.assertEqual((e.exception.code, deps.calls), ("MODULE_CACHE_PREBOUND", []))

    def test_binding_outside_the_work_directory_after_import_is_refused(self):
        def on_import(cache):
            fake_import(modules_cache=os.path.join(self.tmp, "elsewhere"), offline=True)
        with self.assertRaises(R.EnvironmentProblem) as e:
            R.run(self.args("positive8"), deps=TestDeps(on_import=on_import))
        self.assertEqual(e.exception.code, "MODULE_CACHE_PREBOUND")


class Output(Base):
    """Root -08 P2-2: --out is created exclusively and never aliases an input."""

    def main_quiet(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = R.main(argv)
        return code, buf.getvalue()

    def copies(self):
        out = {}
        for name, src in (("data", os.path.join(FIX, "positive4.jsonl")),
                          ("manifest", os.path.join(FIX, "positive4.manifest.json")), ("profile", self.profile)):
            dst = os.path.join(self.tmp, "copy-" + name + os.path.splitext(src)[1])
            shutil.copyfile(src, dst)
            with open(dst, "rb") as f:
                out[name] = (dst, f.read())
        return out

    def test_out_never_overwrites_an_input_or_an_existing_file(self):
        c = self.copies()
        existing = os.path.join(self.tmp, "old-report.json")
        with open(existing, "w", encoding="utf-8") as f:
            f.write('{"kept": true}\n')
        targets = {k: v[0] for k, v in c.items()}
        targets["existing"] = existing
        for label, target in targets.items():
            with self.subTest(out=label):
                argv = self.argv("positive4", static=True, data=c["data"][0], manifest=c["manifest"][0],
                                 profile=c["profile"][0], out=target)
                code, printed = self.main_quiet(argv)
                self.assertEqual(code, 2)
                self.assertIn("OUTPUT_ALIASES_INPUT" if label != "existing" else "OUTPUT_EXISTS", printed)
        for name, (path, before) in c.items():
            with open(path, "rb") as f:
                self.assertEqual(f.read(), before, name)
        with open(existing, encoding="utf-8") as f:
            self.assertEqual(f.read(), '{"kept": true}\n')

    def test_out_inside_the_student_directory_or_a_missing_directory(self):
        code, printed = self.main_quiet(self.argv("positive4", out=os.path.join(self.model, "report.json")))
        self.assertEqual((code, "OUTPUT_ALIASES_INPUT" in printed), (2, True))
        self.assertFalse(os.path.exists(os.path.join(self.model, "report.json")))
        code, printed = self.main_quiet(self.argv("positive4", static=True,
                                                  out=os.path.join(self.tmp, "no-such-dir", "r.json")))
        self.assertEqual((code, "OUTPUT_UNWRITABLE" in printed), (2, True))

    def test_a_fresh_out_is_written_once(self):
        out = os.path.join(self.tmp, "fresh.json")
        self.assertEqual(self.main_quiet(self.argv("positive4", static=True, out=out))[0], 4)
        self.assertEqual(self.main_quiet(self.argv("positive4", static=True, out=out))[0], 2)  # second run refused


class Optimized(Base):
    """Root P2: validation must hold under python -O / PYTHONOPTIMIZE."""

    def cli(self, argv, env=None):
        run = subprocess.run([sys.executable, "-O", SCRIPT] + argv, capture_output=True, text=True,
                             env=dict(os.environ, **(env or {})))
        return run.returncode, read_json(argv[argv.index("--out") + 1])

    def test_bad_profiles_and_missing_counts_refused_under_O(self):
        for label, field, value in (("ready", ("authority", "trainingReady"), True),
                                    ("gate", ("gate", "maxSequenceTokens"), 999999)):
            with self.subTest(case=label):
                p = copy.deepcopy(self.profile_value)
                p[field[0]][field[1]] = value
                out = os.path.join(self.tmp, label + ".json")
                code, rep = self.cli(self.argv("positive4", static=True, profile=self.write_json(label + "p.json", p),
                                               out=out))
                self.assertEqual((code, rep["error"]), (2, "PROFILE_INVALID"))
        out = os.path.join(self.tmp, "counts.json")
        code, rep = self.cli(self.argv("positive4", static=True, fixture=False, out=out), env={"PYTHONOPTIMIZE": "2"})
        self.assertEqual((code, rep["error"]), (2, "MANIFEST_COUNTS_REQUIRED"))


class Encoding(Base):
    def test_positive8_accepts_as_test_only(self):
        rep = self.run_r("positive8")
        self.assertEqual((rep["verdict"], rep["exitCode"]), ("TEST_ACCEPTS", 0))
        self.assertFalse(rep["receiverAcceptance"])
        self.assertEqual(rep["collate"]["microbatches"], 2)
        self.assertEqual(rep["batch"]["fullSteps"], 1)
        self.assertEqual(rep["loaderCalls"], 2)
        self.assertTrue(all(r["manifestCounts"] == "NOT_PROVIDED" for r in rep["rows"]))

    def test_positive4_batch_insufficient(self):
        rep = self.run_r("positive4")
        self.assertEqual((rep["verdict"], rep["exitCode"]), ("TEST_BATCH_INSUFFICIENT", 3))
        self.assertEqual(rep["batch"]["status"], "INSUFFICIENT_FOR_ONE_GLOBAL_BATCH")

    def test_dev_split_needs_no_global_batch(self):
        m = read_json(os.path.join(FIX, "positive4.manifest.json"))
        m["split"] = "dev"
        rep = self.run_r("positive4", manifest=self.write_json("dev.json", m), split="dev")
        self.assertEqual(rep["exitCode"], 0)

    def test_overlength_is_refused_by_the_receiver(self):
        rep = self.run_r("overlength")
        self.assertEqual(rep["exitCode"], 1)
        self.assertIn("RECEIVER_SKIPPED_ROWS", rep["fileCodes"])
        self.assertEqual(rep["rows"][0]["codes"], ["RECEIVER_SKIPPED_ROW"])

    def test_injected_strict_manifest_is_never_acceptance(self):
        """Root P3: injected dependencies are labelled TEST_ even without --fixture; strict checks still apply."""
        m = self.strict_manifest("positive8")
        rep = self.run_r("positive8", manifest=self.write_json("strict.json", m), fixture=False)
        self.assertEqual((rep["verdict"], rep["exitCode"], rep["receiverAcceptance"]), ("TEST_ACCEPTS", 0, False))
        m["rows"][3]["fullTokens"] += 1
        rep = self.run_r("positive8", manifest=self.write_json("bad.json", m), fixture=False)
        self.assertIn("MANIFEST_FULL_TOKENS_MISMATCH", rep["rows"][3]["codes"])
        self.assertEqual(rep["exitCode"], 1)

    def test_label_on_prompt_is_caught(self):
        rx = receiver()
        base = rx.JsonlChat.encode_messages

        def leaky(self, msgs):
            ids, labels = base(self, msgs)
            labels = type(labels)(labels)
            labels[0] = ids[0]
            return ids, labels
        mutated = types.SimpleNamespace(JsonlChat=type("J", (rx.JsonlChat,), {"encode_messages": leaky}),
                                        collate=rx.collate)
        rep = self.run_r("positive8", deps=TestDeps(trainer=mutated))
        self.assertTrue(all("LABEL_RULE" in r["codes"] for r in rep["rows"]))

    def test_prefix_not_serving_prompt(self):
        rx = receiver()
        base = rx.JsonlChat.encode_messages

        def extra(self, msgs):
            ids, labels = base(self, msgs)
            return type(ids)([7] + list(ids)), type(labels)([-100] + list(labels))
        mutated = types.SimpleNamespace(JsonlChat=type("J", (rx.JsonlChat,), {"encode_messages": extra}),
                                        collate=rx.collate)
        rep = self.run_r("positive8", deps=TestDeps(trainer=mutated))
        self.assertTrue(all("PREFIX_NOT_SERVING_PROMPT" in r["codes"] for r in rep["rows"]))

    def test_collate_with_mask_or_left_padding(self):
        rx = receiver()

        def with_mask(samples, pad_id):
            return (*rx.collate(samples, pad_id), "mask")

        def left_pad(samples, pad_id):
            width = max(x.numel() for x, _ in samples)
            return ([[pad_id] * (width - x.numel()) + list(x) for x, _ in samples],
                    [[-100] * (width - y.numel()) + list(y) for _, y in samples])
        for fn, code in ((with_mask, "COLLATE_SHAPE"), (left_pad, "COLLATE_PADDING")):
            with self.subTest(code=code):
                deps = TestDeps(trainer=types.SimpleNamespace(JsonlChat=rx.JsonlChat, collate=fn))
                rep = self.run_r("positive8", deps=deps)
                self.assertIn(code, rep["fileCodes"])


class TorchBuild(unittest.TestCase):
    """r5: the torch build is pinned by the static __version__ of the torch/version.py that `import torch` would load,
    bound to the same distribution's RECORD and to the profile, without importing or executing anything."""

    VERSION = "2.15.0+cu132"

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="receiver-torch-build-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def version_file(version="2.15.0+cu132", extra=""):
        return ("from typing import Optional\n\n__version__ = %r\ncuda: Optional[str] = '13.2'\n%s"
                "raise RuntimeError('SYNTHETIC_SENTINEL: never executed')\n" % (version, extra)).encode("utf-8")

    def make_dist(self, root, content, record=None, dist_info=True, package=True):
        """A synthetic installed torch: package dir (an __init__ that raises if executed) and/or its dist-info."""
        os.makedirs(root, exist_ok=True)
        if package:
            os.makedirs(os.path.join(root, "torch"))
            with open(os.path.join(root, "torch", "__init__.py"), "w", encoding="utf-8") as f:
                f.write("raise RuntimeError('SYNTHETIC_SENTINEL: torch must not be imported')\n")
            if content is not None:
                with open(os.path.join(root, "torch", "version.py"), "wb") as f:
                    f.write(content)
        if dist_info:
            info = os.path.join(root, "torch-2.15.0.dist-info")
            os.makedirs(info)
            with open(os.path.join(info, "METADATA"), "w", encoding="utf-8") as f:
                f.write("Metadata-Version: 2.1\nName: torch\nVersion: 2.15.0\n")
            body = content if record is None else record
            line = "torch/version.py,sha256=%s,%d\n" % (
                base64.urlsafe_b64encode(hashlib.sha256(body).digest()).rstrip(b"=").decode(), len(body))
            with open(os.path.join(info, "RECORD"), "w", encoding="utf-8") as f:
                f.write("torch/__init__.py,,\n" + line + "torch-2.15.0.dist-info/METADATA,,\ntorch-2.15.0.dist-info/RECORD,,\n")
        return root

    def pin(self, content, version=VERSION):
        return {"file": "torch/version.py", "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
                "version": version, "source": "synthetic"}

    def check(self, pin, path, modules=None):
        before = set(sys.modules)
        result = R.torch_build(pin, path=path, modules={} if modules is None else modules)
        new = set(sys.modules) - before
        self.assertFalse([m for m in new if m == "torch" or m.startswith("torch.")])
        self.assertFalse([m for m in new if os.path.abspath(getattr(sys.modules[m], "__file__", None) or "/").startswith(self.tmp)])
        return result

    def test_ok_without_import(self):
        content = self.version_file()
        root = self.make_dist(os.path.join(self.tmp, "site"), content)
        self.assertEqual(self.check(self.pin(content), [root]), (self.VERSION, "OK"))

    def test_default_lookup_is_sys_path_in_a_fresh_interpreter(self):
        """The production call (no path argument) in an isolated interpreter, the way the CLI runs."""
        content = self.version_file()
        root = self.make_dist(os.path.join(self.tmp, "site"), content)
        code = ("import json, sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]; import receiver_preflight as R; "
                "r = R.torch_build(json.loads(sys.argv[3])); print(json.dumps([r, 'torch' in sys.modules]))")
        out = subprocess.run([sys.executable, "-I", "-c", code, root, HERE, json.dumps(self.pin(content))],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(json.loads(out.stdout), [[self.VERSION, "OK"], False])

    def test_preloaded(self):
        content = self.version_file()
        root = self.make_dist(os.path.join(self.tmp, "site"), content)
        self.assertEqual(self.check(self.pin(content), [root], modules={"torch": object()}), (None, "PRELOADED"))

    def test_not_found(self):
        os.makedirs(os.path.join(self.tmp, "empty"))
        self.assertEqual(self.check(self.pin(b"x"), [os.path.join(self.tmp, "empty")]), (None, "NOT_FOUND"))

    def test_package_and_distribution_must_be_the_same_install(self):
        content = self.version_file()
        first = self.make_dist(os.path.join(self.tmp, "first"), content, dist_info=False)  # what `import torch` finds
        second = self.make_dist(os.path.join(self.tmp, "second"), content)  # what the metadata lookup finds
        self.assertEqual(self.check(self.pin(content), [first, second]), (None, "PATH_MISMATCH"))

    def test_record_entry_required(self):
        content = self.version_file()
        root = self.make_dist(os.path.join(self.tmp, "site"), content)
        record = os.path.join(root, "torch-2.15.0.dist-info", "RECORD")
        with open(record, encoding="utf-8") as f:
            lines = [l for l in f if not l.startswith("torch/version.py,")]
        with open(record, "w", encoding="utf-8") as f:
            f.writelines(lines)
        self.assertEqual(self.check(self.pin(content), [root]), (None, "RECORD_MISSING"))

    def test_changed_after_install(self):
        content = self.version_file()
        root = self.make_dist(os.path.join(self.tmp, "site"), self.version_file(extra="debug = False\n"),
                              record=content)
        self.assertEqual(self.check(self.pin(content), [root]), (None, "RECORD_MISMATCH"))

    def test_other_build_consistent_with_its_record(self):
        content = self.version_file()
        root = self.make_dist(os.path.join(self.tmp, "site"), self.version_file("2.15.0+cu130"))
        self.assertEqual(self.check(self.pin(content), [root]), (None, "HASH_MISMATCH"))

    def test_value_compared_exactly(self):
        content = self.version_file("2.15.0")
        root = self.make_dist(os.path.join(self.tmp, "site"), content)
        self.assertEqual(self.check(self.pin(content), [root]), ("2.15.0", "VALUE_MISMATCH"))

    def test_unparseable_or_ambiguous(self):
        for label, content in (("call", b"__version__ = get()\n"), ("twice", b"__version__ = 'a'\n__version__ = 'b'\n"),
                               ("chained", b"__version__ = x = '2.15.0+cu132'\n"),
                               ("tuple", b"__version__, x = '2.15.0+cu132', 1\n"),
                               ("nested", b"__version__ = '2.15.0+cu132'\ndef f():\n    global __version__\n    __version__ = 'z'\n"),
                               ("syntax", b"__version__ = '2.15.0+cu132\n"), ("missing", b"version = '2.15.0+cu132'\n"),
                               ("bytes", b"__version__ = b'2.15.0+cu132'\n")):
            with self.subTest(case=label):
                root = self.make_dist(os.path.join(self.tmp, label), content)
                self.assertEqual(self.check(self.pin(content), [root]), (None, "UNPARSEABLE"))

    def test_size_bound(self):
        content = self.version_file(extra="#" * R.TORCH_VERSION_FILE_MAX + "\n")
        root = self.make_dist(os.path.join(self.tmp, "site"), content)
        self.assertEqual(self.check(self.pin(content), [root]), (None, "TOO_LARGE"))

    def test_not_a_regular_file(self):
        content = self.version_file()
        root = self.make_dist(os.path.join(self.tmp, "site"), None, record=content)
        os.makedirs(os.path.join(root, "torch", "version.py"))
        self.assertEqual(self.check(self.pin(content), [root]), (None, "NOT_REGULAR"))

    def test_symlink_is_not_a_regular_file(self):
        content = self.version_file()
        root = self.make_dist(os.path.join(self.tmp, "site"), None, record=content)
        real = os.path.join(self.tmp, "real_version.py")
        with open(real, "wb") as f:
            f.write(content)
        try:
            os.symlink(real, os.path.join(root, "torch", "version.py"))
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available here")
        self.assertEqual(self.check(self.pin(content), [root]), (None, "NOT_REGULAR"))

    def test_profile_pin_shape(self):
        good = PINNED["runtime"]["torchBuild"]
        self.assertTrue(R.check_torch_build_pin(good))
        for label, change in (("file", {"file": "torch/../version.py"}), ("bytes0", {"bytes": 0}),
                              ("bytesbig", {"bytes": R.TORCH_VERSION_FILE_MAX + 1}), ("bytesbool", {"bytes": True}),
                              ("sha", {"sha256": "0" * 63}), ("version", {"version": "2.15.0 cu132"}),
                              ("extra", {"note": "x"}), ("nosource", None)):
            with self.subTest(case=label):
                bad = dict(good)
                if change is None:
                    del bad["source"]
                else:
                    bad.update(change)
                self.assertFalse(R.check_torch_build_pin(bad))

    @unittest.skipUnless(os.environ.get("TORCH_VERSION_FILE"), "authoritative torch/version.py copy not given")
    def test_pin_equals_the_authoritative_copy(self):
        with open(os.environ["TORCH_VERSION_FILE"], "rb") as f:
            content = f.read()
        pin = PINNED["runtime"]["torchBuild"]
        self.assertEqual((len(content), hashlib.sha256(content).hexdigest(), R.static_version(content)),
                         (pin["bytes"], pin["sha256"], pin["version"]))


class PinnedIdentity(unittest.TestCase):
    @unittest.skipUnless(TRAINER, "pinned trainer file not given")
    def test_the_given_trainer_is_the_pinned_one(self):
        self.assertEqual(R.file_sha256(TRAINER), PINNED["trainer"]["sha256"])


if __name__ == "__main__":
    print("receiver under test:", "pinned trainer file" if TRAINER else "replica (pinned file not given)")
    unittest.main(verbosity=1)
