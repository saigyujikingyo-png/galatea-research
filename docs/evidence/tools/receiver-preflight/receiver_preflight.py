#!/usr/bin/env python3
"""Receiver preflight for the S1 single-turn profile (experiment acceptance tool, not project code), 2026-11-02.

Says whether the receiving trainer, the retained read-only copy pinned in the profile, can accept an exported messages
file exactly as delivered. Success means only "the receiver can accept these rows": trainingReady stays false and
trainingJobPolicy stays NOT_AUTHORIZED. The report holds only digests, sizes, counts and fixed codes: no content, no
paths, no exception text, no manifest metadata (only its digest).

Checks, in order. Every failure is recorded with a fixed code; the verdict is the worst outcome.
  1. Profile and manifest: explicit validation (never assert), so they also hold under python -O.
  2. Bytes: the data file's size and sha256 equal the manifest; every line is canonical JSON plus LF; the row count
     matches; no blank lines.
  3. Rows: closed shape [user, assistant] with no system, train, reasoning, extra or duplicate keys; the export's
     content rules (whitespace-only, control characters, reserved strings, invalid Unicode, UTF-8 byte limits); the
     line's sha256 equals the manifest's messagesDigest.
  4. Identity: the trainer file and every pinned Student file (student.files) have the profile's sha256, and the
     .py files in the Student directory (code that AutoProcessor's trust_remote_code would run) are exactly the pinned
     student.codeFiles with matching sha256. Each file is read once; its verified bytes are what is used later.
  5. Runtime, only if identity passed: python and the transformers/tokenizers/torch distribution versions, read from
     package metadata (nothing imported), equal the profile; and the torch build, also without importing torch:
     torch is not imported yet, the import system's resolution of `torch` and that first torch distribution point at
     the same torch/version.py, a regular file read with a size bound, whose bytes match the distribution's RECORD
     entry and the profile's size and sha256, and whose single `__version__` string literal (parsed, never executed)
     equals the profile.
  6. Only if 2-5 all passed: the trainer is executed from the exact bytes whose digest was checked; the tokenizer is
     loaded only from a private read-only snapshot holding exactly the verified Student bytes (local files only, Hugging
     Face offline, a private dynamic-module cache set before the trainer runs and checked again after the tokenizer
     import), never from the original directory; the pinned JsonlChat reads a
     private copy of the verified data bytes at the 2048-token gate. Afterwards the original trainer file and Student
     directory are compared again; any change during the run is a rejection. Per row:
     nothing skipped, labels = [-100] * P || T, T = encode(answer + "<|im_end|>") with its single EOS last, prefix =
     serving prompt, counts and unpadded ids/labels digests equal the manifest. Then microbatches of 4 in the
     receiver's rank order through the pinned collate(): right padding with 11 / -100 by position, no attention mask.
  7. Batch: on the train split, fewer rows than one global batch (8) means the trainer refuses to start.

--out must be a new file: it may not exist yet and may not alias any input; it is created exclusively, so an input or
an earlier report is never overwritten (OUTPUT_EXISTS, OUTPUT_ALIASES_INPUT or OUTPUT_UNWRITABLE, printed only).

Exit codes: 0 receiver accepts; 1 rejected; 2 environment or usage error (fixed code only); 3 every row accepted but
the train split is smaller than one global batch; 4 --static-only and every static check passed (never acceptance).
--fixture lets the manifest omit token counts (recorded NOT_PROVIDED) and labels verdicts FIXTURE_. Any injected
dependency (tests) labels verdicts TEST_, whatever --fixture says. receiverAcceptance is true only for an ACCEPTS
verdict on the real loaders without --fixture.

usage:
  receiver_preflight.py --profile receiver-profile-S1.json --data rows.jsonl --manifest manifest.json --out report.json
      [--split train|dev] (--trainer TRAINER.py --model-dir STUDENT_DIR | --static-only) [--fixture]
"""
import argparse
import ast
import base64
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import sys
import tempfile
import types

PROFILE_VERSION = "ReceiverPreflightProfile/0.1"
MANIFEST_VERSION = "ReceiverPreflightManifest/0.1"
REPORT_VERSION = "ReceiverPreflightReport/0.1"
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RESERVED = re.compile(r"<\|[^<>]*\|>|</?think>", re.I)
DIGEST = re.compile(r"[0-9a-f]{64}")
VERSION_TEXT = re.compile(r"[0-9A-Za-z.+_-]{1,40}")
STUDENT_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "config.json")
RUNTIME_KEYS = ("python", "transformers", "tokenizers", "torch")
TORCH_VERSION_FILE = "torch/version.py"
TORCH_VERSION_FILE_MAX = 4096
TORCH_BUILD_CHECKS = ("OK", "PRELOADED", "NOT_FOUND", "PATH_MISMATCH", "RECORD_MISSING", "NOT_REGULAR", "TOO_LARGE",
                      "RECORD_MISMATCH", "HASH_MISMATCH", "UNPARSEABLE", "VALUE_MISMATCH")
COUNTED = ("promptTokens", "answerTokens", "fullTokens", "inputIdsDigest", "labelsDigest")
IM_END = "<|im_end|>"
EXIT = {"ACCEPTS": 0, "REJECTED": 1, "ENVIRONMENT_ERROR": 2, "BATCH_INSUFFICIENT": 3, "STATIC_ONLY": 4}
ERROR_CODES = ("USAGE", "PROFILE_UNREADABLE", "PROFILE_INVALID", "MANIFEST_UNREADABLE", "MANIFEST_INVALID",
               "MANIFEST_COUNTS_REQUIRED", "MANIFEST_SPLIT_MISMATCH", "DATA_UNREADABLE", "RECEIVER_FILE_MISSING",
               "RUNTIME_LIBRARY_MISSING", "RECEIVER_LOAD_FAILED", "ENCODER_FAILED", "OUTPUT_EXISTS",
               "OUTPUT_ALIASES_INPUT", "OUTPUT_UNWRITABLE", "MODULE_CACHE_PREBOUND", "INTERNAL")
HF_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_MODULES_CACHE")
# modules that bind the dynamic-module cache or the offline flag when they are first imported (transformers 5.8.1:
# utils/hub.py reads HF_MODULES_CACHE at import and dynamic_module_utils copies it; huggingface_hub.constants reads
# HF_HUB_OFFLINE at import)
CACHE_BINDERS = ("transformers.utils.hub", "transformers.utils", "transformers.dynamic_module_utils")
SAFE_NAME = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")


class EnvironmentProblem(Exception):
    """Exit 2, nothing is judged. Carries only a code from ERROR_CODES; no message reaches the report."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code if code in ERROR_CODES else "INTERNAL"


def require(condition, code):
    if not condition:
        raise EnvironmentProblem(code)


def is_digest(x):
    return isinstance(x, str) and DIGEST.fullmatch(x) is not None


def is_int(x, value=None, minimum=0):
    return type(x) is int and x >= minimum and (value is None or x == value)


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def file_sha256(path):
    with open(path, "rb") as f:
        return sha256(f.read())


def canonical(value):
    """The export's canonical JSON: sorted keys, no spaces, UTF-8 (wf1-json canonical())."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def as_list(x):
    return x.tolist() if hasattr(x, "tolist") else list(x)


def no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("DUPLICATE_KEY")
    return dict(pairs)


def lone_surrogate(s):
    return any(0xD800 <= ord(c) <= 0xDFFF for c in s)


def load_json(path, version, kind):
    try:
        with open(path, encoding="utf-8") as f:
            value = json.load(f, object_pairs_hook=no_duplicates)
    except (OSError, ValueError):
        raise EnvironmentProblem(kind + "_UNREADABLE")
    require(isinstance(value, dict) and value.get("version") == version, kind + "_INVALID")
    return value


def safe_name(name):
    """A relative POSIX path inside the Student directory: no absolute path, drive, backslash or '..'."""
    return (isinstance(name, str) and SAFE_NAME.fullmatch(name) is not None
            and all(part not in (".", "..") for part in name.split("/")))


def check_profile(p):
    try:
        ok = (p.get("profileId") == "S1" and is_digest(p["trainer"]["sha256"])
              and isinstance(p["student"]["files"], dict) and isinstance(p["student"]["codeFiles"], dict)
              and all(is_digest(p["student"]["files"].get(n)) for n in STUDENT_FILES)
              and all(safe_name(k) and not k.endswith(".py") and is_digest(v) for k, v in p["student"]["files"].items())
              and all(safe_name(k) and k.endswith(".py") and is_digest(v) for k, v in p["student"]["codeFiles"].items())
              and all(isinstance(p["runtime"].get(k), str) for k in RUNTIME_KEYS)
              and check_torch_build_pin(p["runtime"]["torchBuild"])
              and is_int(p["gate"]["maxSequenceTokens"], 2048) and is_int(p["gate"]["skippedMustBe"], 0)
              and is_int(p["batch"]["world"], 2) and is_int(p["batch"]["microBatch"], 4)
              and is_int(p["batch"]["globalBatch"], 8)
              and is_int(p["labels"]["eosTokenId"], 11) and is_int(p["labels"]["padTokenId"], 11)
              and p["authority"]["trainingReady"] is False
              and p["authority"]["trainingJobPolicy"] == "NOT_AUTHORIZED")
    except (KeyError, TypeError, AttributeError):
        ok = False
    require(ok, "PROFILE_INVALID")


def check_torch_build_pin(b):
    return (isinstance(b, dict) and set(b) == {"file", "bytes", "sha256", "version", "source"}
            and b["file"] == TORCH_VERSION_FILE and is_int(b["bytes"], minimum=1) and b["bytes"] <= TORCH_VERSION_FILE_MAX
            and is_digest(b["sha256"]) and isinstance(b["version"], str) and VERSION_TEXT.fullmatch(b["version"]) is not None
            and isinstance(b["source"], str))


def check_manifest(m, fixture):
    """Closed neutral manifest: file binding, one entry per line, counts and unpadded-array digests (all or none),
    totals. Outside --fixture every row must carry counts and the totals must be present."""
    counts, t = [], None
    try:
        f, rows, t = m["file"], m["rows"], m.get("totals")
        ok = (set(m) <= {"version", "source", "split", "file", "rows", "totals"} and m["split"] in ("train", "dev")
              and isinstance(f, dict) and set(f) == {"bytes", "sha256", "rows"} and is_digest(f["sha256"])
              and is_int(f["bytes"]) and is_int(f["rows"]) and isinstance(rows, list) and f["rows"] == len(rows))
        for k, r in enumerate(rows if ok else []):
            present = [c for c in COUNTED if isinstance(r, dict) and c in r]
            ok = ok and (isinstance(r, dict) and set(r) <= {"line", "messagesDigest", *COUNTED}
                         and is_int(r.get("line"), k) and is_digest(r.get("messagesDigest"))
                         and present in ([], list(COUNTED))
                         and all(is_int(r[c]) for c in COUNTED[:3] if c in r)
                         and all(is_digest(r[c]) for c in COUNTED[3:] if c in r))
            counts.append(bool(present))
        if t is not None:
            ok = ok and (isinstance(t, dict) and set(t) == {"rows", "fullTokens", "lossTokens"}
                         and is_int(t["rows"], f["rows"]) and is_int(t["fullTokens"]) and is_int(t["lossTokens"]))
    except (KeyError, TypeError, AttributeError):
        ok = False
    require(ok, "MANIFEST_INVALID")
    if not fixture:
        require(all(counts) and t is not None, "MANIFEST_COUNTS_REQUIRED")


def check_row(raw, line_no, expected_digest):
    """Static checks of one JSONL line (bytes without LF). Returns (codes, row or None, info)."""
    codes, info = [], {"line": line_no, "bytes": len(raw), "messagesDigest": sha256(raw)}
    if info["messagesDigest"] != expected_digest:
        codes.append("MESSAGES_DIGEST_MISMATCH")
    if len(raw) > 196608:
        codes.append("LINE_TOO_LONG")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return codes + ["INVALID_UTF8"], None, info
    if not text.strip():
        return codes + ["BLANK_LINE"], None, info
    try:
        row = json.loads(text, object_pairs_hook=no_duplicates)
    except ValueError as e:
        return codes + ["DUPLICATE_KEY" if "DUPLICATE_KEY" in str(e) else "INVALID_JSON"], None, info
    msgs = row.get("messages") if isinstance(row, dict) else None
    if not isinstance(row, dict) or set(row) != {"messages"} or not isinstance(msgs, list) or not msgs:
        return codes + ["ROW_SHAPE"], None, info
    roles = [m.get("role") if isinstance(m, dict) else None for m in msgs]
    if "system" in roles:
        codes.append("SYSTEM_ROLE")
    if len(msgs) > 2:
        codes.append("MULTI_TURN")
    if any(isinstance(m, dict) and "train" in m for m in msgs):
        codes.append("TRAIN_FIELD")
    if any(isinstance(m, dict) and "reasoning" in m for m in msgs):
        codes.append("REASONING_FIELD")
    if any(not isinstance(m, dict) or set(m) - {"role", "content", "train", "reasoning"} for m in msgs):
        codes.append("EXTRA_KEY")
    if roles != ["user", "assistant"] and not {"SYSTEM_ROLE", "MULTI_TURN"} & set(codes):
        codes.append("ROLE_ORDER")
    for m, bound in zip(msgs, (2048, 8192)):
        c = m.get("content") if isinstance(m, dict) else None
        if not isinstance(c, str):
            codes.append("CONTENT_TYPE")
            continue
        if lone_surrogate(c):
            codes.append("INVALID_UNICODE")
            continue
        if not c.strip().strip("﻿").strip():
            codes.append("WHITESPACE_ONLY")
        if CONTROL.search(c):
            codes.append("CONTROL_CHARACTER")
        if RESERVED.search(c):
            codes.append("RESERVED_STRING")
        if not 0 < len(c.encode("utf-8")) <= bound:
            codes.append("CONTENT_BYTES")
    if not codes and text != canonical(row):
        codes.append("LINE_NOT_CANONICAL")
    return sorted(set(codes)), (row if not codes else None), info


def static_checks(data_bytes, manifest):
    """Steps 2-3. Returns (file_codes, per-row results, accepted rows)."""
    f, file_codes = manifest["file"], []
    if len(data_bytes) != f["bytes"]:
        file_codes.append("FILE_BYTES_MISMATCH")
    if sha256(data_bytes) != f["sha256"]:
        file_codes.append("FILE_SHA256_MISMATCH")
    if data_bytes and not data_bytes.endswith(b"\n"):
        file_codes.append("NO_FINAL_LF")
    lines = data_bytes.split(b"\n")
    if lines and lines[-1] == b"":
        lines = lines[:-1]
    if len(lines) != f["rows"]:
        file_codes.append("ROW_COUNT_MISMATCH")
    results, rows = [], []
    for k, raw in enumerate(lines):
        expected = manifest["rows"][k]["messagesDigest"] if k < len(manifest["rows"]) else ""
        codes, row, info = check_row(raw, k, expected)
        results.append(dict(info, codes=codes))
        rows.append(row)
    return file_codes, results, rows


def load_trainer(code, filename):
    """Executes the trainer from the exact bytes whose digest was checked, as a module with its GPU helper stubbed out;
    nothing is trained or loaded."""
    sys.modules.setdefault("nvfp4_qlora", types.SimpleNamespace(
        generate=None, lm_loss_sum=None, load_model=None, lora_parameters=None, save_lora=None))
    module = types.ModuleType("pinned_receiver")
    module.__file__ = filename
    exec(compile(code, filename, "exec"), module.__dict__)
    return module


def student_code_files(model_dir):
    """Every .py file under the Student directory, as relative POSIX paths: code that trust_remote_code may run."""
    out = []
    for root, _, files in os.walk(model_dir):
        out += [os.path.relpath(os.path.join(root, n), model_dir).replace(os.sep, "/") for n in files if n.endswith(".py")]
    return sorted(out)


def runtime_versions():
    """Versions from package metadata: nothing is imported or executed."""
    from importlib import metadata
    out = {"python": platform.python_version()}
    for dist in RUNTIME_KEYS[1:]:
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            raise EnvironmentProblem("RUNTIME_LIBRARY_MISSING")
    return out


def static_version(content):
    """The value of the module's only binding of __version__, a plain module-level string assignment, from the parsed
    source; the file is never executed. None if it is missing, bound more than once or not a string literal."""
    try:
        tree = ast.parse(content.decode("utf-8"))
    except (UnicodeDecodeError, SyntaxError, ValueError):
        return None
    stores = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "__version__" and not isinstance(n.ctx, ast.Load)]
    simple = [n for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign))
              and [t for t in (n.targets if isinstance(n, ast.Assign) else [n.target])] == stores]
    if len(stores) != 1 or len(simple) != 1:
        return None
    value = simple[0].value
    return value.value if isinstance(value, ast.Constant) and type(value.value) is str else None


def torch_build(pin, path=None, modules=None):
    """The torch build that the trainer's own `import torch` would load, checked without importing it. Returns
    (version found or None, fixed check code). path (tests only) replaces sys.path for both lookups."""
    from importlib import machinery, metadata, util
    if "torch" in (sys.modules if modules is None else modules):
        return None, "PRELOADED"
    if path is None:
        spec, dists = util.find_spec("torch"), metadata.distributions(name="torch")
    else:
        spec, dists = machinery.PathFinder.find_spec("torch", path), metadata.distributions(name="torch", path=path)
    dist = next(iter(dists), None)
    if spec is None or dist is None or not spec.submodule_search_locations or not isinstance(spec.origin, str):
        return None, "NOT_FOUND"
    target = os.path.join(os.path.dirname(spec.origin), "version.py")
    if os.path.realpath(target) != os.path.realpath(str(dist.locate_file(TORCH_VERSION_FILE))):
        return None, "PATH_MISMATCH"
    entry = next((f for f in (dist.files or []) if f.as_posix() == TORCH_VERSION_FILE), None)
    if entry is None or entry.hash is None or entry.hash.mode != "sha256" or entry.size is None:
        return None, "RECORD_MISSING"
    try:
        st = os.lstat(target)
    except OSError:
        return None, "NOT_FOUND"
    if not stat.S_ISREG(st.st_mode):
        return None, "NOT_REGULAR"
    if st.st_size > TORCH_VERSION_FILE_MAX:
        return None, "TOO_LARGE"
    try:
        fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
        with os.fdopen(fd, "rb") as f:
            content = f.read(TORCH_VERSION_FILE_MAX + 1)
    except OSError:
        return None, "NOT_REGULAR"
    if len(content) > TORCH_VERSION_FILE_MAX:
        return None, "TOO_LARGE"
    digest = hashlib.sha256(content).digest()
    if entry.hash.value != base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii") or entry.size != len(content):
        return None, "RECORD_MISMATCH"
    if len(content) != pin["bytes"] or digest.hex() != pin["sha256"]:
        return None, "HASH_MISMATCH"
    found = static_version(content)
    if found is None:
        return None, "UNPARSEABLE"
    return found, ("OK" if found == pin["version"] else "VALUE_MISMATCH")


def read_pinned(model_dir, names):
    """Reads each pinned Student file once. Returns {name: bytes}; a missing file is an environment error."""
    out = {}
    for name in names:
        try:
            with open(os.path.join(model_dir, *name.split("/")), "rb") as f:
                out[name] = f.read()
        except OSError:
            raise EnvironmentProblem("RECEIVER_FILE_MISSING")
    return out


def build_snapshot(verified, root):
    """Writes exactly the verified Student bytes into a new private directory, read back and read-only. Returns its path.
    Loading from here means a file added to or changed in the original directory can never be loaded."""
    snap = os.path.join(root, "student")
    os.mkdir(snap, 0o700)
    for name, data in verified.items():
        path = os.path.join(snap, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "xb") as f:
            f.write(data)
    listed = sorted(os.path.relpath(os.path.join(r, n), snap).replace(os.sep, "/") for r, _, fs in os.walk(snap) for n in fs)
    require(listed == sorted(verified), "RECEIVER_LOAD_FAILED")
    for name, data in verified.items():
        path = os.path.join(snap, *name.split("/"))
        with open(path, "rb") as f:
            require(f.read() == data, "RECEIVER_LOAD_FAILED")
        os.chmod(path, 0o444)
    for r, ds, _ in os.walk(snap, topdown=False):
        for d in ds:
            os.chmod(os.path.join(r, d), 0o555)
    os.chmod(snap, 0o555)
    return snap


def hf_bindings_ok(cache):
    """True when no already-imported module binds a different dynamic-module cache or offline flag. A module that is
    not imported yet will bind the environment set by prepare_hf_env when it is imported."""
    want = os.path.realpath(cache)
    for name in CACHE_BINDERS:
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "HF_MODULES_CACHE"):
            if not isinstance(mod.HF_MODULES_CACHE, str) or os.path.realpath(mod.HF_MODULES_CACHE) != want:
                return False
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None and getattr(constants, "HF_HUB_OFFLINE", None) is not True:
        return False
    return True


def prepare_hf_env(work):
    """Before the trainer runs or anything imports transformers: a private module cache inside the owned work directory
    and offline mode. Returns (cache, previous environment). Refuses if a module was imported earlier with other
    bindings (MODULE_CACHE_PREBOUND): late environment changes would not reach it."""
    cache = os.path.join(work, "hf-modules")
    os.mkdir(cache, 0o700)
    previous = {k: os.environ.get(k) for k in HF_ENV}
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_MODULES_CACHE=cache)
    if not hf_bindings_ok(cache):
        restore_env(previous)
        raise EnvironmentProblem("MODULE_CACHE_PREBOUND")
    return cache, previous


def restore_env(previous):
    for k, v in previous.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def remove_tree(root):
    """Removes a private work directory whose snapshot was made read-only."""
    for r, ds, fs in os.walk(root):
        for n in ds + fs:
            try:
                os.chmod(os.path.join(r, n), 0o700)
            except OSError:
                pass
    shutil.rmtree(root, ignore_errors=True)


class Deps:
    """The real loaders. Any Deps passed to run() counts as injected: verdicts become TEST_ and never acceptance."""

    def versions(self):
        return runtime_versions()

    def torch_build(self, pin):
        return torch_build(pin)

    def load_trainer(self, code, filename):
        return load_trainer(code, filename)

    def load_tokenizer(self, snapshot, cache):
        """Only from the verified snapshot, local files only. run() has already set offline mode and the private module
        cache (cache) before anything could import transformers; the bindings are checked again right after import, so
        trust_remote_code can only import the pinned code bytes copied from the snapshot into that cache."""
        import transformers
        import transformers.dynamic_module_utils  # noqa: F401 - binds HF_MODULES_CACHE now, for the check below
        if not hf_bindings_ok(cache):
            raise EnvironmentProblem("MODULE_CACHE_PREBOUND")
        return transformers.AutoProcessor.from_pretrained(snapshot, trust_remote_code=True,
                                                          local_files_only=True).tokenizer


def encoding_checks(trainer, tok, data_path, rows, results, manifest, profile, fixture):
    """Steps 4-5 on the pinned trainer. Returns (file_codes, collate summary)."""
    gate, eos, pad = profile["gate"]["maxSequenceTokens"], profile["labels"]["eosTokenId"], profile["labels"]["padTokenId"]
    ds = trainer.JsonlChat(data_path, tok, gate)
    file_codes = []
    if ds.skipped != 0:
        file_codes.append("RECEIVER_SKIPPED_ROWS")
    if len(ds) != len(rows):
        file_codes.append("RECEIVER_ROW_COUNT")
    by_line, j = {}, 0
    for row, enc in ds.items:  # the reader keeps file order and drops skipped rows
        while j < len(rows) and rows[j] != row:
            j += 1
        if j < len(rows):
            by_line[j] = (as_list(enc[0]), as_list(enc[1]))
            j += 1
    totals = {"fullTokens": 0, "lossTokens": 0}
    for k, res in enumerate(results):
        if k not in by_line:
            res["codes"] = sorted(set(res["codes"] + ["RECEIVER_SKIPPED_ROW"]))
            continue
        ids, labels = by_line[k]
        msgs, codes = rows[k]["messages"], res["codes"]
        n = len(ids)
        p = next((j for j, y in enumerate(labels) if y != -100), None)
        res.update(fullTokens=n, promptTokens=p, answerTokens=None if p is None else n - p)
        if n > gate:
            codes.append("OVER_GATE")
        if len(labels) != n or p is None:
            codes.append("LABEL_RULE")
        else:
            if any(labels[j] != -100 for j in range(p)) or any(labels[j] != ids[j] for j in range(p, n)):
                codes.append("LABEL_RULE")
            target = as_list(tok(msgs[1]["content"] + IM_END, add_special_tokens=False)["input_ids"])
            if ids[p:] != target:
                codes.append("TARGET_IDS")
            if not ids or ids[-1] != eos or ids[p:].count(eos) != 1:
                codes.append("EOS_RULE")
            if tok.decode(ids[p:]) != msgs[1]["content"] + IM_END:
                codes.append("TARGET_TEXT")
            text = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            if as_list(tok(text, add_special_tokens=False)["input_ids"]) != ids[:p]:
                codes.append("PREFIX_NOT_SERVING_PROMPT")
            res["inputIdsDigest"], res["labelsDigest"] = sha256(canonical(ids)), sha256(canonical(labels))
            want = manifest["rows"][k]
            if "fullTokens" in want:
                for key in ("promptTokens", "answerTokens", "fullTokens", "inputIdsDigest", "labelsDigest"):
                    if want[key] != res[key]:
                        codes.append("MANIFEST_" + re.sub(r"(?<!^)([A-Z])", r"_\1", key).upper() + "_MISMATCH")
            else:
                res["manifestCounts"] = "NOT_PROVIDED"
            totals["fullTokens"] += n
            totals["lossTokens"] += n - p
        res["codes"] = sorted(set(codes))
    t = manifest.get("totals")
    if t is not None and (t["fullTokens"], t["lossTokens"]) != (totals["fullTokens"], totals["lossTokens"]):
        file_codes.append("MANIFEST_TOTALS_MISMATCH")
    b = profile["batch"]
    world, micro = b["world"], b["microBatch"]
    batches, collate_codes = 0, []
    for rank in range(world):
        idx = list(range(rank, len(ds), world))
        for s in range(0, len(idx), micro):
            samples = [ds.items[i][1] for i in idx[s:s + micro]]
            out = trainer.collate(samples, pad)
            batches += 1
            if not isinstance(out, tuple) or len(out) != 2:
                collate_codes.append("COLLATE_SHAPE")
                continue
            got_ids, got_labels = as_list(out[0]), as_list(out[1])
            width = max(len(as_list(x)) for x, _ in samples)
            for j, (x, y) in enumerate(samples):
                x, y = as_list(x), as_list(y)
                if got_ids[j] != x + [pad] * (width - len(x)) or got_labels[j] != y + [-100] * (width - len(y)):
                    collate_codes.append("COLLATE_PADDING")
    file_codes += sorted(set(collate_codes))
    return file_codes, {"microbatches": batches, "attentionMask": "NOT_PRODUCED" if not collate_codes else "UNCHECKED",
                        "totals": totals}


def batch_summary(n_rows, split, profile):
    g = profile["batch"]["globalBatch"]
    steps = n_rows // g
    out = {"split": split, "rows": n_rows, "globalBatch": g, "fullSteps": steps, "rowsConsumed": steps * g,
           "rowsUnconsumed": n_rows - steps * g}
    out["status"] = ("INSUFFICIENT_FOR_ONE_GLOBAL_BATCH" if split == "train" and steps == 0 else
                     "EMPTY" if n_rows == 0 else "OK")
    return out


def run(args, deps=None):
    """Returns the report dict. deps is for tests only; passing it forces TEST_ verdicts and no acceptance."""
    injected = deps is not None
    deps = deps if injected else Deps()
    profile = load_json(args.profile, PROFILE_VERSION, "PROFILE")
    check_profile(profile)
    manifest = load_json(args.manifest, MANIFEST_VERSION, "MANIFEST")
    check_manifest(manifest, args.fixture)
    require(manifest["split"] == args.split, "MANIFEST_SPLIT_MISMATCH")
    try:
        with open(args.data, "rb") as f:
            data = f.read()
    except OSError:
        raise EnvironmentProblem("DATA_UNREADABLE")
    report = {"version": REPORT_VERSION, "tool": {"sha256": file_sha256(os.path.abspath(__file__))},
              "profile": {"id": profile["profileId"], "sha256": file_sha256(args.profile)},
              "manifest": {"sha256": file_sha256(args.manifest),
                           "sourceDigest": sha256(canonical(manifest["source"])) if "source" in manifest else None},
              "data": {"bytes": len(data), "sha256": sha256(data)}, "split": args.split,
              "mode": {"staticOnly": args.static_only, "fixture": args.fixture, "injectedDependencies": injected},
              "trainingReady": False, "trainingJobPolicy": "NOT_AUTHORIZED", "notRun": [], "loaderCalls": 0}
    file_codes, results, rows = static_checks(data, manifest)
    blocked = ["STATIC"] if file_codes or any(r["codes"] for r in results) else []
    identity = {}
    if args.static_only:
        report["notRun"] += ["identity", "runtime", "encoding", "collation"]
    else:
        require(bool(args.trainer) and bool(args.model_dir), "USAGE")
        try:
            with open(args.trainer, "rb") as f:
                trainer_code = f.read()
        except OSError:
            raise EnvironmentProblem("RECEIVER_FILE_MISSING")
        identity["trainer"] = sha256(trainer_code) == profile["trainer"]["sha256"]
        files, code = profile["student"]["files"], profile["student"]["codeFiles"]
        verified = read_pinned(args.model_dir, list(files))
        for name, content in verified.items():
            identity[name] = sha256(content) == files[name]
        found = student_code_files(args.model_dir)
        code_bytes = read_pinned(args.model_dir, [n for n in found if n in code])
        matched = [n for n, content in code_bytes.items() if sha256(content) == code[n]]
        identity["studentCode"] = len(matched) == len(found) == len(code)
        report["studentCode"] = {"found": len(found), "pinned": len(code), "matched": len(matched)}
        verified.update(code_bytes)
        if not all(identity.values()):
            file_codes.append("RECEIVER_IDENTITY_MISMATCH")
            blocked.append("IDENTITY")
            report["notRun"].append("runtime: blocked by identity")
        else:
            versions = deps.versions()
            report["runtime"] = {}
            for k in RUNTIME_KEYS:
                v = versions.get(k)
                report["runtime"][k] = {"same": v == profile["runtime"][k],
                                        "found": v if isinstance(v, str) and VERSION_TEXT.fullmatch(v) else "UNRECOGNIZED"}
            pin = profile["runtime"]["torchBuild"]
            v, check = deps.torch_build(pin)
            report["runtime"]["torchBuild"] = {
                "same": check == "OK" and v == pin["version"],
                "found": v if isinstance(v, str) and VERSION_TEXT.fullmatch(v) else "UNRECOGNIZED",
                "check": check if check in TORCH_BUILD_CHECKS else "UNRECOGNIZED"}
            if not all(r["same"] for r in report["runtime"].values()):
                file_codes.append("RUNTIME_MISMATCH")
                blocked.append("RUNTIME")
        if blocked:
            report["notRun"].append("encoding and collation: blocked by " + ",".join(blocked))
        else:
            work = tempfile.mkdtemp(prefix="receiver-preflight-")
            previous = None
            try:
                cache, previous = prepare_hf_env(work)  # before the trainer runs: it could import transformers
                snapshot = build_snapshot(verified, work)
                try:
                    trainer = deps.load_trainer(trainer_code, os.path.basename(args.trainer))
                    report["loaderCalls"] += 1
                    tok = deps.load_tokenizer(snapshot, cache)
                    report["loaderCalls"] += 1
                except EnvironmentProblem:
                    raise
                except Exception:
                    raise EnvironmentProblem("RECEIVER_LOAD_FAILED")
                require(hf_bindings_ok(cache), "MODULE_CACHE_PREBOUND")
                rows_copy = os.path.join(work, "verified.jsonl")
                with open(rows_copy, "xb") as f:
                    f.write(data)
                try:
                    codes, report["collate"] = encoding_checks(trainer, tok, rows_copy, rows, results, manifest, profile,
                                                               args.fixture)
                except Exception:
                    raise EnvironmentProblem("ENCODER_FAILED")
                file_codes += codes
            finally:
                if previous is not None:
                    restore_env(previous)
                remove_tree(work)
            try:
                with open(args.trainer, "rb") as f:
                    trainer_after = f.read()
                after = read_pinned(args.model_dir, list(files))
                after.update(read_pinned(args.model_dir, [n for n in student_code_files(args.model_dir) if n in code]))
                found_after = student_code_files(args.model_dir)
            except (OSError, EnvironmentProblem):
                trainer_after, after, found_after = None, None, None
            if trainer_after != trainer_code:
                file_codes.append("RECEIVER_FILE_CHANGED_DURING_RUN")
            if after != verified or found_after != found:
                file_codes.append("STUDENT_DIR_CHANGED_DURING_RUN")
    report["identity"] = identity
    report["fileCodes"] = sorted(set(file_codes))
    report["rows"] = results
    report["batch"] = batch_summary(len(results), args.split, profile)
    if report["fileCodes"] or any(r["codes"] for r in results):
        verdict = "REJECTED"
    elif args.static_only:
        verdict = "STATIC_ONLY"
    elif report["batch"]["status"] != "OK":
        verdict = "BATCH_INSUFFICIENT" if report["batch"]["status"].startswith("INSUFFICIENT") else "REJECTED"
    else:
        verdict = "ACCEPTS"
    report["exitCode"] = EXIT[verdict]
    report["verdict"] = ("TEST_" if injected else "FIXTURE_" if args.fixture else "") + verdict
    report["receiverAcceptance"] = verdict == "ACCEPTS" and not injected and not args.fixture
    return report


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "Receiver preflight (S1)").split("\n\n")[0])  # -OO strips it
    ap.add_argument("--profile", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=("train", "dev"), default="train")
    ap.add_argument("--trainer")
    ap.add_argument("--model-dir")
    ap.add_argument("--static-only", action="store_true")
    ap.add_argument("--fixture", action="store_true")
    return ap.parse_args(argv)


def output_problem(args):
    """--out must be a new file that is not, and is not inside, any input."""
    out = os.path.realpath(os.path.abspath(args.out))
    inputs = [args.profile, args.data, args.manifest, args.trainer]
    if any(p and os.path.realpath(os.path.abspath(p)) == out for p in inputs):
        return "OUTPUT_ALIASES_INPUT"
    if args.model_dir:
        md = os.path.realpath(os.path.abspath(args.model_dir))
        if out == md or out.startswith(md.rstrip(os.sep) + os.sep):
            return "OUTPUT_ALIASES_INPUT"
    if os.path.lexists(args.out):
        return "OUTPUT_EXISTS"
    if not os.path.isdir(os.path.dirname(out)):
        return "OUTPUT_UNWRITABLE"
    return None


def main(argv=None):
    args = parse_args(argv)
    problem = output_problem(args)
    if problem:
        print("ENVIRONMENT_ERROR exit 2", problem)
        return 2
    try:
        report = run(args)
    except EnvironmentProblem as e:
        report = {"version": REPORT_VERSION, "verdict": "ENVIRONMENT_ERROR", "exitCode": 2, "error": e.code}
    except Exception:  # noqa: BLE001 - nothing unknown reaches the report
        report = {"version": REPORT_VERSION, "verdict": "ENVIRONMENT_ERROR", "exitCode": 2, "error": "INTERNAL"}
    report.update(trainingReady=False, trainingJobPolicy="NOT_AUTHORIZED",
                  receiverAcceptance=report.get("receiverAcceptance", False))
    try:
        with open(args.out, "x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    except FileExistsError:
        print("ENVIRONMENT_ERROR exit 2 OUTPUT_EXISTS")
        return 2
    except OSError:
        print("ENVIRONMENT_ERROR exit 2 OUTPUT_UNWRITABLE")
        return 2
    print(report["verdict"], "exit", report["exitCode"])
    return report["exitCode"]


if __name__ == "__main__":
    sys.exit(main())
